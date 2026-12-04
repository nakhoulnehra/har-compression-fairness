"""OPEX validation runs: the pipeline, its baselines, ablations, budget bounds and the retraining setting.
HARTH inner validation only (HAR70+ and the folds' test subjects are never loaded here; the held-out test is
opex.run_heldout, on the checkpoints saved here).

    python -m opex.run_validation --folds 0 --block pipeline --threads 2 --worker pipe0 --resume
    python -m opex.run_validation --folds 0 --stages ref pipe:P:0.8:0 ft:P_fmkd:0.8:0 --smoke --out <scratch dir>

OPEX (P; label-free, backprop-free, no SHAP):
  1. calibration: the fold's ~980 class x subject stratified training windows (labels are only used for the
     stratified draw) plus one blended copy per window (mixup-style blends; Zhang et al. 2018);
  2. masks: asymmetric, interleaved OBC (opex.prune.obc_pass): per unit in forward order, OBC / exact OBS
     (Frantar et al. 2022) around the dense ridge solution W* of min ||W X_S - W0 X_T|| on the compressed model's
     own inputs (asymmetric target, GPTAQ, Li et al. ICML 2025), for each of the 7 layer-group budgets a0-a6;
  3. refit: each unit is ridge-refit under its mask before the next unit is pruned (interleaved), then one final
     full layer-wise refit pass (opex.prune.full_reconstruct, ridge 0.01);
  4. budget choice: the candidate with the lowest output KL(original || model) on its own calibration set
     (label-free; SPDY / OWL-style criterion, Frantar & Alistarh 2022, Yin et al. 2024).
  Setting B (retraining allowed, "OPEX + KD"): KD with function matching, 20 epochs, lr 3e-4, from P's model.

Upper / lower bound of P (Setting A): all 7 budget candidates of P are scored; P-ub / P-lb = the candidate with the
highest / lowest inner-val lci_indep (an oracle; ties -> lower budget index). Their checkpoints are saved under the
run ids P-ub-<lev>pct-seed<s> / P-lb-..., so the held-out test reads them like any model (picked on validation).

Stages (repeatable; seeds comma-separated, quote the comma in PowerShell), or --block <name> (BLOCKS below):
  ref                                  the uncompressed model (reference line)
  pipe:<variant>:<level>:<seeds>       P and its ablations (VARIANTS below); P also scores its 7 candidates
  base:<method>:<level>:<seeds>        Setting A baselines, same ~980 windows and the same refit: l1_fullrecon
                                       (magnitude; Han et al. 2015), wanda_fullrecon (Sun et al. 2024),
                                       obc_fullrecon (OBC, equal cuts), sparsegpt_fullrecon, random_fullrecon
  ft:<method>:<level>:<seeds>          Setting B, 20 epochs: P_fmkd / P-ub_fmkd / P-lb_fmkd (from P's / the bounds'
                                       models; need pipe:P on this machine, see --wait-hours), l1_kd (magnitude +
                                       KD, lr 1e-4), lamp_kd (LAMP budgets + refit + KD, Lee et al. 2021; lr 3e-4),
                                       park_kd (Park et al. 2020 + KD: gamma_P 1, EG m 4, lr 1e-4), random_kd
  ext:park_kd_9a:0.9:0                 score the compression grid's park_kd 90 % model of the fold (already
                                       trained with the same recipe as park_kd; har.run_compression_grid) and copy
                                       it in as park_kd_9a-90pct-seed0

Scoring = opex.scoring.score: 50 explain windows per inner-val subject, SHAP GradientExplainer nsamples 200,
lci_indep (model SHAP seed 1 vs original seed 0), occlusion LCI, agreement; plus output KL.
Output: results/paper-final/validation/; checkpoints data/processed/har/checkpoints/paper-final/.
Every stage resumes per model (and per budget candidate) with --resume; a stopped run loses at most one model.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from har import runlog as R
from har.compression import (KD, finetune, head_unpruned, l1_scores, predict_logits, prune_by_score,
                             prunable_tensors, size_record, teacher_segment_attributions, unit_norm)
from har.paths import CHECKPOINT_DIR, PROCESSED_DIR, RESULTS_DIR
from har.pruning import iterative_prune_budget, park_extra_loss, uniform_keep_counts
from opex import context as CX
from opex import prune as PR
from opex import scoring as S

OUT = RESULTS_DIR / "paper-final" / "validation"
P = "paper-final-validation-tinyhar"
CKPT = CHECKPOINT_DIR / "paper-final"
ATTR = PROCESSED_DIR / "paper-final" / "attributions"
G9A = CHECKPOINT_DIR / "har-compression-grid"
ALLOCS = tuple(PR.ALLOCS)          # a0 (uniform) ... a6
FT = {"epochs": 20, "lr_fmkd": 3e-4, "lr_kd": 1e-4, "lr_lamp_kd": 3e-4, "park_gamma": 1.0, "park_m": 4}
TAG = "pf3"                        # SHAP cache tag prefix of the published runs (the cache is keyed by the weights)

# cal: mix = ~980 + one blend each, plain = ~980; n = random subset of the ~980 before blending (None = all)
# masks: asym = asymmetric interleaved OBC (step 2 + the per-unit refit of step 3), obc = plain OBC,
#        l1 = magnitude (K = 5 nested steps, full refit after each step, l1_fullrecon's schedule)
# refit: the refits of step 3 (asym: per-unit refit + final pass; obc / l1: the full refit); budget: kl = lowest
# own-set output KL over the 7 group budgets, uniform = a0 only; bounds: also score all candidates (P only)
_P = {"cal": "mix", "n": None, "masks": "asym", "refit": True, "budget": "kl", "bounds": False}
VARIANTS = {
    "P":          {**_P, "bounds": True},                  # OPEX
    "P-plainobc": {**_P, "masks": "obc"},                  # - asymmetric interleaved OBC (plain OBC, then the refit)
    "P-noblend":  {**_P, "cal": "plain"},                  # - blended windows
    "P-uniform":  {**_P, "budget": "uniform"},             # - budget choice (equal cuts per layer)
    "P-l1mask":   {**_P, "masks": "l1"},                   # - OBC (magnitude masks, same refit)
    "P-norefit":  {**_P, "refit": False},                  # - refit (OBC's own OBS updates around W*)
    "P-n64":      {**_P, "n": 64},                         # calibration size
    "P-n256":     {**_P, "n": 256},
}
BASES = ("l1_fullrecon", "obc_fullrecon", "wanda_fullrecon", "sparsegpt_fullrecon", "random_fullrecon")
FTS = ("P_fmkd", "P-ub_fmkd", "P-lb_fmkd", "l1_kd", "lamp_kd", "park_kd", "random_kd")
EXTS = ("park_kd_9a",)


def _st(kind: str, methods, levels, seeds) -> list[str]:
    return [f"{kind}:{m}:{lev}:{seeds}" for lev in levels for m in methods]


# The validation blocks (each machine runs them for its folds; order = priority)
BLOCKS = {
    "pipeline": ["ref"] + _st("pipe", ["P"], (0.8, 0.9, 0.7, 0.5), "0,1,2"),
    "baselines": ["ref"] + _st("base", ["wanda_fullrecon", "l1_fullrecon"], (0.8, 0.9), "0,1,2")
                 + _st("base", ["obc_fullrecon", "sparsegpt_fullrecon"], (0.8, 0.9), "0,1,2")
                 + _st("base", ["wanda_fullrecon", "l1_fullrecon"], (0.7, 0.5), "0,1,2"),
    "ablations": ["ref"] + _st("pipe", ["P-noblend", "P-uniform", "P-norefit"], (0.8, 0.9), "0,1,2")
                 + _st("pipe", ["P-n64", "P-n256"], (0.8,), "0,1,2") + _st("pipe", ["P-plainobc"], (0.7,), "0,1,2")
                 + _st("pipe", ["P-l1mask"], (0.8, 0.9), "0,1,2"),
    "settingB": ["ref"] + _st("ft", ["l1_kd", "lamp_kd"], (0.8, 0.9), "0,1,2") + ["ext:park_kd_9a:0.9:0"]
                + _st("ft", ["P_fmkd"], (0.8, 0.9), "0,1,2") + _st("ft", ["P-ub_fmkd", "P-lb_fmkd"], (0.8, 0.9), "0")
                + ["ft:park_kd:0.8:0"],
}


def plan(stages: list[str]) -> list[dict]:
    rows = []
    for st in stages:
        if st == "ref":
            rows.append({"stage": "ref", "method": "original", "level": 0.0, "seed": 0})
            continue
        kind, m, lev, ss = st.split(":")
        ok = {"pipe": VARIANTS, "base": BASES, "ft": FTS, "ext": EXTS}
        if kind not in ok or m not in ok[kind]:
            raise ValueError(st)
        if kind == "ext" and (float(lev) != 0.9 or ss != "0"):
            raise ValueError(f"{st}: the compression-grid park_kd model exists at 90 %, seed 0 only")
        for s in (int(x) for x in ss.split(",")):
            rows.append({"stage": kind, "method": m, "level": float(lev), "seed": s})
    return rows


def run_id(r: dict) -> str:
    return f"{r['method']}-{int(round(r['level'] * 100))}pct-seed{r['seed']}"


def pct(level: float) -> int:
    return int(round(level * 100))


# ------------------------------------------------------------------------------ builders

def cal_set(ctx, v: dict, seed: int, smoke: bool) -> torch.Tensor:
    Xc = S.calibration(ctx, seed, S.CAL["per_cell"], smoke)
    if v["n"] is not None and not smoke:
        g = torch.Generator().manual_seed(500 + seed)
        Xc = Xc[torch.randperm(len(Xc), generator=g)[: v["n"]].to(Xc.device)]
    return PR.blend(Xc, seed) if v["cal"] == "mix" else Xc


def check(net, rid: str, keep: dict) -> None:
    if not head_unpruned(net):
        raise RuntimeError(f"{rid}: head pruned")
    params = dict(net.named_parameters())
    for t, m in net.prune_masks.items():
        if int(m.sum()) != keep[t]:
            raise RuntimeError(f"{rid} {t}: kept {int(m.sum())}, expected {keep[t]}")
        if torch.any(params[t].detach()[~m.to(params[t].device)] != 0):
            raise RuntimeError(f"{rid}: pruned weight non-zero in {t}")
    if any(not torch.isfinite(t).all() for t in net.state_dict().values() if t.is_floating_point()):
        raise RuntimeError(f"{rid}: non-finite weights")


def build_candidate(ctx, v: dict, level: float, alloc: str, Xc: torch.Tensor):
    keep = PR.alloc_keep_counts(ctx.net0, level, alloc)          # raises if infeasible at this level
    if v["masks"] == "asym":
        net = PR.obc_pass(ctx.net0, keep, Xc, refit_unit=v["refit"])
        if v["refit"]:
            PR.full_reconstruct(net, ctx.net0, Xc, damp=PR.DAMP)
    elif v["masks"] == "obc":
        net = PR.obc_prune(ctx.net0, level, Xc, keep_counts=keep)
        if v["refit"]:
            PR.full_reconstruct(net, ctx.net0, Xc, damp=PR.DAMP)
    elif v["masks"] == "l1":                                     # magnitude masks, l1_fullrecon's schedule
        recon = (lambda n: PR.full_reconstruct(n, ctx.net0, Xc, damp=PR.DAMP)) if v["refit"] else None
        net, _ = iterative_prune_budget(ctx.net0, keep, K=PR.K_STEPS, beta=0.0, importance_fn=None,
                                        recon_fn=recon, log=lambda x: None)
    else:
        raise ValueError(v["masks"])
    net.prune_sparsity = level
    return net.eval(), keep


def random_prune(net0, level: float, seed: int):
    """Random unstructured masks, uniform per-tensor counts (= prune_by_score's), seeded."""
    g = torch.Generator().manual_seed(31_000 + seed)
    scores = {n: torch.rand(getattr(m, q).shape, generator=g) for n, m, q in prunable_tensors(net0)}
    return prune_by_score(net0, scores, level)


def build_base(r: dict, ctx, smoke: bool):
    m, lev, s = r["method"], r["level"], r["seed"]
    Xc = S.calibration(ctx, s, S.CAL["per_cell"], smoke)
    if m in ("l1_fullrecon", "wanda_fullrecon", "obc_fullrecon", "sparsegpt_fullrecon"):
        net = PR.build_baseline(m, ctx.net0, lev, Xc)
    elif m == "random_fullrecon":
        net = random_prune(ctx.net0, lev, s)
        PR.full_reconstruct(net, ctx.net0, Xc, damp=PR.DAMP)
    else:
        raise ValueError(m)
    check(net, run_id(r), uniform_keep_counts(ctx.net0, lev))
    net.prune_sparsity = lev
    return net.eval()


def load_ckpt(ctx, path: Path):
    return S.load_ckpt(ctx, path)


def save_ckpt(net, path: Path, rid: str, k: int, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    torch.save({"run_id": rid, "fold": k, "state_dict": {n: t.cpu() for n, t in net.state_dict().items()},
                "prune_masks": {n: m.cpu() for n, m in net.prune_masks.items()}, **(extra or {})}, tmp)
    tmp.replace(path)


def copy_atomic(src: Path, dst: Path) -> None:
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def marker_path(ck_dir: Path, k: int, machine: str, rid: str) -> Path:
    """Written once (atomically) when a pipe / base / ft / ext model is complete; other workers wait on it."""
    return ck_dir / "done" / f"fold{k}-{machine}-{rid}.json"


def write_marker(path: Path, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


def bounds_from(cand_scores: pd.DataFrame) -> tuple[str, str]:
    """(upper, lower) budget: highest / lowest lci_indep over the scored candidates; ties -> lower budget index."""
    c = cand_scores.copy()
    c["_i"] = c.alloc.map(ALLOCS.index)
    ub = c.sort_values(["lci_indep", "_i"], ascending=[False, True]).iloc[0].alloc
    lb = c.sort_values(["lci_indep", "_i"], ascending=[True, True]).iloc[0].alloc
    return str(ub), str(lb)


class Park:
    """Park et al. (2020)'s fixed targets, as in the compression grid (`run_compression_grid.prepare_training`):
    unit-norm 48-segment EG attributions of the original's predicted class on every training window, EG m = 4,
    seed 0."""

    def __init__(self, ctx, dev: str, smoke: bool):
        self.X = torch.from_numpy(ctx.tr.X).to(dev)
        self.zt = torch.from_numpy(predict_logits(ctx.net0, ctx.tr.X, ctx.dev)).to(dev)
        self.target = self.zt.argmax(1)
        self.bg = ctx.bg.to(dev)
        self.m = 2 if smoke else FT["park_m"]
        teacher = copy.deepcopy(ctx.net0).to(dev).eval()
        self.ref = unit_norm(teacher_segment_attributions(teacher, self.X, self.target, self.bg, m=self.m,
                                                          seed=0).to(dev))


def wait_for(path: Path, hours: float, what: str) -> None:
    if path.exists():
        return
    if hours <= 0:
        raise FileNotFoundError(f"{path} ({what}; run it on this machine first, or pass --wait-hours)")
    print(f"waiting for {what} ({path.name}), up to {hours:g} h ...", flush=True)
    t_end = time.time() + hours * 3600
    while not path.exists():
        if time.time() > t_end:
            raise TimeoutError(f"{path} not there after {hours:g} h ({what})")
        time.sleep(60)
    print(f"  {path.name} found", flush=True)


def build_ft(r: dict, ctx, a, ck_dir: Path, park_cache: dict):
    m, lev, s = r["method"], r["level"], r["seed"]
    dev = a.ft_device
    epochs = 1 if a.smoke else FT["epochs"]
    zt = torch.from_numpy(predict_logits(ctx.net0, ctx.tr.X, ctx.dev)).to(dev)
    extra, lr = None, FT["lr_kd"]
    src = None
    if m in ("P_fmkd", "P-ub_fmkd", "P-lb_fmkd"):
        start = m.split("_")[0]                                              # P, P-ub, P-lb
        p_rid = f"P-{pct(lev)}pct-seed{s}"
        need = p_rid + ("-chosen" if start == "P" else "")                  # bounds: after all 7 are scored
        wait_for(marker_path(ck_dir, ctx.k, a.machine_name, need), a.wait_hours, f"pipe:P:{lev}:{s}")
        p = ck_dir / f"fold{ctx.k}-{a.machine_name}-{start}-{pct(lev)}pct-seed{s}.pt"
        if not p.exists():
            raise FileNotFoundError(p)
        net, src, lr = load_ckpt(ctx, p), p.name, FT["lr_fmkd"]
        teacher = copy.deepcopy(ctx.net0).to(dev).eval()
        extra = S.fm_extra_loss(teacher, torch.from_numpy(ctx.tr.X).to(dev), s)
    elif m in ("l1_kd", "park_kd"):
        net = prune_by_score(ctx.net0, l1_scores(ctx.net0), lev)            # one-shot magnitude start
        if m == "park_kd":
            if "park" not in park_cache:
                park_cache["park"] = Park(ctx, dev, a.smoke)
            pk = park_cache["park"]
            extra = park_extra_loss(X=pk.X, target=pk.target, reference=pk.ref, baselines=pk.bg,
                                    gamma=FT["park_gamma"], m=pk.m, seed=1 + s)
    elif m == "lamp_kd":                                                     # LAMP + refit start, lr 3e-4
        net = PR.build_baseline("lamp_recon", ctx.net0, lev, S.calibration(ctx, s, S.CAL["per_cell"], a.smoke))
        lr = FT["lr_lamp_kd"]
    elif m == "random_kd":
        net = random_prune(ctx.net0, lev, s)
    else:
        raise ValueError(m)
    nnz0 = size_record(net)["n_nonzero"]
    info = finetune(net, ctx.tr, ctx.va, epochs=epochs, lr=lr, seed=s, device=dev, kd_teacher_logits=zt,
                    extra_loss=extra, log=lambda x: None)
    if info["epochs_run"] != epochs:
        raise RuntimeError(f"{run_id(r)}: ran {info['epochs_run']} epochs, expected {epochs}")
    if size_record(net)["n_nonzero"] > nnz0:
        raise RuntimeError(f"{run_id(r)}: non-zeros grew in fine-tuning")
    if not head_unpruned(net):
        raise RuntimeError(f"{run_id(r)}: head pruned")
    info["start_source"], info["lr"] = src, lr
    return net.to(ctx.dev).eval(), info


def find_9a(k: int, method: str, level: float, machine: str | None) -> Path:
    pat = f"har-grid-tinyhar-fold{k}-{machine or '*'}-{method}-{pct(level)}pct-finetune.pt"
    found = sorted(G9A.glob(pat))
    if len(found) != 1:
        raise FileNotFoundError(f"{G9A / pat}: {len(found)} matches {[f.name for f in found]} "
                                f"(pass --g9a-machine to pick the compression-grid machine)")
    return found[0]


# ------------------------------------------------------------------------------ fold loop

def run_fold(k: int, a) -> None:
    out = Path(a.out) if a.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{P}-fold{k}-{a.machine_name}-{a.worker}"
    models_csv, cand_csv, subj_csv = (Path(f"{stem}-models.csv"), Path(f"{stem}-candidates.csv"),
                                      Path(f"{stem}-per-subject-lci.csv"))
    cand_lci_csv, cand_subj_csv = Path(f"{stem}-candidate-lci.csv"), Path(f"{stem}-candidate-per-subject-lci.csv")
    if not a.resume and (models_csv.exists() or cand_csv.exists()):
        raise SystemExit(f"{stem}-* exists; pass --resume")
    done = set(pd.read_csv(models_csv).run_id) if models_csv.exists() else set()
    done_c = set(pd.read_csv(cand_csv).cand_id) if cand_csv.exists() else set()
    done_cs = set(pd.read_csv(cand_lci_csv).cand_id) if cand_lci_csv.exists() else set()
    CX.DESIGN["explain_per_subject"] = S.EXPLAIN_PER_SUBJECT
    if a.smoke:
        CX.SMOKE["explain_per_subject"] = 3
    t0 = time.perf_counter()
    ctx = CX.FoldContext(k, a.device, a.smoke, None)
    refs = S.Refs(ctx, ctx.nsamples)
    probe = S.Probe(ctx)
    ck_dir = (Path(a.out) / "ckpt") if a.out else CKPT
    attr_dir = (Path(a.out) / "attributions") if a.out else ATTR
    cfgp = Path(f"{stem}-config.json")
    if not cfgp.exists():
        cfgp.write_text(json.dumps({"command": " ".join(sys.argv), "fold": k, "device": a.device,
                                    "ft_device": a.ft_device, "machine": a.machine_name, "torch": torch.__version__,
                                    "git": R.git_info(), "started": R.now(),
                                    "explain_per_subject": S.EXPLAIN_PER_SUBJECT, "window_hashes": ctx.hashes,
                                    "ceiling50": refs.ceiling50, "calibration": S.CAL, "variants": VARIANTS,
                                    "allocs": PR.ALLOCS, "damp": PR.DAMP, "obc_damp": PR.OBC_DAMP, "ft": FT, "kd": KD,
                                    "stages": a.stages, "plan": plan(a.stages)}, indent=2, default=str),
                        encoding="utf-8")
    base = {"fold": k, "machine_name": a.machine_name, "device": a.device, "ceiling50": refs.ceiling50}
    park_cache: dict = {}

    def finish(r, rid, net, info, t_build, t_ft, ts, extra=None):
        o, rows = S.score(ctx, refs, net, f"{TAG}-{rid}", True, ctx.nsamples, attr_dir / f"fold{k}-{rid}.npz")
        o.update(S.output_kl(ctx, net))
        sz = size_record(net)
        S.append_rows(models_csv, [{**base, "run_id": rid, **r, **(extra or {}), **o, "build_seconds": t_build,
                                 "ft_seconds": t_ft, "start_source": info.get("start_source"),
                                 "lr": info.get("lr"), "epochs_run": info.get("epochs_run"),
                                 "n_nonzero": sz["n_nonzero"], "seconds_total": time.perf_counter() - ts}])
        if rows:
            S.append_rows(subj_csv, [{**base, "run_id": rid, **r, **x} for x in rows])
        print(f"fold {k} {rid}: F1 {o['f1']:.3f} acc {o['accuracy']:.3f} indep {o.get('lci_indep', float('nan')):.3f} "
              f"occ {o.get('occ_lci', float('nan')):.3f} cal_kl {o['cal_kl']:.4f} nnz {sz['n_nonzero']} "
              f"[{time.perf_counter() - ts:.0f}s, total {time.perf_counter() - t0:.0f}s]", flush=True)

    def score_candidates(r, rid, cands, chosen):
        """Bounds: score every feasible candidate (resumable), then save P-ub / P-lb checkpoints."""
        for _, c in cands.iterrows():
            cid = c.cand_id
            if cid in done_cs:
                continue
            tc = time.perf_counter()
            net = load_ckpt(ctx, ck_dir / "cand" / f"fold{k}-{a.machine_name}-{cid}.pt")
            o, rows = S.score(ctx, refs, net, f"{TAG}-{cid}", True, ctx.nsamples, attr_dir / f"fold{k}-{cid}.npz")
            o.update(S.output_kl(ctx, net))
            S.append_rows(cand_lci_csv, [{**base, "cand_id": cid, "run_id": rid, **r, "alloc": c.alloc,
                                       "chosen_by_kl": c.alloc == chosen, "own_kl": c.own_kl, **o,
                                       "build_seconds": c.build_seconds, "score_seconds": time.perf_counter() - tc}])
            if rows:
                S.append_rows(cand_subj_csv, [{**base, "cand_id": cid, "run_id": rid, **r, "alloc": c.alloc, **x}
                                           for x in rows])
            done_cs.add(cid)
            print(f"fold {k} {cid} scored: indep {o.get('lci_indep', float('nan')):.3f} "
                  f"[{time.perf_counter() - tc:.0f}s]", flush=True)
        sc = pd.read_csv(cand_lci_csv)
        sc = sc[sc.run_id == rid]
        if set(sc.cand_id) != set(cands.cand_id):
            raise RuntimeError(f"fold {k} {rid}: candidate scores missing")
        ub, lb = bounds_from(sc)
        for tag_, al in (("ub", ub), ("lb", lb)):
            dst = ck_dir / f"fold{k}-{a.machine_name}-P-{tag_}-{pct(r['level'])}pct-seed{r['seed']}.pt"
            copy_atomic(ck_dir / "cand" / f"fold{k}-{a.machine_name}-{rid}-{al}.pt", dst)
        print(f"fold {k} {rid}: bounds ub {ub} ({sc.lci_indep.max():.3f}) lb {lb} ({sc.lci_indep.min():.3f}) "
              f"chosen {chosen}", flush=True)
        return {"ub": ub, "lb": lb, "ub_lci_indep": float(sc.lci_indep.max()),
                "lb_lci_indep": float(sc.lci_indep.min())}

    for r in plan(a.stages):
        rid = run_id(r)
        mk = marker_path(ck_dir, k, a.machine_name, rid)
        if rid in done and (r["stage"] == "ref" or mk.exists()):
            continue
        if rid in done and r["stage"] in ("base", "ft", "ext"):     # stopped between its row and its marker
            write_marker(mk, {"recovered": True})
            continue
        ts = time.perf_counter()
        if r["stage"] == "ref":
            f1, acc = S.f1_accuracy(ctx, ctx.net0)
            S.append_rows(models_csv, [{**base, "run_id": rid, **r, "f1": f1, "accuracy": acc, "lci": 1.0,
                                     "lci_indep": refs.ceiling50, "self_lci": refs.ceiling50, "occ_lci": 1.0,
                                     "agree": 1.0, **S.output_kl(ctx, ctx.net0),
                                     "n_nonzero": size_record(ctx.net0)["n_nonzero"]}])
            done.add(rid)
            print(f"fold {k} original: F1 {f1:.3f} acc {acc:.3f} ceiling {refs.ceiling50:.3f}", flush=True)
            continue
        if r["stage"] == "pipe":
            v = VARIANTS[r["method"]]
            Xc = cal_set(ctx, v, r["seed"], a.smoke)
            ref_own = S.logp(ctx.net0, Xc, ctx.dev)
            allocs = ALLOCS if v["budget"] == "kl" else ("a0",)
            for al in allocs:
                cid = f"{rid}-{al}"
                if cid in done_c:
                    continue
                tc = time.perf_counter()
                try:
                    net, keep = build_candidate(ctx, v, r["level"], al, Xc)
                except RuntimeError as e:
                    if "infeasible" not in str(e):
                        raise
                    S.append_rows(cand_csv, [{**base, "cand_id": cid, "run_id": rid, **r, "alloc": al,
                                           "feasible": False}])
                    done_c.add(cid)
                    print(f"fold {k} {cid}: infeasible at this level, skipped", flush=True)
                    continue
                check(net, cid, keep)
                tb = time.perf_counter() - tc
                save_ckpt(net, ck_dir / "cand" / f"fold{k}-{a.machine_name}-{cid}.pt", cid, k)
                S.append_rows(cand_csv, [{**base, "cand_id": cid, "run_id": rid, **r, "alloc": al, "feasible": True,
                                       "n_cal": len(Xc), **probe(net, Xc, ref_own), "build_seconds": tb}])
                done_c.add(cid)
                print(f"fold {k} {cid} built [{tb:.0f}s]", flush=True)
            cands = pd.read_csv(cand_csv)
            cands = cands[(cands.run_id == rid) & (cands.feasible.astype(bool))]
            if not len(cands) or "a0" not in set(cands.alloc) or not set(cands.alloc) <= set(allocs):
                raise RuntimeError(f"fold {k} {rid}: candidates missing")
            cands = cands.assign(_i=cands.alloc.map(ALLOCS.index))
            best = cands.sort_values(["own_kl", "_i"]).iloc[0]          # lowest own-set KL; ties -> lower index
            dst = ck_dir / f"fold{k}-{a.machine_name}-{rid}.pt"
            if rid not in done:
                copy_atomic(ck_dir / "cand" / f"fold{k}-{a.machine_name}-{rid}-{best.alloc}.pt", dst)
                net = load_ckpt(ctx, dst)
                finish(r, rid, net, {}, float(cands.build_seconds.sum()), 0.0, ts,
                       {"alloc": best.alloc, "n_candidates": len(cands), "own_kl": best.own_kl,
                        **{c: best[c] for c in best.index if c.startswith("d_") or c.endswith("_acc")}})
                done.add(rid)
            info = {"alloc": str(best.alloc), "n_candidates": int(len(cands))}
            write_marker(marker_path(ck_dir, k, a.machine_name, f"{rid}-chosen"), info)   # P_fmkd can start
            if v["bounds"]:
                info.update(score_candidates(r, rid, cands, best.alloc))
            write_marker(mk, info)
        elif r["stage"] == "base":
            net = build_base(r, ctx, a.smoke)
            t_build = time.perf_counter() - ts
            save_ckpt(net, ck_dir / f"fold{k}-{a.machine_name}-{rid}.pt", rid, k)
            finish(r, rid, net, {}, t_build, 0.0, ts, probe(net, None, None))
            done.add(rid)
            write_marker(mk, {})
        elif r["stage"] == "ft":
            net, info = build_ft(r, ctx, a, ck_dir, park_cache)
            t_ft = time.perf_counter() - ts
            save_ckpt(net, ck_dir / f"fold{k}-{a.machine_name}-{rid}.pt", rid, k)
            finish(r, rid, net, info, 0.0, t_ft, ts, probe(net, None, None))
            done.add(rid)
            write_marker(mk, {"start_source": info.get("start_source")})
        elif r["stage"] == "ext":
            src = find_9a(k, "park_kd", r["level"], a.g9a_machine)
            dst = ck_dir / f"fold{k}-{a.machine_name}-{rid}.pt"
            copy_atomic(src, dst)
            net = load_ckpt(ctx, dst)
            if not head_unpruned(net) or not net.prune_masks:
                raise RuntimeError(f"{src.name}: not a pruned compression-grid model with an unpruned head")
            finish(r, rid, net, {"start_source": src.name}, 0.0, 0.0, ts, probe(net, None, None))
            done.add(rid)
            write_marker(mk, {"start_source": src.name})
    print(f"fold {k} stages done in {time.perf_counter() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--stages", nargs="+", default=[])
    ap.add_argument("--block", choices=list(BLOCKS), default=None, help="a validation block (BLOCKS)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="building / scoring device")
    ap.add_argument("--ft-device", choices=["cpu", "cuda"], default="cuda", help="fine-tuning device")
    ap.add_argument("--machine-name", default=R.machine_name())
    ap.add_argument("--g9a-machine", default=None, help="machine name in the compression-grid checkpoint names (ext stage)")
    ap.add_argument("--wait-hours", type=float, default=0.0,
                    help="ft stages from P: wait up to this long for pipe:P (another terminal) to finish")
    ap.add_argument("--worker", default="all")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.stages = (BLOCKS[a.block] if a.block else []) + list(a.stages)
    if not a.stages:
        ap.error("give --stages and / or --block")
    plan(a.stages)                                   # validate every stage before any work
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.ft_device == "cuda" and any(s.startswith("ft:") for s in a.stages) and not torch.cuda.is_available():
        ap.error("--ft-device cuda but CUDA is not available")
    for k in a.folds:
        run_fold(k, a)


if __name__ == "__main__":
    main()
