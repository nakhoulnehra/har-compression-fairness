"""Paper runs (2026-11-29 -> 12-02): the final pipeline, its baselines, ablations and the retraining setting.
HARTH inner validation only (HAR70+ and the folds' test subjects are never loaded here; the held-out test reuses
gap_study_v4.test_confirm on the checkpoints this script saves).

    $env:PYTHONPATH = "bit-reduction-test"
    python -m paper_study.run_paper --folds 0 --stages ref pipe:P:0.8:0 --device cpu --threads 3 --worker p --resume
    python -m paper_study.run_paper --folds 0 --stages ref pipe:P:0.8:0 base:random_fullrecon:0.8:0 \
        ft:P_fmkd:0.8:0 ft:park_kd:0.8:0 --smoke --ft-device cuda --out <scratchpad>      (pipeline check)

No new method piece. The pipeline (P) chains existing, published parts:
  1. calibration: the fold's ~980 class x subject stratified training windows (v3 `calibration`, labels only used
     for stratified sampling) plus one blended copy per window (v4 `blend`, mixup-style; Zhang et al. 2018);
  2. masks: OBC / exact OBS per layer (Frantar et al. 2022; v5 `obc_prune`), for each of v5's 7 layer-group budgets;
  3. refit: full layer-wise least-squares reconstruction of every unit (v3 `full_reconstruct`, ridge 0.01);
  4. budget choice: the candidate with the lowest output KL(original || model) on the calibration set
     (label-free, backprop-free; SPDY / OWL-style criterion, Frantar & Alistarh 2022, Yin et al. 2024).
  Optional stage 2 (retraining allowed): fmkd 20 epochs, lr 3e-4 (v4 / v5 recipe) from P's model.

Stages (repeatable; seeds comma-separated, quote the comma in PowerShell):
  ref                                  the uncompressed model (upper bound)
  pipe:<variant>:<level>:<seeds>       P and its ablations (VARIANTS below)
  base:<method>:<level>:<seeds>        one-shot baselines: l1_fullrecon (magnitude, common), obc_fullrecon (best
                                       existing one shot), wanda_fullrecon, sparsegpt_fullrecon (well-known),
                                       random_fullrecon (lower bound); all with the same ~980 windows and refit
  ft:<method>:<level>:<seeds>          retraining setting, 20 epochs: P_fmkd (stage 2 of P; needs pipe:P on this
                                       machine), l1_kd (common: 9A start, KD, lr 1e-4), park_kd (Park et al. 2020
                                       attribution matching + KD, 9A recipe: gamma_P 1, EG m 4, lr 1e-4),
                                       random_kd (lower bound: random mask + KD, lr 1e-4)

Scoring = gap_study_v3.confirm.score (unchanged): 50 explain windows per inner-val subject, SHAP GradientExplainer
nsamples 200, lci_indep (model SHAP seed 1 vs original seed 0), occlusion LCI, agreement; plus output KL.
Output: results/paper-final/validation/; checkpoints data/processed/har/checkpoints/paper-final/.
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

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "bit-reduction-test"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bitred.context as BC  # noqa: E402
import gap_study_v3.baselines as GB  # noqa: E402
import gap_study_v3.confirm as C3  # noqa: E402
import gap_study_v4.run_v4 as V4  # noqa: E402
import gap_study_v5.baselines_v5 as B5  # noqa: E402
from gap_study_v5.run_v5 import output_kl  # noqa: E402
from har import runlog as R  # noqa: E402
from har.compression import (KD, finetune, head_unpruned, l1_scores, predict_logits, prune_by_score,  # noqa: E402
                             prunable_tensors, size_record, teacher_segment_attributions, unit_norm)
from har.xgp import make_extra_loss  # noqa: E402
from har.xgp4 import iterative_prune_budget, uniform_keep_counts  # noqa: E402
from tradeoff_study.run_oneshot import Probe, logp  # noqa: E402

OUT = ROOT / "results" / "paper-final" / "validation"
P = "paper-final-validation-tinyhar"
CKPT = C3.CHECKPOINT_DIR / "paper-final"
ATTR = C3.PROCESSED_DIR / "paper-final" / "attributions"
ALLOCS = tuple(B5.ALLOCS)          # a0 (uniform) ... a6
FT = {"epochs": 20, "lr_fmkd": 3e-4, "lr_kd": 1e-4, "park_gamma": 1.0, "park_m": 4}

# cal: mix = ~980 + one blend each, plain = ~980; n = random subset of the ~980 before blending (None = all)
# masks: obc | l1 (magnitude, K = 5 nested, refit each step); refit: full layer-wise refit after the masks
# budget: kl = lowest own-set output KL over the 7 group budgets; uniform = a0 only
VARIANTS = {
    "P":         {"cal": "mix", "n": None, "masks": "obc", "refit": True, "budget": "kl"},     # the pipeline
    "P-noblend": {"cal": "plain", "n": None, "masks": "obc", "refit": True, "budget": "kl"},   # - blended windows
    "P-uniform": {"cal": "mix", "n": None, "masks": "obc", "refit": True, "budget": "uniform"},  # - budget choice
    "P-l1mask":  {"cal": "mix", "n": None, "masks": "l1", "refit": True, "budget": "kl"},      # - OBC masks
    "P-norefit": {"cal": "mix", "n": None, "masks": "obc", "refit": False, "budget": "kl"},    # - full refit
    "P-n64":     {"cal": "mix", "n": 64, "masks": "obc", "refit": True, "budget": "kl"},       # calibration size
    "P-n256":    {"cal": "mix", "n": 256, "masks": "obc", "refit": True, "budget": "kl"},
}
BASES = ("l1_fullrecon", "obc_fullrecon", "wanda_fullrecon", "sparsegpt_fullrecon", "random_fullrecon")
FTS = ("P_fmkd", "l1_kd", "park_kd", "random_kd")


def plan(stages: list[str]) -> list[dict]:
    rows = []
    for st in stages:
        if st == "ref":
            rows.append({"stage": "ref", "method": "original", "level": 0.0, "seed": 0})
            continue
        kind, m, lev, ss = st.split(":")
        ok = {"pipe": VARIANTS, "base": BASES, "ft": FTS}
        if kind not in ok or m not in ok[kind]:
            raise ValueError(st)
        for s in (int(x) for x in ss.split(",")):
            rows.append({"stage": kind, "method": m, "level": float(lev), "seed": s})
    return rows


def run_id(r: dict) -> str:
    return f"{r['method']}-{int(round(r['level'] * 100))}pct-seed{r['seed']}"


# ------------------------------------------------------------------------------ builders

def cal_set(ctx, v: dict, seed: int, smoke: bool) -> torch.Tensor:
    Xc = C3.calibration(ctx, seed, C3.CAL["per_cell"], smoke)
    if v["n"] is not None and not smoke:
        g = torch.Generator().manual_seed(500 + seed)
        Xc = Xc[torch.randperm(len(Xc), generator=g)[: v["n"]].to(Xc.device)]
    return V4.blend(Xc, seed) if v["cal"] == "mix" else Xc


def check(net, rid: str, keep: dict) -> None:
    if not head_unpruned(net):
        raise RuntimeError(f"{rid}: head pruned")
    params = dict(net.named_parameters())
    for t, m in net.prune_masks.items():
        if int(m.sum()) != keep[t]:
            raise RuntimeError(f"{rid} {t}: kept {int(m.sum())}, expected {keep[t]}")
        if torch.any(params[t].detach()[~m.to(params[t].device)] != 0):
            raise RuntimeError(f"{rid}: pruned weight non-zero in {t}")


def build_candidate(ctx, v: dict, level: float, alloc: str, Xc: torch.Tensor):
    keep = B5.alloc_keep_counts(ctx.net0, level, alloc)          # raises if infeasible at this level
    if v["masks"] == "obc":
        net = B5.obc_prune(ctx.net0, level, Xc, keep_counts=keep)
        if v["refit"]:
            GB.full_reconstruct(net, ctx.net0, Xc, damp=GB.DAMP)
    else:                                                        # magnitude masks, l1_fullrecon's schedule
        recon = (lambda n: GB.full_reconstruct(n, ctx.net0, Xc, damp=GB.DAMP)) if v["refit"] else None
        net, _ = iterative_prune_budget(ctx.net0, keep, K=GB.K_STEPS, beta=0.0, importance_fn=None,
                                        recon_fn=recon, log=lambda x: None)
    net.prune_sparsity = level
    return net.eval(), keep


def random_prune(net0, level: float, seed: int):
    """Random unstructured masks, uniform per-tensor counts (= prune_by_score's), seeded."""
    g = torch.Generator().manual_seed(31_000 + seed)
    scores = {n: torch.rand(getattr(m, q).shape, generator=g) for n, m, q in prunable_tensors(net0)}
    return prune_by_score(net0, scores, level)


def build_base(r: dict, ctx, smoke: bool):
    m, lev, s = r["method"], r["level"], r["seed"]
    Xc = C3.calibration(ctx, s, C3.CAL["per_cell"], smoke)
    if m in ("l1_fullrecon", "wanda_fullrecon"):
        net = GB.build(m, ctx.net0, lev, Xc, log=lambda x: None)
    elif m in ("obc_fullrecon", "sparsegpt_fullrecon"):
        net, _ = B5.build(m, ctx.net0, lev, Xc)
    elif m == "random_fullrecon":
        net = random_prune(ctx.net0, lev, s)
        GB.full_reconstruct(net, ctx.net0, Xc, damp=GB.DAMP)
    else:
        raise ValueError(m)
    check(net, run_id(r), uniform_keep_counts(ctx.net0, lev))
    net.prune_sparsity = lev
    return net.eval()


def load_ckpt(ctx, path: Path):
    return C3.load_ckpt(ctx, path)


def save_ckpt(net, path: Path, rid: str, k: int, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"run_id": rid, "fold": k, "state_dict": {n: t.cpu() for n, t in net.state_dict().items()},
                "prune_masks": {n: m.cpu() for n, m in net.prune_masks.items()}, **(extra or {})}, path)


class Park:
    """Park et al. (2020)'s fixed targets, as 9A (`run_compression_grid.prepare_training`): unit-norm 48-segment EG
    attributions of the original's predicted class on every training window, EG m = 4, seed 0."""

    def __init__(self, ctx, dev: str, smoke: bool):
        self.X = torch.from_numpy(ctx.tr.X).to(dev)
        self.zt = torch.from_numpy(predict_logits(ctx.net0, ctx.tr.X, ctx.dev)).to(dev)
        self.target = self.zt.argmax(1)
        self.bg = ctx.bg.to(dev)
        self.m = 2 if smoke else FT["park_m"]
        teacher = copy.deepcopy(ctx.net0).to(dev).eval()
        self.ref = unit_norm(teacher_segment_attributions(teacher, self.X, self.target, self.bg, m=self.m,
                                                          seed=0).to(dev))


def build_ft(r: dict, ctx, a, ck_dir: Path, park_cache: dict):
    m, lev, s = r["method"], r["level"], r["seed"]
    dev = a.ft_device
    epochs = 1 if a.smoke else FT["epochs"]
    zt = torch.from_numpy(predict_logits(ctx.net0, ctx.tr.X, ctx.dev)).to(dev)
    extra, lr = None, FT["lr_kd"]
    src = None
    if m == "P_fmkd":
        p = ck_dir / f"fold{ctx.k}-{a.machine_name}-P-{int(round(lev * 100))}pct-seed{s}.pt"
        if not p.exists():
            raise FileNotFoundError(f"{p} (run pipe:P:{lev}:{s} on this machine first)")
        net, src, lr = load_ckpt(ctx, p), p.name, FT["lr_fmkd"]
        teacher = copy.deepcopy(ctx.net0).to(dev).eval()
        extra = V4.fm_extra_loss(teacher, torch.from_numpy(ctx.tr.X).to(dev), s)
    elif m in ("l1_kd", "park_kd"):
        net = prune_by_score(ctx.net0, l1_scores(ctx.net0), lev)            # 9A's one-shot magnitude start
        if m == "park_kd":
            if "park" not in park_cache:
                park_cache["park"] = Park(ctx, dev, a.smoke)
            pk = park_cache["park"]
            extra = make_extra_loss("park", X=pk.X, target=pk.target, reference=pk.ref, baselines=pk.bg,
                                    gamma=FT["park_gamma"], m=pk.m, seed=1 + s)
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
    info["start_source"], info["lr"] = src, lr
    return net.to(ctx.dev).eval(), info


# ------------------------------------------------------------------------------ fold loop

def run_fold(k: int, a) -> None:
    out = Path(a.out) if a.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{P}-fold{k}-{a.machine_name}-{a.worker}"
    models_csv, cand_csv, subj_csv = (Path(f"{stem}-models.csv"), Path(f"{stem}-candidates.csv"),
                                      Path(f"{stem}-per-subject-lci.csv"))
    if not a.resume and (models_csv.exists() or cand_csv.exists()):
        raise SystemExit(f"{stem}-* exists; pass --resume")
    done = set(pd.read_csv(models_csv).run_id) if models_csv.exists() else set()
    done_c = set(pd.read_csv(cand_csv).cand_id) if cand_csv.exists() else set()
    BC.DESIGN["explain_per_subject"] = C3.EXPLAIN_PER_SUBJECT
    if a.smoke:
        BC.SMOKE["explain_per_subject"] = 3
    t0 = time.perf_counter()
    ctx = BC.FoldContext(k, a.device, a.smoke, None)
    refs = C3.Refs(ctx, ctx.nsamples)
    probe = Probe(ctx)
    ck_dir = (Path(a.out) / "ckpt") if a.out else CKPT
    attr_dir = (Path(a.out) / "attributions") if a.out else ATTR
    cfgp = Path(f"{stem}-config.json")
    if not cfgp.exists():
        cfgp.write_text(json.dumps({"command": " ".join(sys.argv), "fold": k, "device": a.device,
                                    "ft_device": a.ft_device, "machine": a.machine_name, "torch": torch.__version__,
                                    "git": R.git_info(),
                                    "explain_per_subject": C3.EXPLAIN_PER_SUBJECT, "window_hashes": ctx.hashes,
                                    "ceiling50": refs.ceiling50, "calibration": C3.CAL, "variants": VARIANTS,
                                    "allocs": B5.ALLOCS, "damp": GB.DAMP, "obc_damp": B5.OBC_DAMP, "ft": FT, "kd": KD,
                                    "plan": plan(a.stages)}, indent=2, default=str), encoding="utf-8")
    base = {"fold": k, "machine_name": a.machine_name, "device": a.device, "ceiling50": refs.ceiling50}
    park_cache: dict = {}

    def finish(r, rid, net, info, t_build, t_ft, ts, extra=None):
        o, rows = C3.score(ctx, refs, net, f"pf-{rid}", True, ctx.nsamples, attr_dir / f"fold{k}-{rid}.npz")
        o.update(output_kl(ctx, net))
        sz = size_record(net)
        C3._append(models_csv, [{**base, "run_id": rid, **r, **(extra or {}), **o, "build_seconds": t_build,
                                 "ft_seconds": t_ft, "start_source": info.get("start_source"),
                                 "lr": info.get("lr"), "epochs_run": info.get("epochs_run"),
                                 "n_nonzero": sz["n_nonzero"], "seconds_total": time.perf_counter() - ts}])
        if rows:
            C3._append(subj_csv, [{**base, "run_id": rid, **r, **x} for x in rows])
        print(f"fold {k} {rid}: F1 {o['f1']:.3f} acc {o['accuracy']:.3f} indep {o.get('lci_indep', float('nan')):.3f} "
              f"occ {o.get('occ_lci', float('nan')):.3f} cal_kl {o['cal_kl']:.4f} nnz {sz['n_nonzero']} "
              f"[{time.perf_counter() - ts:.0f}s, total {time.perf_counter() - t0:.0f}s]", flush=True)

    for r in plan(a.stages):
        rid = run_id(r)
        if rid in done:
            continue
        ts = time.perf_counter()
        if r["stage"] == "ref":
            f1, acc = C3._f1acc(ctx, ctx.net0)
            C3._append(models_csv, [{**base, "run_id": rid, **r, "f1": f1, "accuracy": acc, "lci": 1.0,
                                     "lci_indep": refs.ceiling50, "self_lci": refs.ceiling50, "occ_lci": 1.0,
                                     "agree": 1.0, **output_kl(ctx, ctx.net0),
                                     "n_nonzero": size_record(ctx.net0)["n_nonzero"]}])
            print(f"fold {k} original: F1 {f1:.3f} acc {acc:.3f} ceiling {refs.ceiling50:.3f}", flush=True)
            continue
        if r["stage"] == "pipe":
            v = VARIANTS[r["method"]]
            Xc = cal_set(ctx, v, r["seed"], a.smoke)
            ref_own = logp(ctx.net0, Xc, ctx.dev)
            allocs = ALLOCS if v["budget"] == "kl" else ("a0",)
            t_build = 0.0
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
                    C3._append(cand_csv, [{**base, "cand_id": cid, "run_id": rid, **r, "alloc": al,
                                           "feasible": False}])
                    print(f"fold {k} {cid}: infeasible at this level, skipped", flush=True)
                    continue
                check(net, cid, keep)
                tb = time.perf_counter() - tc
                save_ckpt(net, ck_dir / "cand" / f"fold{k}-{a.machine_name}-{cid}.pt", cid, k)
                C3._append(cand_csv, [{**base, "cand_id": cid, "run_id": rid, **r, "alloc": al, "feasible": True,
                                       "n_cal": len(Xc), **probe(net, Xc, ref_own), "build_seconds": tb}])
                print(f"fold {k} {cid} built [{tb:.0f}s]", flush=True)
            cands = pd.read_csv(cand_csv)
            cands = cands[(cands.run_id == rid) & (cands.feasible.astype(bool))]
            if not len(cands) or not set(cands.alloc) >= {"a0"}:
                raise RuntimeError(f"fold {k} {rid}: candidates missing")
            best = cands.sort_values(["own_kl", "alloc"]).iloc[0]       # lowest own-set KL; ties -> lower index
            src = ck_dir / "cand" / f"fold{k}-{a.machine_name}-{rid}-{best.alloc}.pt"
            dst = ck_dir / f"fold{k}-{a.machine_name}-{rid}.pt"
            shutil.copyfile(src, dst)
            net = load_ckpt(ctx, dst)
            t_build = float(cands.build_seconds.sum())
            finish(r, rid, net, {}, t_build, 0.0, ts,
                   {"alloc": best.alloc, "n_candidates": len(cands), "own_kl": best.own_kl,
                    **{c: best[c] for c in best.index if c.startswith("d_") or c.endswith("_acc")}})
        elif r["stage"] == "base":
            net = build_base(r, ctx, a.smoke)
            t_build = time.perf_counter() - ts
            save_ckpt(net, ck_dir / f"fold{k}-{a.machine_name}-{rid}.pt", rid, k)
            finish(r, rid, net, {}, t_build, 0.0, ts, probe(net, None, None))
        elif r["stage"] == "ft":
            net, info = build_ft(r, ctx, a, ck_dir, park_cache)
            t_ft = time.perf_counter() - ts
            save_ckpt(net, ck_dir / f"fold{k}-{a.machine_name}-{rid}.pt", rid, k)
            finish(r, rid, net, info, 0.0, t_ft, ts, probe(net, None, None))
    print(f"fold {k} stages {a.stages} done in {time.perf_counter() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--stages", nargs="+", default=["ref"])
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="building / scoring device")
    ap.add_argument("--ft-device", choices=["cpu", "cuda"], default="cuda", help="fine-tuning device")
    ap.add_argument("--machine-name", default=R.machine_name())
    ap.add_argument("--worker", default="all")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    for k in a.folds:
        run_fold(k, a)


if __name__ == "__main__":
    main()
