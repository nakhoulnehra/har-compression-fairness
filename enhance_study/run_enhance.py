"""Enhancement study (2026-11-29 night, Ansel): can the chosen one-shot pipeline P be made better, with a piece
that is ours? HARTH inner validation only (HAR70+ and the folds' test subjects are never loaded here).

P (paper_study.run_paper, unchanged): ~980 stratified training windows + one blend each (mixcal); OBC masks per layer
(v5 obc_prune) for each of v5's 7 group budgets; full layer-wise ridge refit to the original unit outputs; keep the
candidate with the lowest output KL on its own calibration set.

Our additions (both backprop-free, label-free, no training):
  T  "explanation-path tangent rows" (ours). GradientExplainer's attribution of segment s is
     phi_s(x) = sum_{t in s} (x - b)_t E_a[d f_c / d z_t] at z = b + a (x - b). With r_s a Rademacher sign per
     (axis, segment) and v = (x - b) * r, E_r[(v . g)^2] = sum_s (sum_{t in s} (x - b)_t g_t)^2 = ||Delta phi(z)||^2
     for g = grad f_S(z) - grad f_T(z) (Hutchinson). v . grad f(z) is the directional derivative, which is linear in
     every unit's weights given that unit's input tangent. So we add, to every unit's least-squares problem (OBC
     Hessian and refit), rows (J_S v at z  ->  W0 J_T v at z): the unit's input tangent in the compressed model and
     the original unit's output tangent, computed by central finite differences in float64 (forward passes only).
     Tangent rows are weighted so their input energy equals beta x the value rows' energy (beta = 1, fixed a
     priori). Value rows are dominated by the mean activation; tangents are offset-free, which is what attributions
     depend on. x = the ~980 calibration windows, b = random windows of the explainer's background (training
     windows), a ~ U(0, 1).
  A  "asymmetric interleaved OBC" (existing idea: GPTAQ / GPTQv2, Li et al. 2025, for quantization; here for OBC
     pruning). Per unit in forward order: W* = dense ridge solution of min ||W X_S - W0 X_T|| on the compressed
     model's current inputs, then OBC on W* with the same Hessian (bias kept, never pruned), then the ridge refit
     under the mask; the next unit sees the refitted inputs. Masks are chosen for the objective the refit solves.
     After the pass, P's full refit runs once more (with T rows if T is on).

Variants: P (reproduction of paper_study P, same code path), P+T, P+A, P+A+T.

    $env:PYTHONPATH = "bit-reduction-test"
    python -m enhance_study.run_enhance --folds 0 --variants P PT PA PAT --seeds 0 --threads 3 --worker w0 --resume
    python -m enhance_study.run_enhance --folds 0 --variants P PAT --seeds 0 --smoke --out <scratchpad>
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

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "bit-reduction-test"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bitred.context as BC  # noqa: E402
import gap_study_v3.baselines as GB  # noqa: E402
import gap_study_v3.confirm as C3  # noqa: E402
import gap_study_v5.baselines_v5 as B5  # noqa: E402
import paper_study.run_paper as PS  # noqa: E402
from gap_study_v5.run_v5 import output_kl  # noqa: E402
from har import runlog as R  # noqa: E402
from har.compression import size_record  # noqa: E402
from har.xgp3 import ridge_refit_rows  # noqa: E402
from tradeoff_study.run_oneshot import Probe, kl, logp  # noqa: E402

OUT = ROOT / "results" / "enhance-study" / "validation"
P = "enhance-study-validation-tinyhar"
CKPT = C3.CHECKPOINT_DIR / "enhance-study"
ATTR = C3.PROCESSED_DIR / "enhance-study" / "attributions"
TAG = "enh1"          # SHAP cache tag prefix; bump when a builder changes
ALLOCS = tuple(B5.ALLOCS)
TAN = {"beta": 1.0, "eps": 1e-3, "seed0": 21_000}
VARIANTS = {"P": (False, False), "PT": (False, True), "PA": (True, False), "PAT": (True, True),   # (asym, tangent)
            "PATq": (True, True),           # round 2 (01:55): PAT with beta = 0.25
            "PAM": (True, True)}            # round 3 (04:00): tangent rows in the mask choice only, value-only refits
MASK_ONLY = {"PAM"}
BETA = {"PATq": 0.25}                       # tangent weight per variant (default TAN["beta"] = 1)


# ------------------------------------------------------------------------------ tangent rows

def tangent_points(ctx, X: torch.Tensor, seed: int, beta_dirs: str = "seg") -> tuple[torch.Tensor, torch.Tensor]:
    """One path point and one direction per window of X: z = b + a (x - b), v = (x - b) * r, r = a Rademacher
    sign per (axis, 16-sample segment); b a random background (training) window, a ~ U(0, 1)."""
    g = torch.Generator().manual_seed(TAN["seed0"] + seed)
    Xc = X.detach().cpu().double()
    bg = ctx.bg.detach().cpu().double()
    n = len(Xc)
    b = bg[torch.randint(0, len(bg), (n,), generator=g)]
    a = torch.rand(n, 1, 1, generator=g, dtype=torch.float64)
    r = (torch.randint(0, 2, (n, C3.C, C3.NSEG), generator=g) * 2 - 1).double().repeat_interleave(C3.SEG, dim=2)
    z = b + a * (Xc - b)
    v = (Xc - b) * r
    return z, v


def unit_tangent_grams(net_d, net0_d, Z, V, kind: str, name: str, has_bias: bool, eps: float, bs: int = 256):
    """sum T^T T and T^T Ty over the tangent points: T = the unit's input tangent rows in net_d (compressed model,
    float64), Ty = the original unit's output tangent rows in net0_d; central differences."""
    Ht = Gt = None
    for i in range(0, len(Z), bs):
        z, v = Z[i:i + bs], V[i:i + bs]
        zz = torch.cat([z + eps * v, z - eps * v])
        Xr, _ = GB.unit_rows(net_d, zz, kind, name)
        _, Yr = GB.unit_rows(net0_d, zz, kind, name)
        h = len(Xr) // 2
        T = ((Xr[:h] - Xr[h:]) / (2 * eps)).detach()
        Ty = ((Yr[:h] - Yr[h:]) / (2 * eps)).detach()
        if has_bias:
            T = torch.cat([T, torch.zeros(len(T), 1, dtype=T.dtype)], 1)
        Ht = T.T @ T if Ht is None else Ht + T.T @ T
        Gt = T.T @ Ty if Gt is None else Gt + T.T @ Ty
    return Ht, Gt


def combined_grams(net, net0, net0_d, Xv, tang, kind, name, has_bias):
    """Value grams (v3 unit_grams, unchanged) plus beta-weighted tangent grams (float64, on CPU)."""
    H, G, _ = GB.unit_grams(net, net0, Xv, kind, name, has_bias)
    H, G = H.detach().cpu().double(), G.detach().cpu().double()
    info = {}
    if tang is not None:
        Z, V = tang
        net_d = copy.deepcopy(net).cpu().double().eval()
        Ht, Gt = unit_tangent_grams(net_d, net0_d, Z, V, kind, name, has_bias, TAN["eps"])
        d = H.shape[0] - (1 if has_bias else 0)
        w = TAN["beta"] * float(torch.diagonal(H)[:d].sum()) / max(float(torch.diagonal(Ht)[:d].sum()), 1e-30)
        H, G = H + w * Ht, G + w * Gt
        info["w"] = w
    return H, G, info


def refit_all(net, net0, net0_d, Xv, tang) -> None:
    """P's full refit (v3 full_reconstruct: forward order, row-wise ridge, masks fixed) with optional tangent rows."""
    if tang is None:
        GB.full_reconstruct(net, net0, Xv, damp=GB.DAMP)
        return
    nnz0 = GB.prunable_nonzero(net)
    for kind, name in GB.UNITS:
        W, b = GB.unit_weight(net, kind, name)
        has_bias = b is not None
        H, G, _ = combined_grams(net, net0, net0_d, Xv, tang, kind, name, has_bias)
        keep = GB.unit_mask(net, kind, name).cpu()
        theta = (torch.cat([W, b[:, None]], 1) if has_bias else W).detach().cpu().double()
        sol = ridge_refit_rows(H, G, keep, has_bias, GB.DAMP, old=theta)
        d = keep.shape[1]
        Wc = W.detach().cpu()
        Wn = sol[:, :d].to(W.dtype)
        Wn = torch.where(keep & (Wn == 0), Wc, Wn) * keep.to(W.dtype)
        bn = None
        if has_bias:
            bn = sol[:, -1].to(b.dtype)
            bn = torch.where(bn == 0, b.detach().cpu(), bn)
            bn = bn.to(b.device)
        GB.set_unit_weight(net, kind, name, Wn.to(W.device), bn)
    GB._check_masks_fixed(net, nnz0)


def obc_pass(net0, keep_counts: dict, Xv, tang, asym: bool, mask_only: bool = False, refit_unit: bool = True):
    """OBC in forward order. asym=False, tang=None: identical to v5 obc_prune. Otherwise the unit's Hessian carries
    the tangent rows, and with asym the OBC starts from the dense ridge solution of the asymmetric problem
    (bias as an unprunable column) and the unit is refit under its mask before the next unit.
    refit_unit=False (paper ablation "no refit", asym only): keep OBC's own OBS-updated weights around W* (bias
    included) instead of the ridge refit under the mask."""
    if not asym and tang is None:
        return B5.obc_prune(net0, None, Xv, keep_counts=keep_counts)
    net = copy.deepcopy(net0).eval()
    net0_d = copy.deepcopy(net0).cpu().double().eval()
    GB.check_units_cover(net)
    masks = {}
    for kind, name in GB.UNITS:
        W, b = GB.unit_weight(net, kind, name)
        has_bias = asym and b is not None
        if asym:
            H, G, _ = combined_grams(net, net0, net0_d, Xv, tang, kind, name, has_bias)
        else:           # symmetric OBC (target W0 on the compressed inputs) with tangent rows in the Hessian
            Hv, _, _ = GB.unit_grams(net, None, Xv, kind, name, False)
            H = Hv.detach().cpu().double()
            net_d = copy.deepcopy(net).cpu().double().eval()
            Ht, _ = unit_tangent_grams(net_d, net0_d, tang[0], tang[1], kind, name, False, TAN["eps"])
            H = H + TAN["beta"] * float(torch.diagonal(H).sum()) / max(float(torch.diagonal(Ht).sum()), 1e-30) * Ht
        params = dict(net.named_parameters())
        groups, c0 = [], 0
        for t in GB.unit_tensors(kind, name):
            w = params[t].numel() // params[t].shape[0]
            groups.append((c0, c0 + w, params[t].numel() - keep_counts[t]))
            c0 += w
        d = c0
        if asym:
            allk = torch.ones(W.shape, dtype=torch.bool)
            W0 = ridge_refit_rows(H.detach(), G.detach(), allk, has_bias, GB.DAMP).numpy()
            g_obc = groups + ([(d, d + 1, 0)] if has_bias else [])
        else:
            W0 = W.detach().cpu().double().numpy()
            g_obc = groups
        H = H.detach()
        Wn, alive = B5.obc_matrix(W0, H.numpy(), g_obc, B5.OBC_DAMP)
        keepm = torch.from_numpy(alive[:, :d].copy())
        if asym and not refit_unit:
            Wt = (torch.from_numpy(Wn[:, :d].copy()) * keepm).to(W.dtype)
            bt = torch.from_numpy(Wn[:, d].copy()).to(b.dtype).to(b.device) if has_bias else None
        elif asym:        # exact ridge refit under the mask (same objective; value rows only if mask_only)
            if mask_only and tang is not None:
                H, G, _ = combined_grams(net, net0, net0_d, Xv, None, kind, name, has_bias)
            sol = ridge_refit_rows(H.detach(), G.detach(), keepm, has_bias, GB.DAMP)
            Wt = (sol[:, :d] * keepm).to(W.dtype)
            bt = sol[:, -1].to(b.dtype).to(b.device) if has_bias else None
        else:
            Wt, bt = torch.from_numpy(Wn[:, :d]).to(W.dtype), None
        GB.set_unit_weight(net, kind, name, Wt.to(W.device), bt)
        params = dict(net.named_parameters())
        for (a0, a1, _), t in zip(groups, GB.unit_tensors(kind, name)):
            masks[t] = torch.from_numpy(alive[:, a0:a1].copy()).reshape(params[t].shape)
        net.prune_masks = dict(masks)       # unit_mask of later units / the refit read this
    net.prune_masks = masks
    return net


def build_candidate(ctx, variant: str, level: float, alloc: str, Xv: torch.Tensor, tang):
    asym, use_t = VARIANTS[variant]
    keep = B5.alloc_keep_counts(ctx.net0, level, alloc)
    if variant == "P":      # the v2 paper pipeline (plain OBC); since paper plan v3 it is run_paper's P-plainobc
        net, keep = PS.build_candidate(ctx, PS.VARIANTS["P-plainobc"], level, alloc, Xv)
        return net, keep
    t = tang if use_t else None
    TAN["beta"] = BETA.get(variant, 1.0)
    mo = variant in MASK_ONLY
    net = obc_pass(ctx.net0, keep, Xv, t, asym, mask_only=mo)
    net0_d = copy.deepcopy(ctx.net0).cpu().double().eval()
    refit_all(net, ctx.net0, net0_d, Xv, None if mo else t)
    net.prune_sparsity = level
    return net.eval(), keep


@torch.no_grad()
def tangent_fidelity(net, net0, tang, eps: float = 1e-3, n: int = 512) -> float:
    """Label-free diagnostic: relative error of the logit directional derivatives on the tangent points."""
    Z, V = tang[0][:n].float(), tang[1][:n].float()
    dev = next(net.parameters()).device
    zp, zm = (Z + eps * V).to(dev), (Z - eps * V).to(dev)
    ds = (net.eval()(zp) - net(zm)) / (2 * eps)
    dt = (net0.eval()(zp) - net0(zm)) / (2 * eps)
    return float(((ds - dt) ** 2).sum() / (dt ** 2).sum().clamp_min(1e-30))


# ------------------------------------------------------------------------------ fold loop

def run_id(variant: str, level: float, seed: int) -> str:
    return f"{variant}-{int(round(level * 100))}pct-seed{seed}"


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
                                    "machine": a.machine_name, "torch": torch.__version__, "git": R.git_info(),
                                    "explain_per_subject": C3.EXPLAIN_PER_SUBJECT, "window_hashes": ctx.hashes,
                                    "ceiling50": refs.ceiling50, "calibration": C3.CAL, "variants": VARIANTS,
                                    "tangent": TAN, "beta_per_variant": BETA, "allocs": B5.ALLOCS, "damp": GB.DAMP, "obc_damp": B5.OBC_DAMP,
                                    "tag": TAG}, indent=2, default=str), encoding="utf-8")
    base = {"fold": k, "machine_name": a.machine_name, "device": a.device, "ceiling50": refs.ceiling50}
    for seed in a.seeds:
        Xv = PS.cal_set(ctx, PS.VARIANTS["P"], seed, a.smoke)          # ~980 + one blend each (P's set)
        Xreal = C3.calibration(ctx, seed, C3.CAL["per_cell"], a.smoke)
        tang = tangent_points(ctx, Xreal, seed)
        ref_own = logp(ctx.net0, Xv, ctx.dev)
        for variant in a.variants:
            rid = run_id(variant, a.level, seed)
            if rid in done:
                continue
            ts = time.perf_counter()
            for al in ALLOCS:
                cid = f"{rid}-{al}"
                if cid in done_c:
                    continue
                tc = time.perf_counter()
                net, keep = build_candidate(ctx, variant, a.level, al, Xv, tang)
                PS.check(net, cid, keep)
                tb = time.perf_counter() - tc
                PS.save_ckpt(net, ck_dir / "cand" / f"fold{k}-{a.machine_name}-{cid}.pt", cid, k)
                C3._append(cand_csv, [{**base, "cand_id": cid, "run_id": rid, "variant": variant, "seed": seed,
                                       "level": a.level, "alloc": al, "n_cal": len(Xv),
                                       **probe(net, Xv, ref_own), "tan_err": tangent_fidelity(net, ctx.net0, tang),
                                       "build_seconds": tb}])
                print(f"fold {k} {cid} built [{tb:.0f}s]", flush=True)
            cands = pd.read_csv(cand_csv)
            cands = cands[cands.run_id == rid]
            if set(cands.alloc) != set(ALLOCS):
                raise RuntimeError(f"fold {k} {rid}: candidates missing")
            best = cands.sort_values(["own_kl", "alloc"]).iloc[0]       # P's rule: lowest own-set KL
            src = ck_dir / "cand" / f"fold{k}-{a.machine_name}-{rid}-{best.alloc}.pt"
            dst = ck_dir / f"fold{k}-{a.machine_name}-{rid}.pt"
            shutil.copyfile(src, dst)
            net = PS.load_ckpt(ctx, dst)
            o, rows = C3.score(ctx, refs, net, f"{TAG}-{rid}-{best.alloc}", True, ctx.nsamples,
                               attr_dir / f"fold{k}-{rid}.npz")
            o.update(output_kl(ctx, net))
            sz = size_record(net)
            C3._append(models_csv, [{**base, "run_id": rid, "variant": variant, "seed": seed, "level": a.level,
                                     "alloc": best.alloc, "own_kl": best.own_kl, "tan_err": best.tan_err, **o,
                                     "build_seconds": float(cands.build_seconds.sum()), "n_nonzero": sz["n_nonzero"],
                                     "seconds_total": time.perf_counter() - ts}])
            if rows:
                C3._append(subj_csv, [{**base, "run_id": rid, "variant": variant, "seed": seed, **x} for x in rows])
            print(f"fold {k} {rid} [{best.alloc}]: F1 {o['f1']:.3f} acc {o['accuracy']:.3f} "
                  f"indep {o.get('lci_indep', float('nan')):.3f} occ {o.get('occ_lci', float('nan')):.3f} "
                  f"cal_kl {o['cal_kl']:.4f} nnz {sz['n_nonzero']} [{time.perf_counter() - ts:.0f}s, "
                  f"total {time.perf_counter() - t0:.0f}s]", flush=True)
    print(f"fold {k} done in {time.perf_counter() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--variants", nargs="+", default=["P"], choices=list(VARIANTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--level", type=float, default=0.8)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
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
