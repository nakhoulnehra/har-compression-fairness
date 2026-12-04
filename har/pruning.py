"""Unstructured pruning primitives shared by the compression experiments. No gradient training anywhere.

    calibration_pick / calibration_table   the label-free calibration set: up to 10 HARTH training windows per
                                (training subject, class) cell, seed 46 (~980 windows per fold)
    uniform_keep_counts         per-tensor keep counts of uniform unstructured sparsity (as prune_by_score)
    lamp_keep_counts            LAMP layer budgets (Lee et al., ICLR 2021), through floors and water-filling
    ridge_refit_rows            row-wise ridge least squares on the kept weights (and bias) of one layer
    layerwise_reconstruct       refit every Conv / Linear module in forward order so that its output on the pruned
                                model's own inputs matches the original layer's output [OBC: Frantar, Singh &
                                Alistarh 2022, Sec. 3, Eq. 1; SparseGPT: Frantar & Alistarh 2023, Sec. 3, Eq. 2;
                                1 % dampening]
    iterative_prune_budget      K nested magnitude (or score) steps to per-tensor keep counts, with a refit after
                                every step
    park_extra_loss             Park et al. (2020)'s attribution-matching term for compression.finetune
"""

from __future__ import annotations

import copy
import math
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .compression import l1_scores, park_am_loss, prunable_tensors, size_record
from .data import Windows, require_harth, window_ids

PRUNE = {"K": 5, "damp": 0.01, "cal_per_cell": 10, "cal_seed": 46, "floor_frac": 0.02, "eps": 1e-12}
SMOKE = {"cal_per_cell": 2}


# ------------------------------------------------------------------------------ calibration set

def default_groups(subjects: Sequence, groups: Sequence | None = None) -> np.ndarray:
    """The group label of every window: `groups` if given, else the subject."""
    g = np.asarray(subjects if groups is None else groups).astype(str)
    if len(g) != len(subjects):
        raise ValueError(f"{len(g)} group labels for {len(subjects)} windows")
    return g


def calibration_pick(labels: np.ndarray, groups: np.ndarray, per_cell: int, seed: int) -> np.ndarray:
    """Up to `per_cell` windows per (group, class) cell, without replacement (one generator, cells in sorted
    order); indices returned in (group, class, pick) order."""
    rng = np.random.default_rng(seed)
    labels, groups = np.asarray(labels), np.asarray(groups).astype(str)
    out = []
    for g in sorted(set(groups.tolist())):
        for c in sorted(set(labels[groups == g].tolist())):
            cell = np.flatnonzero((groups == g) & (labels == c))
            out += rng.permutation(cell)[:per_cell].tolist()
    return np.asarray(out, dtype=np.int64)


def calibration_table(tr: Windows, smoke: bool, groups=None) -> pd.DataFrame:
    """Up to cal_per_cell training windows per (subject, class) cell, seed 46: the calibration set of every
    one-shot compression method (labels are used only for this stratified draw)."""
    require_harth(tr)
    g = default_groups(tr.subject, groups)
    per_cell = SMOKE["cal_per_cell"] if smoke else PRUNE["cal_per_cell"]
    pick = calibration_pick(tr.y, g, per_cell, PRUNE["cal_seed"])
    t = pd.DataFrame({"window_id": window_ids(tr, "harth_train")[pick], "subject": tr.subject[pick],
                      "group": g[pick], "label": tr.y[pick]})
    t["pick_order"] = t.groupby(["group", "label"]).cumcount()
    return t


# ------------------------------------------------------------------------------ scores and budgets

def masked_keep_scores(model: nn.Module, importance: dict[str, torch.Tensor] | None, beta: float,
                       eps: float = PRUNE["eps"]) -> dict[str, torch.Tensor]:
    """score = (1 - beta) |w| / mean + beta I / mean per prunable tensor, both means over the weights that
    are still unpruned (model.prune_masks, or all if none); pruned weights get -1, so with the
    lowest-score-first rule they stay pruned. importance None or beta 0 -> |w| only."""
    masks = getattr(model, "prune_masks", None) or {}
    out = {}
    for name, w in l1_scores(model).items():
        keep = masks.get(name, torch.ones_like(w, dtype=torch.bool)).to(w.device)
        mw = w[keep].mean() if keep.any() else w.new_tensor(0.0)
        sc = (1 - beta) * (w / mw if mw > eps else torch.zeros_like(w))
        if importance is not None and beta > 0:
            I = importance[name].detach().to(w.device, w.dtype)
            mi = I[keep].mean() if keep.any() else I.new_tensor(0.0)
            sc = sc + beta * (I / mi if mi > eps else torch.zeros_like(I))
        out[name] = torch.where(keep, sc, torch.full_like(sc, -1.0))
    return out


def uniform_keep_counts(model: nn.Module, sparsity: float) -> dict[str, int]:
    """Per tensor n - round(sparsity n), exactly as prune_by_score."""
    return {n: getattr(m, p).numel() - int(round(sparsity * getattr(m, p).numel())) for n, m, p in prunable_tensors(model)}


def unreconstructed_tensors(model: nn.Module, X_probe: torch.Tensor) -> list[str]:
    """Prunable tensors whose module layerwise_reconstruct does not refit (LSTM, attention in/out proj)."""
    refit = set(refit_modules(model, X_probe))
    return [n for n, _, _ in prunable_tensors(model) if n.rsplit(".", 1)[0] not in refit]


def budget_bounds(model: nn.Module, sparsity: float, protect: Sequence[str],
                  floor_frac: float = PRUNE["floor_frac"]) -> tuple[dict[str, int], dict[str, int], int]:
    """(lo, hi, total): lo = max(ceil(floor_frac n), rows), raised to the uniform count for `protect`;
    hi = n; total = the uniform total of kept weights."""
    uni = uniform_keep_counts(model, sparsity)
    lo, hi = {}, {}
    for n, m, p in prunable_tensors(model):
        w = getattr(m, p)
        lo[n] = max(int(math.ceil(floor_frac * w.numel() - 1e-9)), int(w.shape[0]))
        if n in protect:
            lo[n] = max(lo[n], uni[n])
        hi[n] = w.numel()
        lo[n] = min(lo[n], hi[n])
    return lo, hi, int(sum(uni.values()))


def water_fill(shares: dict[str, float], total: int, lo: dict[str, int], hi: dict[str, int]) -> dict[str, int]:
    """Integer keep counts with lo <= keep <= hi, sum = total, keep = clip(lambda share, lo, hi) (lambda by
    bisection), rounded by largest remainder. Raises if infeasible."""
    names = list(lo)
    if sum(lo.values()) > total or sum(hi.values()) < total:
        raise ValueError(f"infeasible budget: sum lo {sum(lo.values())}, sum hi {sum(hi.values())}, total {total}")
    s = {n: max(float(shares.get(n, 0.0)), 0.0) for n in names}

    def f(lam):
        return {n: min(hi[n], max(lo[n], lam * s[n])) for n in names}
    a, b = 0.0, 1.0
    while sum(f(b).values()) < total and b < 1e30:
        b *= 2
    for _ in range(200):
        mid = (a + b) / 2
        if sum(f(mid).values()) < total:
            a = mid
        else:
            b = mid
    x = f(b)
    keep = {n: int(min(hi[n], max(lo[n], math.floor(x[n] + 1e-9)))) for n in names}
    rem = total - sum(keep.values())
    order = sorted(names, key=lambda n: (-(x[n] - math.floor(x[n] + 1e-9)), names.index(n)))
    while rem != 0:
        moved = False
        for n in (order if rem > 0 else order[::-1]):
            if rem > 0 and keep[n] < hi[n]:
                keep[n] += 1
                rem -= 1
                moved = True
            elif rem < 0 and keep[n] > lo[n]:
                keep[n] -= 1
                rem += 1
                moved = True
            if rem == 0:
                break
        if not moved:
            raise RuntimeError("water_fill could not distribute the remainder")
    assert sum(keep.values()) == total
    return keep


def lamp_keep_counts(model: nn.Module, total: int) -> dict[str, int]:
    """LAMP (Lee et al. 2021): per tensor, weights sorted by w^2 ascending, score_u = w_u^2 / sum_{v >= u} w_v^2;
    the `total` highest scores over all prunable tensors are kept (ties -> stable order). Returns counts."""
    names, scores = [], []
    for n, m, p in prunable_tensors(model):
        w2 = getattr(m, p).detach().double().flatten().cpu() ** 2
        srt, _ = torch.sort(w2, stable=True)
        tail = torch.flip(torch.cumsum(torch.flip(srt, [0]), 0), [0])
        scores.append(srt / tail.clamp_min(1e-300))
        names.append(n)
    allsc = torch.cat(scores)
    owner = torch.cat([torch.full((len(s),), i) for i, s in enumerate(scores)])
    order = torch.argsort(-allsc, stable=True)[:total]
    cnt = torch.bincount(owner[order], minlength=len(names))
    return {n: int(c) for n, c in zip(names, cnt)}


def bounded_budget(model: nn.Module, sparsity: float, protect: Sequence[str], kind: str = "lamp") -> dict[str, int]:
    """LAMP keep counts (as shares) through the floors / protection bounds and water-filling; total = the
    uniform total. Tensors in `protect` (those the layer-wise refit cannot reach) keep at least their uniform
    count."""
    if kind != "lamp":
        raise ValueError(kind)
    lo, hi, total = budget_bounds(model, sparsity, protect)
    cnt = lamp_keep_counts(model, total)
    shares = {n: c / total for n, c in cnt.items()}
    return water_fill(shares, total, lo, hi)


# ------------------------------------------------------------------------------ layer-wise reconstruction

def refit_modules(model: nn.Module, X_probe: torch.Tensor) -> list[str]:
    """Names of the prunable Conv1d / Conv2d / Linear modules (head excluded) whose forward is actually
    called, in call order (one forward of X_probe with grad enabled, so nn.TransformerEncoderLayer takes
    its slow path and calls linear1 / linear2; MultiheadAttention's out_proj is applied without its
    forward and is therefore not listed)."""
    head = getattr(model, "head", None)
    cand = {n: mod for n, mod in model.named_modules()
            if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear)) and mod is not head}
    order, hooks = [], []
    for n, mod in cand.items():
        hooks.append(mod.register_forward_hook(lambda _m, _i, _o, n=n: order.append(n) if n not in order else None))
    was = model.training
    model.eval()
    try:
        with torch.enable_grad():
            model(X_probe)
    finally:
        for h in hooks:
            h.remove()
        model.train(was)
    return order


def _as_rows(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The layer's input as (samples, features) in the weight's flattened column order."""
    if isinstance(mod, nn.Linear):
        return x.reshape(-1, x.shape[-1])
    if isinstance(mod, nn.Conv1d):
        x = x.unsqueeze(-1)
        k, st, pd, dl = (mod.kernel_size[0], 1), (mod.stride[0], 1), (mod.padding[0], 0), (mod.dilation[0], 1)
    else:
        k, st, pd, dl = mod.kernel_size, mod.stride, mod.padding, mod.dilation
    if mod.groups != 1 or isinstance(pd, str):
        raise NotImplementedError(f"reconstruction supports groups=1 and numeric padding only ({mod})")
    cols = F.unfold(x, k, dilation=dl, padding=pd, stride=st)          # (B, C_in * prod(k), L)
    return cols.transpose(1, 2).reshape(-1, cols.shape[1])


def _out_rows(mod: nn.Module, y: torch.Tensor) -> torch.Tensor:
    if isinstance(mod, nn.Linear):
        return y.reshape(-1, y.shape[-1])
    return y.reshape(y.shape[0], y.shape[1], -1).transpose(1, 2).reshape(-1, y.shape[1])


def ridge_refit_rows(H: torch.Tensor, G: torch.Tensor, keep: torch.Tensor, has_bias: bool, damp: float,
                     old: torch.Tensor | None = None) -> torch.Tensor:
    """Solve, per output row i, min ||w_i^T x + b_i - y_i||^2 + lam ||w_i||^2 over the kept columns of row i.
    H = [X 1]^T [X 1] ((d+1) x (d+1) with bias, else d x d), G = [X 1]^T Y ((d(+1)) x C_out), keep (C_out, d)
    bool. lam = damp * mean diag(X^T X) (bias not damped). Returns (C_out, d(+1)) float64, zeros off-support.
    A kept column whose input is identically zero on the calibration set (diag(H) = 0, e.g. a dead unit
    upstream; relative energy < 1e-12) has no effect on the fit; it is left out of the solve and keeps its value from `old`
    ((C_out, d(+1)); 0 if old is None), so the mask and n_nonzero do not change."""
    d = keep.shape[1]
    lam = damp * float(torch.diagonal(H)[:d].mean())
    lam = max(lam, 1e-10)
    diag = torch.diagonal(H)[:d]
    live = diag > 1e-12 * float(diag.max()) if d and float(diag.max()) > 0 else torch.zeros(d, dtype=torch.bool,
                                                                                            device=H.device)
    out = torch.zeros(keep.shape[0], H.shape[0], dtype=torch.float64, device=H.device)
    if old is not None:
        out[:, :d] = old[:, :d].to(out) * (keep & ~live[None, :])
    for i in range(keep.shape[0]):
        S = torch.nonzero(keep[i] & live).flatten()
        if has_bias:
            S = torch.cat([S, torch.tensor([d], device=S.device)])
        if len(S) == 0:
            continue
        Hs = H[S][:, S].clone()
        idx = torch.arange(len(S) - (1 if has_bias else 0), device=H.device)
        Hs[idx, idx] += lam
        out[i, S] = torch.linalg.solve(Hs, G[S, i])
    return out


@torch.no_grad()
def _stats(pruned, original, name, X_cal, batch_size):
    mp, mo = dict(pruned.named_modules())[name], dict(original.named_modules())[name]
    cap = {}
    h1 = mp.register_forward_pre_hook(lambda _m, inp: cap.__setitem__("x", inp[0].detach()))
    h2 = mo.register_forward_hook(lambda _m, _i, out: cap.__setitem__("y", out.detach()))
    H = G = None
    YY = 0.0
    try:
        for i in range(0, len(X_cal), batch_size):
            xb = X_cal[i:i + batch_size]
            with torch.enable_grad():          # slow path of TransformerEncoderLayer (see refit_modules)
                pruned(xb)
                original(xb)
            Xr = _as_rows(mp, cap["x"]).double()
            if mp.bias is not None:
                Xr = torch.cat([Xr, torch.ones(len(Xr), 1, dtype=Xr.dtype, device=Xr.device)], 1)
            Yr = _out_rows(mo, cap["y"]).double()
            H = Xr.T @ Xr if H is None else H + Xr.T @ Xr
            G = Xr.T @ Yr if G is None else G + Xr.T @ Yr
            YY += float((Yr * Yr).sum())
    finally:
        h1.remove()
        h2.remove()
    return mp, H, G, YY


def layerwise_reconstruct(pruned: nn.Module, original: nn.Module, X_cal: torch.Tensor,
                          damp: float = PRUNE["damp"], batch_size: int = 256) -> dict:
    """In place on `pruned` (eval mode): for every refit module in forward order, refit its kept weights
    and bias by ridge least squares so that its output on the pruned model's own inputs matches the
    original model's layer output on the original inputs (calibration windows X_cal). Masks are fixed:
    pruned weights stay exactly 0 and n_nonzero is unchanged (asserted). Returns a log with the relative
    output error of each layer before and after the refit."""
    masks = pruned.prune_masks
    pruned.eval()
    original.eval()
    names = refit_modules(pruned, X_cal[:min(4, len(X_cal))])
    nnz0 = size_record(pruned)["n_nonzero"]
    log = {"refit": [], "not_refit": [n for n, _, _ in prunable_tensors(pruned)
                                     if n.rsplit(".", 1)[0] not in names]}
    for name in names:
        mp, H, G, YY = _stats(pruned, original, name, X_cal, batch_size)
        wname = f"{name}.weight"
        W = mp.weight
        keep = masks.get(wname, torch.ones_like(W, dtype=torch.bool)).to(W.device).reshape(W.shape[0], -1)
        has_bias = mp.bias is not None
        theta = torch.cat([W.detach().reshape(W.shape[0], -1),
                           mp.bias.detach()[:, None]], 1).double() if has_bias else W.detach().reshape(W.shape[0], -1).double()

        def err(th):     # relative output error ||[X 1] th^T - Y||^2 / ||Y||^2 from the Gram matrices
            return float(((th @ H @ th.T).trace() - 2 * (th * G.T).sum() + YY) / max(YY, 1e-30))
        sol = ridge_refit_rows(H, G, keep, has_bias, damp, old=theta)
        e_before, e_after = err(theta), err(sol)
        with torch.no_grad():
            new = sol[:, :keep.shape[1]].reshape(W.shape).to(W.dtype)
            # a kept weight whose refit value is exactly 0 in float32 (underflow) keeps its old value, so the
            # mask and n_nonzero stay fixed
            km = keep.reshape(W.shape)
            zero_kept = km & (new == 0)
            new = torch.where(zero_kept, W.detach(), new) * km.to(W.dtype)
            W.copy_(new)
            if has_bias:
                b_new = sol[:, -1].to(mp.bias.dtype)
                mp.bias.copy_(torch.where(b_new == 0, mp.bias.detach(), b_new))
        log["refit"].append({"module": name, "rel_error_before": e_before, "rel_error_after": e_after,
                             "kept_weights_left_unchanged_zero_refit": int(zero_kept.sum())})
    nnz1 = size_record(pruned)["n_nonzero"]
    if nnz1 != nnz0:
        raise RuntimeError(f"reconstruction changed n_nonzero ({nnz0} -> {nnz1})")
    for n, mk in masks.items():
        p = dict(pruned.named_parameters())[n]
        if torch.any(p[~mk.to(p.device)] != 0):
            raise RuntimeError(f"reconstruction wrote a pruned weight in {n}")
    return log


# ------------------------------------------------------------------------------ budgeted iterative pruning

def prune_by_counts(model: nn.Module, scores: dict[str, torch.Tensor], prune_counts: dict[str, int]) -> nn.Module:
    """prune_by_score with a per-tensor number of pruned weights (lowest score first, ties -> lowest index)."""
    pruned = copy.deepcopy(model)
    masks = {}
    with torch.no_grad():
        for name, mod, p in prunable_tensors(pruned):
            w = getattr(mod, p)
            sc = scores[name].detach().to("cpu", torch.float64).flatten()
            k = int(prune_counts[name])
            if not 0 <= k < w.numel():
                raise ValueError(f"{name}: cannot prune {k} of {w.numel()}")
            keep = torch.ones(w.numel(), dtype=torch.bool)
            keep[torch.argsort(sc, stable=True)[:k]] = False
            masks[name] = keep.reshape(w.shape)
            w.mul_(masks[name].to(w.device, w.dtype))
    pruned.prune_masks = masks
    return pruned


def protect_row_max(scores: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Give the highest-scoring surviving weight of every output row a score above everything, so each row
    keeps >= 1 weight (pruned weights score -1 and are never chosen while a survivor exists)."""
    out = {}
    for n, s in scores.items():
        r = s.detach().clone().reshape(s.shape[0], -1)
        rows = torch.arange(r.shape[0], device=r.device)
        top = r.argmax(1)
        v = r[rows, top]
        r[rows, top] = torch.where(v >= 0, torch.full_like(v, 1e30), v)
        out[n] = r.reshape(s.shape)
    return out


def iterative_prune_budget(original: nn.Module, keep: dict[str, int], *, K: int, beta: float,
                           importance_fn: Callable | None, recon_fn: Callable | None,
                           log: Callable[[str], None] = print) -> tuple[nn.Module, list[dict]]:
    """K nested steps to the per-tensor keep counts (step k prunes round((n - keep) k / K)), scores =
    masked_keep_scores (beta, I recomputed on the current model) with the row floor, reconstruction after
    every step. No gradient training."""
    sizes = {n: getattr(m, p).numel() for n, m, p in prunable_tensors(original)}
    net, rows = original, []
    for k in range(1, K + 1):
        I = importance_fn(net) if (importance_fn is not None and beta > 0) else None
        sc = protect_row_max(masked_keep_scores(net, I, beta))
        pc = {n: int(round((sizes[n] - keep[n]) * k / K)) for n in sizes}
        prev = getattr(net, "prune_masks", None)
        net = prune_by_counts(net, sc, pc)
        if prev:
            for n, mk in prev.items():
                if torch.any(net.prune_masks[n] & ~mk):
                    raise RuntimeError(f"step {k}: a pruned weight of {n} was revived")
        rec = recon_fn(net) if recon_fn is not None else None
        rows.append({"step": k, "n_nonzero": size_record(net)["n_nonzero"], "recon": rec["refit"] if rec else None})
        log(f"      budgeted prune step {k}/{K}: n_nonzero {rows[-1]['n_nonzero']}" + (", reconstructed" if rec else ""))
    for n, mk in net.prune_masks.items():
        if int(mk.sum()) != keep[n]:
            raise RuntimeError(f"{n}: kept {int(mk.sum())}, budget {keep[n]}")
    return net, rows


# ------------------------------------------------------------------------------ Park et al. (2020) fine-tuning term

def park_extra_loss(*, X: torch.Tensor, target: torch.Tensor, reference: torch.Tensor, baselines: torch.Tensor,
                    gamma: float, m: int, seed: int = 1) -> Callable[[nn.Module, torch.Tensor], torch.Tensor]:
    """gamma_P * L_AM for compression.finetune(extra_loss=...): `reference` = the original model's unit-norm
    48-segment targets. One EG generator seeded with `seed`, drawn batch after batch. X, target, reference on
    the training device."""
    g = torch.Generator().manual_seed(seed)
    return lambda net, idx: gamma * park_am_loss(net, X[idx], target[idx], reference[idx], baselines, m=m, generator=g)
