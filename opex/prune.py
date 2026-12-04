"""One-shot unstructured pruning of the frozen TinyHAR: OPEX's building blocks and the Setting A baselines.
No gradient training anywhere.

Units: every linear map of TinyHAR in forward order (the head is never pruned). Conv / Linear layers, the attention
in_proj (tokens -> q, k, v) and out_proj, and the LSTM gates ([x_t, h_{t-1}, 1] -> W_ih x_t + W_hh h_{t-1} + b,
W_ih and W_hh as one matrix).

    full_reconstruct     row-wise ridge refit of every unit, in forward order, on the pruned model's own inputs
                         against the original unit's outputs (masks fixed; ridge 0.01)
    wanda_scores         Wanda (Sun et al., ICLR 2024): |W_ij| * ||X_j||_2, ranked within each tensor
    sparsegpt_prune      SparseGPT (Frantar & Alistarh, ICML 2023, Alg. 1): one block of all columns, OBS
                         saliency w^2 / [chol(H^-1)]_jj^2, OBS weight updates, 1 % dampening
    obc_prune            OBC (Frantar, Singh & Alistarh, NeurIPS 2022, Sec. 3-4): exact greedy OBS per row with the
                         global selection across rows of a layer, exact per-tensor counts, 1 % dampening
    alloc_keep_counts    the 7 layer-group budgets a0-a6 (a0 = uniform) over attention, conv, fusion and LSTM
    obc_pass             OPEX step 2-3: asymmetric, interleaved OBC. Per unit in forward order: W* = the dense ridge
                         solution of min ||W X_S - W0 X_T|| on the pruned model's current inputs X_S (asymmetric
                         target as in GPTAQ, Li et al. ICML 2025), OBC on W* with the same Hessian (bias kept,
                         never pruned), then the ridge refit under the mask before the next unit is pruned
    blend                the calibration blends lam x_i + (1 - lam) x_j, lam ~ U(0, 1) (mixup, Zhang et al. 2018)
    build_baseline       l1_fullrecon (magnitude), wanda_fullrecon, obc_fullrecon, sparsegpt_fullrecon (each with
                         the full refit), lamp_recon (LAMP budgets + Conv / Linear refit, for LAMP + KD)
"""

from __future__ import annotations

import copy
import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from har.compression import head_unpruned, prunable_tensors, size_record
from har.pruning import (PRUNE, _as_rows, _out_rows, bounded_budget, iterative_prune_budget, layerwise_reconstruct,
                         ridge_refit_rows, uniform_keep_counts, unreconstructed_tensors)

P = "backbone."
MHA = P + "channel_attn.self_attn"
LSTM = P + "lstm"
# forward order of every linear map of TinyHAR (the head is never pruned)
UNITS = (
    ("lin", P + "convs.0"), ("lin", P + "convs.3"), ("lin", P + "convs.6"), ("lin", P + "convs.9"),
    ("mha_in", MHA), ("mha_out", MHA), ("lin", P + "channel_attn.linear1"), ("lin", P + "channel_attn.linear2"),
    ("lin", P + "fusion.0"), ("lstm", LSTM), ("lin", P + "attn_score"),
)
DAMP = PRUNE["damp"]           # 0.01, ridge dampening of every refit
K_STEPS = PRUNE["K"]           # 5 nested steps for the magnitude / Wanda / LAMP schedules
SPARSEGPT_DAMP = 0.01          # SparseGPT's default percdamp
OBC_DAMP = 0.01


def unit_tensors(kind: str, mod_name: str) -> list[str]:
    if kind == "lin":
        return [f"{mod_name}.weight"]
    if kind == "mha_in":
        return [f"{mod_name}.in_proj_weight"]
    if kind == "mha_out":
        return [f"{mod_name}.out_proj.weight"]
    if kind == "lstm":
        return [f"{mod_name}.weight_ih_l0", f"{mod_name}.weight_hh_l0"]
    raise ValueError(kind)


def check_units_cover(model: nn.Module) -> None:
    names = {n for n, _, _ in prunable_tensors(model)}
    covered = [t for k, m in UNITS for t in unit_tensors(k, m)]
    if set(covered) != names or len(covered) != len(names):
        raise RuntimeError(f"UNITS do not cover the prunable tensors: {sorted(names ^ set(covered))}")


def attention_output(mha: nn.MultiheadAttention, x: torch.Tensor) -> torch.Tensor:
    """The input of out_proj for self-attention on x (N, L, E), batch_first, 1 head or more, no masks."""
    E, h = mha.embed_dim, mha.num_heads
    qkv = F.linear(x, mha.in_proj_weight, mha.in_proj_bias)
    q, k, v = qkv.split(E, dim=-1)
    N, L, _ = x.shape
    q, k, v = (t.reshape(N, L, h, E // h).transpose(1, 2) for t in (q, k, v))
    a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(E // h), dim=-1)
    return (a @ v).transpose(1, 2).reshape(N, L, E)


def _forward_capture(net: nn.Module, xb: torch.Tensor, kind: str, mod_name: str) -> dict:
    """Run net on xb (eval, grad enabled so TransformerEncoderLayer takes its slow path) and capture what the unit
    needs: module input (and LSTM output)."""
    mod = dict(net.named_modules())[mod_name]
    cap = {}
    hs = [mod.register_forward_pre_hook(lambda _m, a: cap.__setitem__("x", a[0].detach()))]
    if kind in ("lin", "lstm"):
        hs.append(mod.register_forward_hook(lambda _m, _i, o: cap.__setitem__(
            "y", (o[0] if isinstance(o, tuple) else o).detach())))
    try:
        with torch.enable_grad():
            net(xb)
    finally:
        for h in hs:
            h.remove()
    cap["mod"] = mod
    return cap


def unit_rows(net: nn.Module, xb: torch.Tensor, kind: str, mod_name: str):
    """(X rows in the unit's column order, Y rows = the unit's output computed from those inputs by `net`)."""
    c = _forward_capture(net, xb, kind, mod_name)
    mod, x = c["mod"], c["x"]
    if kind == "lin":
        return _as_rows(mod, x), _out_rows(mod, c["y"])
    if kind == "mha_in":
        Xr = x.reshape(-1, x.shape[-1])
        return Xr, F.linear(Xr, mod.in_proj_weight, mod.in_proj_bias)
    if kind == "mha_out":
        o = attention_output(mod, x).reshape(-1, x.shape[-1])
        return o, F.linear(o, mod.out_proj.weight, mod.out_proj.bias)
    if kind == "lstm":
        h = c["y"]
        hprev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
        Xr = torch.cat([x, hprev], -1).reshape(-1, x.shape[-1] + h.shape[-1])
        W = torch.cat([mod.weight_ih_l0, mod.weight_hh_l0], 1)
        return Xr, F.linear(Xr, W, mod.bias_ih_l0 + mod.bias_hh_l0)
    raise ValueError(kind)


def unit_weight(net: nn.Module, kind: str, mod_name: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(W as (out, in) matrix in the unit's column order, combined bias or None)."""
    mod = dict(net.named_modules())[mod_name]
    if kind == "lin":
        return mod.weight.detach().reshape(mod.weight.shape[0], -1), (None if mod.bias is None else mod.bias.detach())
    if kind == "mha_in":
        return mod.in_proj_weight.detach(), mod.in_proj_bias.detach()
    if kind == "mha_out":
        return mod.out_proj.weight.detach(), mod.out_proj.bias.detach()
    if kind == "lstm":
        return (torch.cat([mod.weight_ih_l0, mod.weight_hh_l0], 1).detach(),
                (mod.bias_ih_l0 + mod.bias_hh_l0).detach())
    raise ValueError(kind)


@torch.no_grad()
def set_unit_weight(net: nn.Module, kind: str, mod_name: str, W: torch.Tensor, b: torch.Tensor | None) -> None:
    mod = dict(net.named_modules())[mod_name]
    if kind == "lin":
        mod.weight.copy_(W.reshape(mod.weight.shape).to(mod.weight.dtype))
        if b is not None:
            mod.bias.copy_(b.to(mod.bias.dtype))
    elif kind == "mha_in":
        mod.in_proj_weight.copy_(W.to(mod.in_proj_weight.dtype))
        if b is not None:
            mod.in_proj_bias.copy_(b.to(mod.in_proj_bias.dtype))
    elif kind == "mha_out":
        mod.out_proj.weight.copy_(W.to(mod.out_proj.weight.dtype))
        if b is not None:
            mod.out_proj.bias.copy_(b.to(mod.out_proj.bias.dtype))
    elif kind == "lstm":
        I = mod.weight_ih_l0.shape[1]
        mod.weight_ih_l0.copy_(W[:, :I].to(mod.weight_ih_l0.dtype))
        mod.weight_hh_l0.copy_(W[:, I:].to(mod.weight_hh_l0.dtype))
        if b is not None:   # keep b_hh, put the change into b_ih (n_nonzero of the biases unchanged)
            mod.bias_ih_l0.copy_((b - mod.bias_hh_l0.detach()).to(mod.bias_ih_l0.dtype))
    if hasattr(mod, "flatten_parameters") and kind == "lstm":
        mod.flatten_parameters()


def unit_mask(net: nn.Module, kind: str, mod_name: str) -> torch.Tensor:
    masks = getattr(net, "prune_masks", None) or {}
    W, _ = unit_weight(net, kind, mod_name)
    parts = []
    for t in unit_tensors(kind, mod_name):
        p = dict(net.named_parameters())[t]
        m = masks.get(t, torch.ones_like(p, dtype=torch.bool)).to(p.device)
        parts.append(m.reshape(p.shape[0], -1))
    return torch.cat(parts, 1)


def unit_grams(pruned: nn.Module, original: nn.Module | None, X_cal: torch.Tensor, kind: str, mod_name: str,
               with_bias: bool, batch_size: int = 256):
    """H = [X 1]^T [X 1] of the pruned model's unit inputs; G = [X 1]^T Y_orig and YY = ||Y_orig||^2 with the
    original's unit output on the original's inputs (None if original is None)."""
    H = G = None
    YY = 0.0
    for i in range(0, len(X_cal), batch_size):
        xb = X_cal[i:i + batch_size]
        Xr, _ = unit_rows(pruned, xb, kind, mod_name)
        Xr = Xr.double()
        if with_bias:
            Xr = torch.cat([Xr, torch.ones(len(Xr), 1, dtype=Xr.dtype, device=Xr.device)], 1)
        H = Xr.T @ Xr if H is None else H + Xr.T @ Xr
        if original is not None:
            _, Yo = unit_rows(original, xb, kind, mod_name)
            Yo = Yo.double()
            G = Xr.T @ Yo if G is None else G + Xr.T @ Yo
            YY += float((Yo * Yo).sum())
    return H, G, YY


# ------------------------------------------------------------------------------ full reconstruction

def full_reconstruct(pruned: nn.Module, original: nn.Module, X_cal: torch.Tensor, damp: float = DAMP,
                     batch_size: int = 256) -> dict:
    """In place on `pruned`: every unit of UNITS in forward order is refit by row-wise ridge (masks fixed) so its
    output on the pruned model's own inputs matches the original unit's output on the original's inputs."""
    pruned.eval()
    original.eval()
    nnz0 = prunable_nonzero(pruned)
    log = {"refit": []}
    for kind, name in UNITS:
        W, b = unit_weight(pruned, kind, name)
        has_bias = b is not None
        H, G, YY = unit_grams(pruned, original, X_cal, kind, name, has_bias, batch_size)
        keep = unit_mask(pruned, kind, name)
        theta = (torch.cat([W, b[:, None]], 1) if has_bias else W).double()
        err = lambda th: float(((th @ H @ th.T).trace() - 2 * (th * G.T).sum() + YY) / max(YY, 1e-30))
        sol = ridge_refit_rows(H, G, keep, has_bias, damp, old=theta)
        d = keep.shape[1]
        Wn = sol[:, :d].to(W.dtype)
        Wn = torch.where(keep & (Wn == 0), W, Wn) * keep.to(W.dtype)
        bn = None
        if has_bias:
            bn = sol[:, -1].to(b.dtype)
            bn = torch.where(bn == 0, b, bn)
        e0, e1 = err(theta), err(sol)
        set_unit_weight(pruned, kind, name, Wn, bn)
        log["refit"].append({"unit": f"{kind}:{name}", "rel_error_before": e0, "rel_error_after": e1})
    _check_masks_fixed(pruned, nnz0)
    return log


def prunable_nonzero(net: nn.Module) -> int:
    """Non-zero count over the prunable weight tensors (biases are outside the pruning budget)."""
    return int(sum(int((getattr(m, p).detach() != 0).sum()) for _, m, p in prunable_tensors(net)))


def _check_masks_fixed(net: nn.Module, nnz0: int) -> None:
    nnz1 = prunable_nonzero(net)
    if nnz1 != nnz0:
        raise RuntimeError(f"reconstruction changed the prunable non-zero count ({nnz0} -> {nnz1})")
    params = dict(net.named_parameters())
    for n, mk in (getattr(net, "prune_masks", None) or {}).items():
        if torch.any(params[n].detach()[~mk.to(params[n].device)] != 0):
            raise RuntimeError(f"reconstruction wrote a pruned weight in {n}")


# ------------------------------------------------------------------------------ Wanda scores

def wanda_scores(net: nn.Module, X_cal: torch.Tensor, batch_size: int = 256) -> dict[str, torch.Tensor]:
    """|W_ij| * ||X_j||_2 per prunable tensor, X = the current model's unit inputs on the calibration windows."""
    out = {}
    for kind, name in UNITS:
        H, _, _ = unit_grams(net, None, X_cal, kind, name, False, batch_size)
        norm = torch.sqrt(torch.diagonal(H).clamp_min(0)).float()
        W, _ = unit_weight(net, kind, name)
        S = W.abs().float() * norm[None, :].to(W.device)
        c0 = 0
        for t in unit_tensors(kind, name):
            p = dict(net.named_parameters())[t]
            w = p.numel() // p.shape[0]
            out[t] = S[:, c0:c0 + w].reshape(p.shape).clone()
            c0 += w
    return out


# ------------------------------------------------------------------------------ SparseGPT

@torch.no_grad()
def sparsegpt_matrix(W: torch.Tensor, H: torch.Tensor, prune_counts: list[tuple[int, int, int]],
                     percdamp: float = SPARSEGPT_DAMP) -> tuple[torch.Tensor, torch.Tensor]:
    """SparseGPT (Frantar & Alistarh 2023, Alg. 1) on W (rows, cols) with Hessian H = X^T X (cols, cols), one block
    of all columns. prune_counts = [(col_start, col_end, k)]: exactly k weights are pruned inside each column group
    (one group per original tensor). Returns (new W, keep mask)."""
    W = W.clone().double()
    H = H.clone().double()
    cols = W.shape[1]
    dead = torch.diagonal(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += percdamp * torch.mean(torch.diagonal(H)) * torch.eye(cols, dtype=H.dtype, device=H.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    sal = W ** 2 / torch.diagonal(Hinv)[None, :] ** 2
    keep = torch.ones_like(W, dtype=torch.bool)
    for a, b, k in prune_counts:
        s = sal[:, a:b].flatten().cpu()
        idx = torch.argsort(s, stable=True)[:k]
        km = torch.ones(s.numel(), dtype=torch.bool)
        km[idx] = False
        keep[:, a:b] = km.reshape(W.shape[0], b - a).to(W.device)
    for i in range(cols):
        w = W[:, i]
        d = Hinv[i, i]
        q = torch.where(keep[:, i], w, torch.zeros_like(w))
        err = (w - q) / d
        W[:, i:] -= err[:, None] @ Hinv[i, i:][None, :]
        W[:, i] = q
    W = W * keep
    return W, keep


def sparsegpt_prune(original: nn.Module, sparsity: float, X_cal: torch.Tensor, batch_size: int = 256,
                    log: Callable[[str], None] = print) -> nn.Module:
    net = copy.deepcopy(original).eval()
    check_units_cover(net)
    uni = uniform_keep_counts(net, sparsity)
    masks = {}
    for kind, name in UNITS:
        W, b = unit_weight(net, kind, name)
        H, _, _ = unit_grams(net, None, X_cal, kind, name, False, batch_size)
        groups, c0 = [], 0
        for t in unit_tensors(kind, name):
            p = dict(net.named_parameters())[t]
            w = p.numel() // p.shape[0]
            groups.append((c0, c0 + w, p.numel() - uni[t]))
            c0 += w
        Wn, keep = sparsegpt_matrix(W, H, groups)
        set_unit_weight(net, kind, name, Wn.to(W.dtype), None)
        for (a, bb, _), t in zip(groups, unit_tensors(kind, name)):
            p = dict(net.named_parameters())[t]
            masks[t] = keep[:, a:bb].reshape(p.shape).cpu()
    net.prune_masks = masks
    net.prune_sparsity = sparsity
    for t, m in masks.items():
        if int(m.sum()) != uni[t]:
            raise RuntimeError(f"sparsegpt {t}: kept {int(m.sum())}, uniform {uni[t]}")
    log(f"      sparsegpt one shot: n_nonzero {size_record(net)['n_nonzero']}")
    return net


# ------------------------------------------------------------------------------ OBC

def obc_matrix(W: np.ndarray, H: np.ndarray, groups: list[tuple[int, int, int]], damp: float = OBC_DAMP):
    """Exact OBS with global greedy selection over the rows of W (rows, cols). groups = [(c0, c1, k_remove)]: exactly
    k_remove weights are removed inside columns c0:c1 (summed over rows). Returns (new W, keep mask)."""
    W = W.astype(np.float64).copy()
    H = H.astype(np.float64).copy()
    r, d = W.shape
    dead = np.diag(H) == 0
    H[dead, dead] = 1.0
    H += damp * np.mean(np.diag(H)) * np.eye(d)
    Hinv0 = np.linalg.inv(H)
    Hinv = np.repeat(Hinv0[None], r, axis=0)                     # one inverse per row
    alive = np.ones((r, d), dtype=bool)
    col_group = np.zeros(d, dtype=int)
    quota = []
    for gi, (a, b, k) in enumerate(groups):
        col_group[a:b] = gi
        quota.append(int(k))
    quota = np.array(quota)
    eligible_col = quota[col_group] > 0

    def row_loss(i):
        L = W[i] ** 2 / np.maximum(np.diagonal(Hinv[i]), 1e-300)
        L[~alive[i] | ~eligible_col] = np.inf
        return L

    loss = np.stack([row_loss(i) for i in range(r)])
    best_c = loss.argmin(1)
    best_v = loss[np.arange(r), best_c]
    for _ in range(int(quota.sum())):
        i = int(best_v.argmin())
        q = int(best_c[i])
        if not np.isfinite(best_v[i]):
            raise RuntimeError("OBC ran out of eligible weights")
        Hi = Hinv[i]
        hqq = Hi[q, q]
        W[i] -= (W[i, q] / hqq) * Hi[:, q]
        W[i, q] = 0.0
        Hinv[i] = Hi - np.outer(Hi[:, q], Hi[q, :]) / hqq
        alive[i, q] = False
        g = col_group[q]
        quota[g] -= 1
        if quota[g] == 0:                                        # this tensor is done: recompute every row
            eligible_col = quota[col_group] > 0
            loss = np.stack([row_loss(j) for j in range(r)])
            best_c = loss.argmin(1)
            best_v = loss[np.arange(r), best_c]
        else:
            L = row_loss(i)
            best_c[i] = L.argmin()
            best_v[i] = L[best_c[i]]
    W[~alive] = 0.0
    return W, alive


def obc_prune(original: nn.Module, sparsity: float | None, X_cal: torch.Tensor, damp: float = OBC_DAMP,
              keep_counts: dict | None = None) -> nn.Module:
    """Plain OBC, layers in forward order on the partly pruned model's inputs (symmetric target W0).
    keep_counts: per-tensor keep counts (default uniform at `sparsity`)."""
    net = copy.deepcopy(original).eval()
    check_units_cover(net)
    uni = keep_counts if keep_counts is not None else uniform_keep_counts(net, sparsity)
    masks = {}
    for kind, name in UNITS:
        W, _ = unit_weight(net, kind, name)
        H, _, _ = unit_grams(net, None, X_cal, kind, name, False)
        groups, c0 = [], 0
        params = dict(net.named_parameters())
        for t in unit_tensors(kind, name):
            w = params[t].numel() // params[t].shape[0]
            groups.append((c0, c0 + w, params[t].numel() - uni[t]))
            c0 += w
        Wn, keep = obc_matrix(W.detach().cpu().numpy(), H.detach().cpu().numpy(), groups, damp)
        set_unit_weight(net, kind, name, torch.from_numpy(Wn).to(W.device, W.dtype), None)
        params = dict(net.named_parameters())
        for (a, b, _), t in zip(groups, unit_tensors(kind, name)):
            masks[t] = torch.from_numpy(keep[:, a:b].copy()).reshape(params[t].shape)
    net.prune_masks = masks
    net.prune_sparsity = sparsity
    for t, m in masks.items():
        if int(m.sum()) != uni[t]:
            raise RuntimeError(f"obc {t}: kept {int(m.sum())}, uniform {uni[t]}")
    return net


def obc_pass(net0: nn.Module, keep_counts: dict, Xv: torch.Tensor, refit_unit: bool = True) -> nn.Module:
    """Asymmetric, interleaved OBC (OPEX steps 2-3, before the final refit). Per unit in forward order: the dense
    ridge solution W* on the pruned model's current inputs against the original unit's outputs, OBC on W* with the
    same Hessian (bias as an unprunable column), then the ridge refit under the mask; the next unit sees the
    refitted inputs. refit_unit=False (ablation "no refit"): keep OBC's own OBS-updated weights around W*."""
    net = copy.deepcopy(net0).eval()
    check_units_cover(net)
    masks = {}
    for kind, name in UNITS:
        W, b = unit_weight(net, kind, name)
        has_bias = b is not None
        H, G, _ = unit_grams(net, net0, Xv, kind, name, has_bias)
        H, G = H.detach().cpu().double(), G.detach().cpu().double()
        params = dict(net.named_parameters())
        groups, c0 = [], 0
        for t in unit_tensors(kind, name):
            w = params[t].numel() // params[t].shape[0]
            groups.append((c0, c0 + w, params[t].numel() - keep_counts[t]))
            c0 += w
        d = c0
        allk = torch.ones(W.shape, dtype=torch.bool)
        W0 = ridge_refit_rows(H, G, allk, has_bias, DAMP).numpy()
        g_obc = groups + ([(d, d + 1, 0)] if has_bias else [])
        Wn, alive = obc_matrix(W0, H.numpy(), g_obc, OBC_DAMP)
        keepm = torch.from_numpy(alive[:, :d].copy())
        if not refit_unit:
            Wt = (torch.from_numpy(Wn[:, :d].copy()) * keepm).to(W.dtype)
            bt = torch.from_numpy(Wn[:, d].copy()).to(b.dtype).to(b.device) if has_bias else None
        else:             # exact ridge refit under the mask (same objective)
            sol = ridge_refit_rows(H, G, keepm, has_bias, DAMP)
            Wt = (sol[:, :d] * keepm).to(W.dtype)
            bt = sol[:, -1].to(b.dtype).to(b.device) if has_bias else None
        set_unit_weight(net, kind, name, Wt.to(W.device), bt)
        params = dict(net.named_parameters())
        for (a0, a1, _), t in zip(groups, unit_tensors(kind, name)):
            masks[t] = torch.from_numpy(alive[:, a0:a1].copy()).reshape(params[t].shape)
        net.prune_masks = dict(masks)       # unit_mask of later units / the refit read this
    net.prune_masks = masks
    return net


# ------------------------------------------------------------------------------ layer-group budgets
# unit groups of TinyHAR's prunable tensors (52,724 weights): attention block (mha in / out, ff1, ff2, attn_score,
# 6,328), convs (11,900), fusion (9,408), LSTM (25,088). Keep fraction per group, written for 80 % sparsity.
ALLOC_GROUPS = {"attn": ("channel_attn.", "attn_score"), "conv": ("convs.",), "fus": ("fusion.",), "lstm": ("lstm.",)}
ALLOCS = {   # keep fractions (attn, conv, fus); lstm takes the rest of the 20 % budget
    "a0": None,                  # uniform
    "a1": (0.05, 0.15, 0.10),    # protect the LSTM
    "a2": (0.10, 0.35, 0.15),    # protect the convs
    "a3": (0.05, 0.25, 0.25),    # protect convs + fusion
    "a4": (0.05, 0.2205, 0.2205),  # sacrifice the attention block only
    "a5": (0.245, 0.245, 0.245),   # sacrifice the LSTM (keep 15 %)
    "a6": (0.05, 0.10, 0.05),    # protect the LSTM strongly
}


def group_of(t: str) -> str:
    for g, keys in ALLOC_GROUPS.items():
        if any(k in t for k in keys):
            return g
    raise KeyError(t)


def alloc_keep_counts(net0: nn.Module, level: float, name: str) -> dict:
    uni = uniform_keep_counts(net0, level)
    fr = ALLOCS[name]
    if fr is None:
        return uni
    sizes = {n: getattr(m, p).numel() for n, m, p in prunable_tensors(net0)}
    total_keep = sum(uni.values())
    scale = (1.0 - level) / 0.2          # fractions are written for 80 %; at 90 % they are halved (same proportions)
    frac = {g: f * scale for g, f in zip(("attn", "conv", "fus"), fr)}
    keep = {n: max(1, int(round(sizes[n] * frac[group_of(n)]))) for n in sizes if group_of(n) != "lstm"}
    for n in sizes:          # the two tiny, sensitive tensors stay dense (conv0: 140 weights, attn_score: 56)
        if n.endswith(("convs.0.weight", "attn_score.weight")):
            keep[n] = sizes[n]
    lstm = [n for n in sizes if group_of(n) == "lstm"]
    rest = total_keep - sum(keep.values())
    lsz = sum(sizes[n] for n in lstm)
    for i, n in enumerate(lstm):
        keep[n] = int(round(rest * sizes[n] / lsz)) if i < len(lstm) - 1 else rest - sum(keep[m] for m in lstm[:-1])
    if sum(keep.values()) != total_keep or any(keep[n] > sizes[n] or keep[n] < 1 for n in sizes):
        raise RuntimeError(f"allocation {name} infeasible")
    return keep


# ------------------------------------------------------------------------------ calibration blends

def blend(X: torch.Tensor, seed: int) -> torch.Tensor:
    """X plus len(X) blends lam x_i + (1 - lam) x_j (lam ~ U(0, 1), j a random other window of X)."""
    g = torch.Generator().manual_seed(7_000 + seed)
    j = torch.randint(0, len(X), (len(X),), generator=g)
    lam = torch.rand(len(X), 1, 1, generator=g).to(X.dtype)
    return torch.cat([X, lam.to(X.device) * X + (1 - lam.to(X.device)) * X[j.to(X.device)]])


# ------------------------------------------------------------------------------ baselines

BASELINES = ("l1_fullrecon", "wanda_fullrecon", "obc_fullrecon", "sparsegpt_fullrecon", "lamp_recon")


def build_baseline(method: str, net0: nn.Module, level: float, X_cal: torch.Tensor, damp: float = DAMP,
                   log: Callable[[str], None] = lambda x: None) -> nn.Module:
    """A pruned copy of net0 (net0 unchanged) with prune_masks; no gradient training. Every method keeps exactly
    the uniform per-tensor counts, except lamp_recon (LAMP layer budgets, same total)."""
    net0 = net0.eval()
    check_units_cover(net0)
    if method == "l1_fullrecon":
        keep = uniform_keep_counts(net0, level)
        net, _ = iterative_prune_budget(net0, keep, K=K_STEPS, beta=0.0, importance_fn=None,
                                        recon_fn=lambda n: full_reconstruct(n, net0, X_cal, damp=damp), log=log)
    elif method == "wanda_fullrecon":
        keep = uniform_keep_counts(net0, level)
        net, _ = iterative_prune_budget(net0, keep, K=K_STEPS, beta=1.0,
                                        importance_fn=lambda n: wanda_scores(n, X_cal),
                                        recon_fn=lambda n: full_reconstruct(n, net0, X_cal, damp=damp), log=log)
    elif method == "lamp_recon":
        unrecon = unreconstructed_tensors(net0, X_cal[:4])
        keep = bounded_budget(net0, level, unrecon, "lamp")
        net, _ = iterative_prune_budget(net0, keep, K=K_STEPS, beta=0.0, importance_fn=None,
                                        recon_fn=lambda n: layerwise_reconstruct(n, net0, X_cal, damp=damp), log=log)
    elif method == "obc_fullrecon":
        net = obc_prune(net0, level, X_cal)
        full_reconstruct(net, net0, X_cal, damp=damp)
    elif method == "sparsegpt_fullrecon":
        net = sparsegpt_prune(net0, level, X_cal, log=log)
        full_reconstruct(net, net0, X_cal, damp=damp)
    else:
        raise ValueError(method)
    if method != "lamp_recon":
        uni = uniform_keep_counts(net0, level)
        params = dict(net.named_parameters())
        for t, m in net.prune_masks.items():
            if int(m.sum()) != uni[t]:
                raise RuntimeError(f"{method} {t}: kept {int(m.sum())}, uniform {uni[t]}")
            if torch.any(params[t].detach()[~m.to(params[t].device)] != 0):
                raise RuntimeError(f"{method}: pruned weight non-zero in {t}")
    if not head_unpruned(net):
        raise RuntimeError(f"{method} pruned the head")
    net.prune_sparsity = level
    return net.eval()
