"""Scoring of compressed models on HARTH inner validation, and the label-free quantities OPEX selects with.

    score        SHAP (GradientExplainer, nsamples 200) on 50 explain windows per inner-val subject, target = the
                 original model's predicted class, background = the fold's 100 training windows:
                   lci          LCI(original SHAP seed 0, model SHAP seed 0)
                   lci_indep    LCI(original seed 0, model seed 1): independent SHAP noise, the reported LCI,
                                comparable with ceiling50 = LCI(original seed 0, original seed 1)
                   self_lci     LCI(model seed 0, model seed 1): stability of the explainer on the compressed model
                   occ_lci      LCI on occlusion attributions (48 segments replaced by the background mean)
                   agree        share of explain windows where the model predicts the original's class
    output_kl    KL(original || model) of the softmax outputs on the calibration windows and on inner val
    Probe        cheap (no SHAP) metrics of a model: inner-val accuracy / F1, KL on the calibration set and on the
                 candidate's own calibration set (own_kl, OPEX's budget criterion), and accuracy / KL on three
                 label-free shifted copies of inner val (diagnostics only)
    fm_extra_loss  function matching on mixup blends (Beyer et al., CVPR 2022) for the KD fine-tuning of Setting B
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from har.augment import draw_older_like_r3_params, older_like, older_like_r3, rotate_sensors
from har.compression import KD, attribution_grad_context, kd_kl_term
from har.pruning import PRUNE, calibration_pick
from har.train import pooled_macro_f1, predict_proba
from lci.metric import aggregate_time_segments, compute_lci_by_subject

EXPLAIN_PER_SUBJECT = 50
CAL = {"per_cell": PRUNE["cal_per_cell"], "seed0": PRUNE["cal_seed"]}
SEG, NSEG, C = 16, 8, 6
SHIFT_SEED = 7


def calibration(ctx, seed: int, per_cell: int, smoke: bool):
    """The ~980 calibration windows of calibration seed `seed` (seed 0 = the fold context's set)."""
    if seed == 0 and per_cell == CAL["per_cell"]:
        return ctx.X_cal
    tr = ctx.tr
    per = 2 if smoke else per_cell
    pick = calibration_pick(tr.y, tr.subject, per, CAL["seed0"] + seed + (0 if per_cell == CAL["per_cell"] else 100))
    return torch.from_numpy(tr.X[pick]).to(ctx.dev)


def load_ckpt(ctx, path: Path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    net = copy.deepcopy(ctx.net0).cpu()
    net.load_state_dict(c["state_dict"])
    net.prune_masks = {n: m.bool() for n, m in c.get("prune_masks", {}).items()}
    return net.to(ctx.dev).eval()


# ------------------------------------------------------------------------------ attributions and LCI

@torch.no_grad()
def occlusion(net, X: torch.Tensor, target: np.ndarray, bg_mean: torch.Tensor, bs: int = 64) -> np.ndarray:
    """f_c(x) - f_c(x with segment (axis, 16 samples) replaced by the background mean), 48 features."""
    net.eval()
    out = np.zeros((len(X), C * NSEG), dtype=np.float32)
    for i in range(0, len(X), bs):
        x = X[i:i + bs]
        t = torch.as_tensor(target[i:i + bs], device=x.device).long()
        base = net(x).gather(1, t[:, None]).squeeze(1)
        for ax in range(C):
            for sg in range(NSEG):
                xo = x.clone()
                xo[:, ax, sg * SEG:(sg + 1) * SEG] = bg_mean[ax, sg * SEG:(sg + 1) * SEG]
                out[i:i + bs, ax * NSEG + sg] = (base - net(xo).gather(1, t[:, None]).squeeze(1)).cpu().numpy()
    return out


def lci_mean(A_ref, A, subj, mask=None) -> float:
    """Subject mean of per-subject LCI (k = 10, omega = 0.5); subjects with fewer than 3 windows are skipped."""
    A_ref, A, subj = np.asarray(A_ref), np.asarray(A), np.asarray(subj)
    if mask is not None:
        A_ref, A, subj = A_ref[mask], A[mask], subj[mask]
    vals = []
    for s in sorted(set(subj.tolist())):
        if (subj == s).sum() >= 3:
            vals.append(compute_lci_by_subject(A_ref[subj == s], A[subj == s], subj[subj == s], k=10, omega=0.5)[s]["lci"])
    return float(np.mean(vals)) if vals else float("nan")


class Refs:
    """The original model's reference attributions on the explain windows (SHAP seeds 0 and 1, occlusion)."""

    def __init__(self, ctx, nsamples):
        self.seg = lambda A: aggregate_time_segments(A)
        self.A0 = self.seg(ctx.A_ref_ex)
        t = time.perf_counter()
        self.A0s1 = self.seg(ctx.shap_eval(ctx.net0, "original-seed1", seed=1))
        self.bg_mean = ctx.bg.mean(0)
        self.O0 = occlusion(ctx.net0, ctx.X_ex, ctx.target_ex, self.bg_mean)
        self.seconds = time.perf_counter() - t
        self.ceiling50 = lci_mean(self.A0, self.A0s1, ctx.ex_subj)


def score(ctx, refs: Refs, net, tag: str, extras: bool, nsamples: int, attr_path: Path | None):
    o, rows = ctx.assess(net, tag)
    A = refs.seg(ctx.shap_eval(net, tag))            # cache hit (computed by assess)
    logits = predict_proba(net, ctx.X_ex.cpu().numpy(), ctx.dev)
    pred = logits.argmax(1)
    agree = pred == ctx.target_ex
    o.update({"agree": float(agree.mean()), "lci_agree": lci_mean(refs.A0, A, ctx.ex_subj, agree),
              "lci_disagree": lci_mean(refs.A0, A, ctx.ex_subj, ~agree)})
    save = {"A0": A.astype(np.float32), "pred": pred, "proba": logits.astype(np.float32)}
    if extras:
        t = time.perf_counter()
        A1 = refs.seg(ctx.shap_eval(net, f"{tag}-seed1", seed=1))
        O = occlusion(net, ctx.X_ex, ctx.target_ex, refs.bg_mean)
        o.update({"lci_indep": lci_mean(refs.A0, A1, ctx.ex_subj), "self_lci": lci_mean(A, A1, ctx.ex_subj),
                  "occ_lci": lci_mean(refs.O0, O, ctx.ex_subj), "extras_seconds": time.perf_counter() - t})
        save.update({"A1": A1.astype(np.float32), "O": O})
    if attr_path is not None:
        attr_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(attr_path, **save)
    return o, rows


def f1_accuracy(ctx, net):
    pred = predict_proba(net, ctx.va.X, ctx.dev).argmax(1)
    return pooled_macro_f1(ctx.va.y, pred), float((pred == ctx.va.y).mean())


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows to a CSV atomically (the file is rewritten through a temporary file)."""
    df = pd.DataFrame(rows)
    if path.exists():
        # label / prediction strings (the held-out y, pred) must stay strings: parsed as numbers they lose
        # their leading zeros
        df = pd.concat([pd.read_csv(path, dtype={"y": str, "pred": str, "subject": str}), df], ignore_index=True)
    tmp = path.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(path)


# ------------------------------------------------------------------------------ output closeness

@torch.no_grad()
def output_kl(ctx, net) -> dict:
    """KL(original || model) of the softmax outputs, on the ~980 calibration windows (label-free) and on the
    inner-val F1 windows."""
    out = {}
    for nm, X in (("cal_kl", ctx.X_cal), ("val_kl", torch.from_numpy(ctx.va.X[:4000]).to(ctx.dev))):
        p0 = torch.log_softmax(ctx.net0.eval()(X), 1)
        p1 = torch.log_softmax(net.eval()(X), 1)
        out[nm] = float((p0.exp() * (p0 - p1)).sum(1).mean())
    return out


@torch.no_grad()
def logp(net, X, dev: str, bs: int = 2048) -> np.ndarray:
    X = X if isinstance(X, torch.Tensor) else torch.from_numpy(X)
    out = [torch.log_softmax(net.eval()(X[i:i + bs].to(dev)), 1).cpu() for i in range(0, len(X), bs)]
    return torch.cat(out).double().numpy()


def kl(p0, p1) -> float:
    return float((np.exp(p0) * (p0 - p1)).sum(1).mean())


class Probe:
    """Cheap (no SHAP) metrics of a model: inner-val accuracy / F1, KL on calibration sets, shift accuracy / KL."""

    def __init__(self, ctx):
        from sklearn.metrics import f1_score
        self.f1 = lambda y, p: float(f1_score(y, p, average="macro"))
        self.ctx = ctx
        va = ctx.va
        pr = draw_older_like_r3_params(len(va), SHIFT_SEED)
        self.X = {"val": va.X, "olderlike": older_like_r3(va.X, pr["s"], pr["a"], pr["axes"], pr["angles"]),
                  "stretchscale": older_like(va.X, pr["s"], pr["a"]),
                  "rotation": rotate_sensors(va.X, pr["axes"], pr["angles"])}
        self.y = va.y
        self.ref = {k: logp(ctx.net0, X, ctx.dev) for k, X in self.X.items()}
        self.ref_cal = logp(ctx.net0, ctx.X_cal, ctx.dev)
        self.acc0 = {k: float((v.argmax(1) == self.y).mean()) for k, v in self.ref.items()}

    def __call__(self, net, Xown: torch.Tensor | None, ref_own: np.ndarray | None) -> dict:
        o = {}
        for k, X in self.X.items():
            lp = logp(net, X, self.ctx.dev)
            pr = lp.argmax(1)
            o[f"{k}_acc"] = float((pr == self.y).mean())
            o[f"d_{k}_acc"] = o[f"{k}_acc"] - self.acc0[k]
            o[f"{k}_kl"] = kl(self.ref[k], lp)
            if k == "val":
                o["val_f1"] = self.f1(self.y, pr)
        o["cal_kl"] = kl(self.ref_cal, logp(net, self.ctx.X_cal, self.ctx.dev))
        o["own_kl"] = kl(ref_own, logp(net, Xown, self.ctx.dev)) if Xown is not None else o["cal_kl"]
        return o


# ------------------------------------------------------------------------------ Setting B fine-tuning term

def fm_extra_loss(teacher, X_train: torch.Tensor, seed: int):
    """Function matching on mixup blends of training windows (Beyer et al. 2022): alpha T^2 KL at T = KD['T']."""
    g = torch.Generator().manual_seed(9_000 + seed)
    T, alpha = KD["T"], KD["alpha"]

    def f(model, idx):
        n = len(idx)
        j = torch.randint(0, len(X_train), (n,), generator=g).to(X_train.device)
        lam = torch.rand(n, 1, 1, generator=g).to(X_train.device)
        xm = lam * X_train[idx] + (1 - lam) * X_train[j]
        with torch.no_grad():
            zt = teacher(xm)
        with attribution_grad_context():     # eval-mode student through the LSTM on CUDA (see har.compression)
            zs = model(xm)
        return alpha * T ** 2 * kd_kl_term(zs, zt, T)
    return f
