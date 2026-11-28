"""Gap study v7, candidate Q: full-integer-style activation fake quantization of TinyHAR (rules in RUNS.md).

Every activation a full-integer runtime stores is fake-quantized per tensor, asymmetric uniform, b bits:
  in      the backbone input (after the fixed input normalisation), always 8 bits (int8 input, standard);
  conv0-3 each conv block's output after ReLU (BN folds into the conv at deployment);
  tr      the transformer block output;   fus  the fusion output (after ReLU);   lstm  the LSTM output sequence;
  score   the temporal attention scores (before softmax);   headin  the head input.
Not quantized (disclosed): transformer internals (q / k / v, softmax, FF hidden) and LSTM gate internals.

Gradient: straight-through estimator, d q(x) / dx = 1 inside [lo, hi], 0 outside (what autograd gives on a PyTorch
fake-quant / QAT model), so GradientExplainer runs through the quantized network.

The ranges are buffers of `backbone.aq` (ActQ modules), so they are in the state dict: the SHAP cache key, the
checkpoints and deepcopy all see them. Hooks are bound methods of the ActQ modules (deepcopy rebinds them).
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

POINTS = ("in", "conv0", "conv1", "conv2", "conv3", "tr", "fus", "lstm", "score", "headin")
RATIOS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)
INPUT_BITS = 8


class ActQ(nn.Module):
    def __init__(self, bits: int):
        super().__init__()
        self.register_buffer("lo", torch.zeros(()))
        self.register_buffer("hi", torch.ones(()))
        self.register_buffer("bits", torch.tensor(float(bits)))
        self.register_buffer("on", torch.tensor(0.0))       # 0 until calibrated
        self.record: list | None = None

    def forward(self, x):
        if self.record is not None:
            self.record.append(x.detach().flatten().cpu())
        if float(self.on) == 0:
            return x
        return fake_quant(x, self.lo, self.hi, int(self.bits))

    def fwd_hook(self, mod, inp, out):
        if isinstance(out, tuple):                            # LSTM: (output sequence, (h, c))
            return (self(out[0]),) + tuple(out[1:])
        return self(out)

    def pre_hook(self, mod, inp):
        return (self(inp[0]),) + tuple(inp[1:])


def fake_quant(x, lo, hi, bits: int):
    L = 2 ** bits - 1
    scale = torch.clamp((hi - lo) / L, min=1e-12)
    xc = torch.minimum(torch.maximum(x, lo), hi)
    q = torch.round((xc - lo) / scale) * scale + lo
    return xc + (q - xc).detach()


def _bb(net):
    return net.backbone if hasattr(net, "backbone") else net


def attach(net, bits: int) -> nn.Module:
    """deepcopy of net with ActQ modules (not yet calibrated: identity until set_ranges)."""
    net = copy.deepcopy(net).eval()
    bb = _bb(net)
    bb.lstm.flatten_parameters()
    aq = nn.ModuleDict({p: ActQ(INPUT_BITS if p == "in" else bits) for p in POINTS})
    bb.add_module("aq", aq)
    bb.register_forward_pre_hook(aq["in"].pre_hook)
    for i, p in zip((2, 5, 8, 11), ("conv0", "conv1", "conv2", "conv3")):
        bb.convs[i].register_forward_hook(aq[p].fwd_hook)
    bb.channel_attn.register_forward_hook(aq["tr"].fwd_hook)
    bb.fusion.register_forward_hook(aq["fus"].fwd_hook)
    bb.lstm.register_forward_hook(aq["lstm"].fwd_hook)
    bb.attn_score.register_forward_hook(aq["score"].fwd_hook)
    bb.head.register_forward_pre_hook(aq["headin"].pre_hook)
    return net


def aq_of(net) -> nn.ModuleDict:
    return _bb(net).aq


@torch.no_grad()
def record(net, X: torch.Tensor, bs: int = 256) -> dict[str, np.ndarray]:
    """Float activations at every point on X (quantizers off)."""
    aq = aq_of(net)
    saved = {p: float(m.on) for p, m in aq.items()}
    for m in aq.values():
        m.on.fill_(0.0)
        m.record = []
    net.eval()
    for i in range(0, len(X), bs):
        net(X[i:i + bs])
    out = {p: torch.cat(m.record).numpy() for p, m in aq.items()}
    for p, m in aq.items():
        m.record = None
        m.on.fill_(saved[p])
    return out


def set_ranges(net, ranges: dict[str, tuple[float, float]]) -> None:
    for p, (lo, hi) in ranges.items():
        m = aq_of(net)[p]
        m.lo.fill_(float(lo))
        m.hi.fill_(float(hi))
        m.on.fill_(1.0)


def _qerr(x: np.ndarray, lo: float, hi: float, bits: int) -> float:
    t = torch.from_numpy(x)
    return float(((fake_quant(t, torch.tensor(lo), torch.tensor(hi), bits) - t) ** 2).mean())


def _sub(x: np.ndarray, n: int = 400_000) -> np.ndarray:
    if len(x) <= n:
        return x
    return x[np.random.default_rng(0).choice(len(x), n, replace=False)]


def ranges_minmax(acts) -> dict:
    return {p: (float(x.min()), float(x.max())) for p, x in acts.items()}


def ranges_pct(acts) -> dict:
    return {p: (float(np.percentile(x, 0.01)), float(np.percentile(x, 99.99))) for p, x in acts.items()}


def ranges_mse(acts, bits_of: dict) -> dict:
    """Per tensor, the ratio r in RATIOS of the min-max range (lo r, hi r) with the lowest quantization MSE
    (TensorRT / Banner et al. 2019 style clipping search)."""
    out = {}
    for p, x in acts.items():
        lo, hi = float(x.min()), float(x.max())
        xs = _sub(x)
        out[p] = min(((lo * r, hi * r) for r in RATIOS), key=lambda q: _qerr(xs, q[0], q[1], bits_of[p]))
    return out


@torch.no_grad()
def kl_to(net0, net, X: torch.Tensor) -> float:
    p0 = torch.log_softmax(net0.eval()(X), 1)
    p1 = torch.log_softmax(net.eval()(X), 1)
    return float((p0.exp() * (p0 - p1)).sum(1).mean())


@torch.no_grad()
def ranges_kl(net, net0, X: torch.Tensor, acts, start: dict) -> tuple[dict, float]:
    """Greedy coordinate search, points in forward order, one pass: per point the ratio in RATIOS of its min-max
    range with the lowest output KL(original || quantized) on the calibration windows, the other points fixed
    (label-free, backprop-free; the v5 lever applied to activation ranges)."""
    cur = dict(start)
    set_ranges(net, cur)
    best_kl = kl_to(net0, net, X)
    for p in POINTS:
        lo, hi = float(acts[p].min()), float(acts[p].max())
        for r in RATIOS:
            trial = {**cur, p: (lo * r, hi * r)}
            set_ranges(net, trial)
            kl = kl_to(net0, net, X)
            if kl < best_kl - 1e-12:
                best_kl, cur = kl, trial
        set_ranges(net, cur)
    return cur, best_kl


def build(method: str, net_w, net0, abits: int, X_cal: torch.Tensor) -> tuple[nn.Module, dict]:
    """net_w: the weight-quantized (or float) network. Returns the activation-quantized copy and info."""
    net = attach(net_w, abits)
    acts = record(net, X_cal)
    bits_of = {p: int(aq_of(net)[p].bits) for p in POINTS}
    if method == "minmax":
        rg = ranges_minmax(acts)
    elif method == "pct":
        rg = ranges_pct(acts)
    elif method == "mse":
        rg = ranges_mse(acts, bits_of)
    elif method == "kl":
        rg, _ = ranges_kl(net, net0, X_cal, acts, ranges_mse(acts, bits_of))
    else:
        raise ValueError(method)
    set_ranges(net, rg)
    return net.eval(), {"ranges": {p: [float(a), float(b)] for p, (a, b) in rg.items()},
                        "cal_kl_build": kl_to(net0, net, X_cal)}
