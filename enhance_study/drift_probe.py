"""Label-free temporal attribution-drift probe on calibration (training) windows, no inner-val data.

For a model f and the original f0: path points z = b + a (x - b) (x = calibration windows, b = background windows,
a ~ U(0, 1)), target c = f0's class on x. For each (axis, segment) feature s, the single-point attribution
phi_s(z) = (f_c(z + eps v_s) - f_c(z - eps v_s)) / (2 eps), v_s = (x - b) restricted to s (a forward-only estimate of
GradientExplainer's per-point attribution). Profile = mean |phi_s| over points, averaged over the 6 axes, per time
segment; reported as the ratio model / original, and the late/early ratio mean(seg 5-7) / mean(seg 0-2).
"""

from __future__ import annotations

import torch

import gap_study_v3.confirm as C3


@torch.no_grad()
def segment_profile(net, net0, X: torch.Tensor, bg: torch.Tensor, n: int = 400, seed: int = 0, eps: float = 1e-3,
                    reps: int = 2) -> torch.Tensor:
    """(8,) mean |phi| per time segment of `net`, on the same points as for net0 (call with both)."""
    g = torch.Generator().manual_seed(33_000 + seed)
    X = X.detach().cpu().double()[:n]
    bg = bg.detach().cpu().double()
    out = torch.zeros(C3.C * C3.NSEG, dtype=torch.float64)
    m = net.eval().double()
    m0 = net0.eval().double()
    for _ in range(reps):
        b = bg[torch.randint(0, len(bg), (len(X),), generator=g)]
        a = torch.rand(len(X), 1, 1, generator=g, dtype=torch.float64)
        z = b + a * (X - b)
        c = m0(X).argmax(1)
        d = X - b
        for ax in range(C3.C):
            for s in range(C3.NSEG):
                v = torch.zeros_like(X)
                v[:, ax, s * C3.SEG:(s + 1) * C3.SEG] = d[:, ax, s * C3.SEG:(s + 1) * C3.SEG]
                fp = m(z + eps * v).gather(1, c[:, None])
                fm = m(z - eps * v).gather(1, c[:, None])
                out[ax * C3.NSEG + s] += ((fp - fm) / (2 * eps)).abs().mean()
    net.float()
    net0.float()
    return out.reshape(C3.C, C3.NSEG).mean(0) / reps


def drift(net, net0, X, bg, **kw) -> dict:
    p = segment_profile(net, net0, X, bg, **kw)
    p0 = segment_profile(net0, net0, X, bg, **kw)
    r = (p / p0)
    return {"profile_ratio": [round(float(v), 4) for v in r],
            "late_early": float(r[5:].mean() / r[:3].mean())}
