"""Label-free probe of LSTM-refit fixes for the temporal attribution drift (fold 0, P's saved candidates, masks fixed).
Only training windows are used (calibration set, background); no inner-val data, no labels.

    $env:PYTHONPATH = "bit-reduction-test"
    python -m enhance_study.lstm_fix_probe --fold 0 --cands P-80pct-seed0-a5 P-80pct-seed0-a3
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "bit-reduction-test"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bitred.context as BC  # noqa: E402
import gap_study_v3.baselines as GB  # noqa: E402
import gap_study_v3.confirm as C3  # noqa: E402
import paper_study.run_paper as PS  # noqa: E402
from enhance_study.drift_probe import drift  # noqa: E402
from har.xgp3 import ridge_refit_rows  # noqa: E402
from tradeoff_study.run_oneshot import kl, logp  # noqa: E402

LSTM = GB.LSTM


def lstm_grams(net, net0, X, w_t: torch.Tensor | None, bs: int = 256):
    """Weighted grams of the LSTM unit: row (window, step t) weighted by w_t[t] (None = 1)."""
    H = G = None
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        Xr, _ = GB.unit_rows(net, xb, "lstm", LSTM)
        _, Yo = GB.unit_rows(net0, xb, "lstm", LSTM)
        Xr, Yo = Xr.detach().double(), Yo.detach().double()
        Xr = torch.cat([Xr, torch.ones(len(Xr), 1, dtype=Xr.dtype)], 1)
        if w_t is not None:
            T = len(w_t)
            sw = w_t.double().sqrt().repeat(len(Xr) // T)[:, None]
            Xr, Yo = Xr * sw, Yo * sw
        H = Xr.T @ Xr if H is None else H + Xr.T @ Xr
        G = Xr.T @ Yo if G is None else G + Xr.T @ Yo
    return H, G


def refit_lstm(net, net0, X, w_t=None, loops: int = 1):
    for _ in range(loops):
        W, b = GB.unit_weight(net, "lstm", LSTM)
        H, G = lstm_grams(net, net0, X, w_t)
        keep = GB.unit_mask(net, "lstm", LSTM).cpu()
        theta = torch.cat([W, b[:, None]], 1).detach().cpu().double()
        sol = ridge_refit_rows(H, G, keep, True, GB.DAMP, old=theta)
        d = keep.shape[1]
        Wn = torch.where(keep & (sol[:, :d] == 0), W, sol[:, :d].to(W.dtype)) * keep.to(W.dtype)
        GB.set_unit_weight(net, "lstm", LSTM, Wn, sol[:, -1].to(b.dtype))
    # downstream unit (attn_score) refit on the new states, as P's refit does
    sub = copy.deepcopy(net)
    for kind, name in GB.UNITS[-1:]:
        Wd, bd = GB.unit_weight(net, kind, name)
        Hd, Gd, _ = GB.unit_grams(net, net0, X, kind, name, bd is not None)
        keepd = GB.unit_mask(net, kind, name).cpu()
        th = torch.cat([Wd, bd[:, None]], 1).detach().cpu().double()
        s = ridge_refit_rows(Hd.detach(), Gd.detach(), keepd, True, GB.DAMP, old=th)
        dd = keepd.shape[1]
        GB.set_unit_weight(net, kind, name, (s[:, :dd] * keepd).to(Wd.dtype), s[:, -1].to(bd.dtype))
    del sub
    return net


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--cands", nargs="+", default=["P-80pct-seed0-a5"])
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    BC.DESIGN["explain_per_subject"] = C3.EXPLAIN_PER_SUBJECT
    ctx = BC.FoldContext(a.fold, "cpu", False, None)
    Xv = PS.cal_set(ctx, PS.VARIANTS["P"], 0, False)
    ref = logp(ctx.net0, Xv, "cpu")
    T = 8
    t = torch.arange(1, T + 1, dtype=torch.float64)
    settings = {"base": None, "loop3": ("loop", 3), "tw_lin": ("w", t / T), "tw_sq": ("w", (t / T) ** 2),
                "tw_rev": ("w", (T + 1 - t) / T), "tw_lin_loop3": ("wl", t / T)}
    for c in a.cands:
        for name, st in settings.items():
            net = PS.load_ckpt(ctx, C3.CHECKPOINT_DIR / "enhance-study" / "cand" / f"fold{a.fold}-Ansel-{c}.pt")
            if st is not None:
                if st[0] == "loop":
                    refit_lstm(net, ctx.net0, Xv, None, st[1])
                elif st[0] == "w":
                    refit_lstm(net, ctx.net0, Xv, st[1], 1)
                else:
                    refit_lstm(net, ctx.net0, Xv, st[1], 3)
            dr = drift(net, ctx.net0, ctx.X_cal, ctx.bg, n=200, reps=1)
            print(json.dumps({"cand": c, "setting": name, "own_kl": round(kl(ref, logp(net, Xv, "cpu")), 5), **dr}),
                  flush=True)


if __name__ == "__main__":
    main()
