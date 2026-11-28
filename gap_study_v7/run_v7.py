"""Gap study v7, candidate Q (2026-11-28, Ansel): activation quantization, full-integer deployment form. No new
method. HARTH inner val only. Rules written before any result: gap_study_v7/RUNS.md.

    $env:PYTHONPATH = "bit-reduction-test"
    python -m gap_study_v7.run_v7 --folds 0 --stages ref aq:8:8 aq:8:4 aq:4:4 --device cuda --worker aq --machine-name Ansel --resume
    python -m gap_study_v7.run_v7 --folds 0 --stages aqat:8:4:20:1e-4 aqat:4:4:20:1e-4 --device cuda --worker qat --machine-name Ansel --resume
    python -m gap_study_v7.run_v7 --folds 0 --stages ref aq:4:4 aqat:4:4:1:1e-4 --smoke --out <scratchpad>

Scoring = gap_study_v3.confirm.score (unchanged): 50 explain windows per inner-val subject, GradientExplainer
nsamples 200 through the fake-quantized network (straight-through gradients), lci_indep, occlusion LCI.

Stage aq:W:A[:methods]   weights W bits per channel (8: RTN; 4: GPTQ, v6's gap_study_v6.quant_v6; 32: float),
                         activations A bits per tensor (actquant.POINTS; input 8 bits), ranges from the 978
                         calibration windows by minmax / pct / mse / kl (actquant.build)
Stage aqat:W:A:E:lr      same-size maximum: QAT + fmkd (v6's quant_v6.qat_fmkd: STE weights, KD + function matching)
                         with the activation ranges fixed, started from the one-shot model with the lowest
                         calibration output KL (label-free choice; never the explanation)
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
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
import gap_study_v3.confirm as C3  # noqa: E402
import gap_study_v5.run_v5 as V5  # noqa: E402
import gap_study_v6.quant_v6 as Q6  # noqa: E402
import gap_study_v7.actquant as AQ  # noqa: E402
from har import runlog as R  # noqa: E402
from har.compression import ptq_per_channel  # noqa: E402

OUT = ROOT / "results" / "gap-study-v7" / "activation-quant"
P = "gap-study-v7-actquant-validation-tinyhar"
CKPT = C3.CHECKPOINT_DIR / "gap-study-v7"
ATTR = C3.PROCESSED_DIR / "gap-study-v7" / "attributions"
METHODS = ["minmax", "pct", "mse", "kl"]


def plan(stages: list[str]) -> list[dict]:
    rows = []
    for st in stages:
        f = st.split(":")
        if st == "ref":
            rows.append({"stage": "ref", "method": "original", "seed": 0})
        elif f[0] == "aq":
            for m in (f[3].split(",") if len(f) > 3 else METHODS):
                if m not in METHODS:
                    raise ValueError(m)
                rows.append({"stage": "aq", "method": m, "wbits": int(f[1]), "abits": int(f[2]), "seed": 0})
        elif f[0] == "aqat":
            rows.append({"stage": "aqat", "method": "qat_fmkd", "wbits": int(f[1]), "abits": int(f[2]),
                         "epochs": int(f[3]), "lr": float(f[4]), "seed": 0})
        else:
            raise ValueError(st)
    return rows


def run_id(r: dict) -> str:
    if r["stage"] == "ref":
        return "original-seed0"
    base = f"w{r['wbits']}a{r['abits']}"
    if r["stage"] == "aq":
        return f"{r['method']}-{base}-seed{r['seed']}"
    return f"qat_fmkd-{base}-seed{r['seed']}-lr{r['lr']:g}-e{r['epochs']}"


def weights(ctx, wbits: int):
    if wbits >= 32:
        return ctx.net0
    if wbits == 8:
        net, _ = ptq_per_channel(ctx.net0, 8)
        return net.eval()
    return Q6.gptq_quantize(ctx.net0, wbits, ctx.X_cal)


def build_aq(r: dict, ctx, cache: dict):
    key = r["wbits"]
    if key not in cache:
        cache[key] = weights(ctx, key)
    net, info = AQ.build(r["method"], cache[key], ctx.net0, r["abits"], ctx.X_cal)
    net.prune_masks = {}
    return net, info


def build_qat(r: dict, ctx, a, cache: dict):
    starts = []
    for m in METHODS:
        net, info = build_aq({**r, "stage": "aq", "method": m}, ctx, cache)
        starts.append((info["cal_kl_build"], m, net))
    kl, m, net = min(starts, key=lambda t: t[0])
    net, info = Q6.qat_fmkd(net, ctx, r["wbits"], 1 if a.smoke else r["epochs"], r["lr"], r["seed"], a.ft_device)
    net = net.to(ctx.dev).eval()
    net.prune_masks = {}
    info.update({"start_method": m, "start_cal_kl": kl})
    return net, info


def run_fold(k: int, a) -> None:
    out = Path(a.out) if a.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{P}-fold{k}-{a.machine_name}-{a.worker}"
    models_csv, subj_csv = Path(f"{stem}-models.csv"), Path(f"{stem}-per-subject-lci.csv")
    done = set(pd.read_csv(models_csv).run_id) if (a.resume and models_csv.exists()) else set()
    if not a.resume and models_csv.exists():
        raise SystemExit(f"{models_csv} exists; pass --resume")
    BC.DESIGN["explain_per_subject"] = C3.EXPLAIN_PER_SUBJECT
    if a.smoke:
        BC.SMOKE["explain_per_subject"] = 3
    t0 = time.perf_counter()
    ctx = BC.FoldContext(k, a.device, a.smoke, None)
    refs = C3.Refs(ctx, ctx.nsamples)
    attr_dir = (Path(a.out) / "attributions") if a.out else ATTR
    ck_dir = (Path(a.out) / "ckpt") if a.out else CKPT
    cfgp = Path(f"{stem}-config.json")
    if not cfgp.exists():
        cfgp.write_text(json.dumps({"command": " ".join(sys.argv), "fold": k, "device": a.device,
                                    "ft_device": a.ft_device, "machine": a.machine_name, "torch": torch.__version__,
                                    "explain_per_subject": C3.EXPLAIN_PER_SUBJECT, "window_hashes": ctx.hashes,
                                    "ceiling50": refs.ceiling50, "points": AQ.POINTS, "ratios": AQ.RATIOS,
                                    "input_bits": AQ.INPUT_BITS, "plan": plan(a.stages)}, indent=2, default=str),
                        encoding="utf-8")
    base = {"fold": k, "machine_name": a.machine_name, "device": a.device, "ceiling50": refs.ceiling50}
    cache: dict = {}
    for r in plan(a.stages):
        rid = run_id(r)
        if rid in done:
            continue
        ts = time.perf_counter()
        info, t_ft, rows = {}, 0.0, []
        if r["stage"] == "ref":
            f1, acc = C3._f1acc(ctx, ctx.net0)
            o = {"f1": f1, "accuracy": acc, "lci": 1.0, "lci_indep": refs.ceiling50, "self_lci": refs.ceiling50,
                 "occ_lci": 1.0, "agree": 1.0}
        else:
            net, info = build_aq(r, ctx, cache) if r["stage"] == "aq" else build_qat(r, ctx, a, cache)
            t_ft = info.get("seconds", time.perf_counter() - ts)
            o, rows = C3.score(ctx, refs, net, f"gs7-{rid}", True, ctx.nsamples, attr_dir / f"fold{k}-{rid}.npz")
            o.update(V5.output_kl(ctx, net))
            ck = ck_dir / f"fold{k}-{a.machine_name}-{rid}.pt"
            ck.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"run_id": rid, "fold": k, "ranges": info.get("ranges"),
                        "state_dict": {n: t.cpu() for n, t in net.state_dict().items()}}, ck)
            if info.get("history"):
                pd.DataFrame(info["history"]).assign(run_id=rid, fold=k).to_csv(
                    f"{stem}-history.csv", mode="a", header=not Path(f"{stem}-history.csv").exists(), index=False)
        C3._append(models_csv, [{**base, "run_id": rid, **r, **o, "ft_seconds": t_ft,
                                 "start_method": info.get("start_method"), "start_cal_kl": info.get("start_cal_kl"),
                                 "ranges": json.dumps(info["ranges"]) if info.get("ranges") else None,
                                 "seconds_total": time.perf_counter() - ts}])
        if rows:
            C3._append(subj_csv, [{**base, "run_id": rid, **r, **x} for x in rows])
        print(f"fold {k} {rid}: F1 {o['f1']:.3f} acc {o['accuracy']:.3f} LCI {o['lci']:.3f} "
              f"indep {o.get('lci_indep', float('nan')):.3f} occ {o.get('occ_lci', float('nan')):.3f} "
              f"agree {o.get('agree', float('nan')):.3f} calKL {o.get('cal_kl', float('nan')):.4f} "
              f"[{time.perf_counter() - ts:.0f}s, total {time.perf_counter() - t0:.0f}s]", flush=True)
    print(f"fold {k} stages {a.stages} done in {time.perf_counter() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--stages", nargs="+", default=["ref"])
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="scoring device")
    ap.add_argument("--ft-device", choices=["cpu", "cuda"], default="cuda", help="training device")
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
