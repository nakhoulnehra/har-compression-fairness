"""Gap study v7, candidate T: time-resolved LCI of every v3-v6 model, from the raw SHAP cache (no new model, no new
SHAP run; CPU only). Rules in gap_study_v7/RUNS.md.

Each model's saved 48-feature attributions (data/processed/har/gap-study-v*/attributions/fold{k}-{rid}.npz: A0 = SHAP
seed 0, A1 = seed 1) are matched bit for bit to the raw (150, 6, 128) cache files of the same fold
(aggregate_time_segments(A_raw).astype(float32) == A0), then LCI is recomputed on segments of s samples.

    python -m gap_study_v7.timeres                 # all folds -> results/gap-study-v7/time-resolved/
    python -m gap_study_v7.timeres --folds 0 --out <scratchpad>
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from har.paths import PROCESSED_DIR, SHAP_CACHE_DIR  # noqa: E402
from lci.metric import aggregate_time_segments, compute_lci_by_subject  # noqa: E402

CACHE = SHAP_CACHE_DIR / "bit-reduction-test"
OUT = ROOT / "results" / "gap-study-v7" / "time-resolved"
VERSIONS = {"v3": "gap-study-v3/phase2", "v4": "gap-study-v4/validation", "v5": "gap-study-v5/validation",
            "v6": "gap-study-v6/validation"}
SEGS = (16, 8, 4, 2, 1)
OMEGA = 0.5


def k_for(seg: int) -> int:
    return int(round(10 * (768 // seg) / 48))


def fp(A48: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(A48, dtype=np.float32).tobytes()).hexdigest()


def seg_feats(A: np.ndarray, seg: int) -> np.ndarray:
    return aggregate_time_segments(A, seg_len=seg)


def lci_subject_mean(A_ref, A, subj, seg) -> float:
    r = compute_lci_by_subject(seg_feats(A_ref, seg), seg_feats(A, seg), subj, k=k_for(seg), omega=OMEGA)
    return float(np.mean([v["lci"] for v in r.values()]))


def index_cache(k: int) -> tuple[dict, dict]:
    """fingerprint(48-feature float32) -> raw cache path, for every 150-window file of fold k; plus the originals."""
    idx, orig = {}, {}
    for p in sorted(glob.glob(str(CACHE / f"bitred-fold{k}-eval-*.npz"))):
        if p.endswith(".tmp.npz"):
            continue
        with np.load(p, allow_pickle=False) as z:
            A = z["A"]
            if A.shape[0] != 150:
                continue
            cfg = json.loads(str(z["config"]))
            ids = z["window_ids"].tolist()
        name = Path(p).name
        if cfg["nsamples"] != 200:
            continue
        idx.setdefault(fp(seg_feats(A, 16)), p)
        if name.startswith(f"bitred-fold{k}-eval-original-seed1-"):
            orig[1] = (p, ids)
        elif name.startswith(f"bitred-fold{k}-eval-original-"):
            orig[0] = (p, ids)
    return idx, orig


def load_raw(p: str) -> np.ndarray:
    with np.load(p, allow_pickle=False) as z:
        return z["A"].astype(np.float64)


def model_rows(version: str, k: int) -> pd.DataFrame:
    fs = glob.glob(str(ROOT / "results" / VERSIONS[version] / f"*fold{k}-*models.csv"))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df = df[df.get("stage").astype(str) != "ref"] if "stage" in df else df
    return df.drop_duplicates("run_id", keep="last")


def run_fold(k: int, subj_of: np.ndarray | None = None) -> pd.DataFrame:
    idx, orig = index_cache(k)
    if 0 not in orig or 1 not in orig:
        raise SystemExit(f"fold {k}: original seed-0 / seed-1 cache files not found")
    (p0, ids0), (p1, ids1) = orig[0], orig[1]
    assert ids0 == ids1
    O0, O1 = load_raw(p0), load_raw(p1)
    subj = np.array([i.split("|")[0] if "|" in i else i.rsplit("_", 1)[0] for i in ids0]) if subj_of is None else subj_of
    out = []
    ceil = {s: lci_subject_mean(O0, O1, subj, s) for s in SEGS}
    out += [{"fold": k, "version": "ref", "run_id": "original", "seg": s, "k": k_for(s), "n_features": 768 // s,
             "lci_s0": 1.0, "lci_indep": ceil[s], "ceiling": ceil[s]} for s in SEGS]
    n_found = n_miss = 0
    for v in VERSIONS:
        df = model_rows(v, k)
        adir = PROCESSED_DIR / VERSIONS[v].split("/")[0] / "attributions"
        for _, r in df.iterrows():
            ap = adir / f"fold{k}-{r.run_id}.npz"
            if not ap.exists():
                continue
            with np.load(ap, allow_pickle=False) as z:
                if "A1" not in z:
                    continue
                q0, q1 = idx.get(fp(z["A0"])), idx.get(fp(z["A1"]))
            if q0 is None or q1 is None:
                n_miss += 1
                continue
            n_found += 1
            A0, A1 = load_raw(q0), load_raw(q1)
            for s in SEGS:
                out.append({"fold": k, "version": v, "run_id": r.run_id, "seg": s, "k": k_for(s),
                            "n_features": 768 // s, "lci_s0": lci_subject_mean(O0, A0, subj, s),
                            "lci_indep": lci_subject_mean(O0, A1, subj, s), "ceiling": ceil[s]})
    print(f"fold {k}: {n_found} models matched to the raw cache, {n_miss} not found; ceiling "
          + ", ".join(f"s{s} {ceil[s]:.3f}" for s in SEGS), flush=True)
    return pd.DataFrame(out)


def subjects_for_fold(k: int) -> np.ndarray:
    """Explain-window subjects in cache order (bitred.context.select_windows, 50 per subject)."""
    sys.path.insert(0, str(ROOT / "bit-reduction-test"))
    import bitred.context as BC
    BC.DESIGN["explain_per_subject"] = 50
    w = BC.select_windows(k, False)
    return w["va"].subject[w["ex"]], w["ex_ids"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for k in a.folds:
        subj, ids = subjects_for_fold(k)
        _, orig = index_cache(k)
        if orig[0][1] != list(ids):
            raise SystemExit(f"fold {k}: cached original windows differ from the 50-per-subject explain windows")
        frames.append(run_fold(k, np.asarray(subj)))
    df = pd.concat(frames, ignore_index=True)
    meta = []
    for v in VERSIONS:
        for k in a.folds:
            m = model_rows(v, k)
            if len(m):
                meta.append(m.assign(version=v, fold=k))
    meta = pd.concat(meta, ignore_index=True)
    keep = [c for c in ["version", "fold", "run_id", "stage", "method", "level", "bits", "width", "seed", "lr",
                        "start", "f1", "accuracy", "lci_indep", "occ_lci"] if c in meta]
    meta = meta[keep].rename(columns={"lci_indep": "lci_indep_48_saved", "occ_lci": "occ_lci_48"})
    df = df.merge(meta, on=["version", "fold", "run_id"], how="left")
    path = out / "gap-study-v7-time-resolved-lci-all-models-per-fold.csv"
    df.to_csv(path, index=False, lineterminator="\n")
    chk = df[(df.seg == 16) & (df.version != "ref")]
    err = (chk.lci_indep - chk.lci_indep_48_saved).abs().max()
    print(f"wrote {path} ({len(df)} rows); reproduction check s = 16 vs saved lci_indep: max |diff| {err:.2e}")


if __name__ == "__main__":
    main()
