"""Paper runs, plan v3 section 4 ("analyses with no new runs"): held-out LCI per activity, from the SHAP cache only.

    python -m paper_study.per_activity --folds 0 1                          (3050: every model of folds 0-1)
    python -m paper_study.per_activity --folds 2 3 4 --labels paper         (2080: the paper-final models)
    python -m paper_study.per_activity --folds 2 3 4 --labels enhance       (3050: plain OBC 80 / 90 %, whose
                                                                             enhancement-study test ran there)
    python -m paper_study.per_activity --folds 0 --check-only

Reads the per-window SHAP that paper_study.heldout (= gap_study_v4.test_confirm) cached for every held-out model
(tag gs4-test-fold<k>-<group>-<label>, model SHAP seeds 0 and 1) and the original model's (tag
har-noise-floor-fold<k>-<group>, seeds 0 and 1). Never computes SHAP: a missing cache file stops the run, so it must
run on the machine that scored the fold (its data/processed/har/shap-cache/). No window data are loaded; the true
activity of each explain window comes from results/har-setup/har-explain-windows.csv.

Per (model, group, subject, true activity) with >= 3 explain windows: LCI with independent SHAP noise (original
seed 0 vs model seed 1, 48 time segments, k = 10, omega = 0.5, as the per-subject LCI) and the uncompressed ceiling
(original seed 0 vs seed 1) on the same windows. Check: the per-subject LCI over all windows must equal lci_indep in
the held-out CSV (max |diff| printed; the run stops above 1e-6).
Output: results/paper-final/test/paper-final-test-tinyhar-per-activity-fold<k>.csv (--labels all / paper) or
...-per-activity-enhance-fold<k>.csv (--labels enhance); analyze_paper reads both.
P-plainobc at 80 / 90 % = the enhancement study's held-out models (labels ENH_P80 / ENH_P90 [_s1 / _s2]).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lci.metric import aggregate_time_segments, compute_lci  # noqa: E402

RES = ROOT / "results" / "paper-final" / "test"
ENH = ROOT / "results" / "enhance-study" / "test"
CACHE = ROOT / "data" / "processed" / "har" / "shap-cache"
EXPLAIN = ROOT / "results" / "har-setup" / "har-explain-windows.csv"
SPLIT = {"general": "harth_test", "older": "har70plus_test"}
CLASS_NAMES = ("walking", "shuffling", "stairs_up", "stairs_down", "standing", "sitting", "lying")
K, OMEGA, MIN_WINDOWS, NSAMPLES = 10, 0.5, 3, 200
ENH_LABEL = re.compile(r"^ENH_P(?P<pct>\d\d)(?:_s(?P<seed>\d))?$")


def paper_label(label: str) -> str:
    """Held-out label in the paper's naming (ENH_P80_s1 -> P-plainobc-80pct-seed1)."""
    m = ENH_LABEL.match(label)
    return f"P-plainobc-{m['pct']}pct-seed{m['seed'] or 0}" if m else label


def labels_of_fold(k: int, res: Path = RES, enh: Path = ENH, which: str = "all") -> dict[str, pd.DataFrame]:
    """{label: its per-subject held-out rows} for fold k: paper-final sets ("paper"), plain OBC 80 / 90 % from the
    enhancement study ("enhance"), or both ("all")."""
    out = {}
    for f in sorted(res.glob(f"paper-final-test-tinyhar-*-fold{k}-per-subject.csv")) if which != "enhance" else []:
        d = pd.read_csv(f, dtype={"subject": str}, usecols=["fold", "label", "group", "subject", "lci_indep"])
        for lab, g in d.groupby("label"):
            if lab != "original":                    # the original = the ceiling column of every row
                out.setdefault(lab, g)
    f = enh / f"enhance-test-tinyhar-fold{k}-per-subject.csv"
    if which != "paper" and f.exists():
        d = pd.read_csv(f, dtype={"subject": str}, usecols=["fold", "label", "group", "subject", "lci_indep"])
        for lab, g in d.groupby("label"):
            if ENH_LABEL.match(lab) and paper_label(lab) not in out:
                out[lab] = g
    return out


def read_cache(cache: Path, tag: str) -> list[tuple[dict, Path]]:
    """[(config, path)] of every cache file of one tag (exact tag: <tag>-<16 hex>.npz)."""
    rows = []
    for p in sorted(cache.glob(f"{tag}-*.npz")):
        if not re.fullmatch(re.escape(tag) + r"-[0-9a-f]{16}", p.stem):
            continue
        with np.load(p, allow_pickle=False) as z:
            rows.append((json.loads(str(z["config"])), p))
    return rows


def load_A(p: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(p, allow_pickle=False) as z:
        return z["A"], z["window_ids"].astype(str)


def pick(files: list[tuple[dict, Path]], seed: int, like: dict | None = None, model_state: str | None = None
         ) -> list[Path]:
    """Files with this SHAP seed and nsamples; same windows / background / targets as `like`; optional model."""
    keys = ("window_ids", "n_windows", "background", "target")
    out = []
    for c, p in files:
        if c["shap_seed"] != seed or c["nsamples"] != NSAMPLES:
            continue
        if like is not None and any(c[x] != like[x] for x in keys):
            continue
        if model_state is not None and c["model_state"] != model_state:
            continue
        out.append(p)
    return out


def class_rows(S_ref0, S_ref1, S_mod1, subj, cls) -> tuple[list[dict], dict[str, float]]:
    """Per (subject, class) LCI_indep and ceiling; plus the per-subject LCI_indep over all windows (the check)."""
    rows, per_subject = [], {}
    for s in sorted(set(subj.tolist())):
        m = subj == s
        if m.sum() >= MIN_WINDOWS:
            per_subject[s] = compute_lci(S_ref0[m], S_mod1[m], k=K, omega=OMEGA)["lci"]
        for c in sorted(set(cls[m].tolist())):
            mc = m & (cls == c)
            if mc.sum() < MIN_WINDOWS:
                continue
            r = compute_lci(S_ref0[mc], S_mod1[mc], k=K, omega=OMEGA)
            rows.append({"subject": s, "class_index": int(c), "class_name": CLASS_NAMES[c], "n_windows": int(mc.sum()),
                         "lci_indep": r["lci"], "shap_corr": r["shap_corr"], "jaccard": r["jaccard"],
                         "ceiling": compute_lci(S_ref0[mc], S_ref1[mc], k=K, omega=OMEGA)["lci"]})
    return rows, per_subject


def original_state(k: int) -> str:
    from har.attributions import state_hash
    from har.run_sanity_walking_aid import load_fold_model
    net0, _ = load_fold_model(k, {})
    return state_hash(net0)


def run_fold(k: int, cache: Path, res: Path, out: Path, check_only: bool, machine: str, which: str = "all") -> None:
    t0 = time.perf_counter()
    ex = pd.read_csv(EXPLAIN, dtype={"subject": str})
    labels = labels_of_fold(k, res, which=which)
    if not labels:
        raise SystemExit(f"fold {k}: no held-out CSVs in {res}")
    sh0 = original_state(k)
    missing, refs = [], {}
    for g, split in SPLIT.items():
        e = ex[ex.split == split].drop_duplicates("window_id").set_index("window_id")
        refs[g] = {"files": read_cache(cache, f"har-noise-floor-fold{k}-{g}"), "meta": e}
    todo = []
    for lab in sorted(labels):
        for g in SPLIT:
            files = read_cache(cache, f"gs4-test-fold{k}-{g}-{lab}")
            m1 = pick(files, 1)
            if not m1:
                missing.append(f"fold {k} {g} {lab}")
                continue
            todo.append((lab, g, files))
    print(f"fold {k}: {len(labels)} labels, {len(todo)} (label, group) SHAP pairs cached, {len(missing)} missing",
          flush=True)
    for x in missing:
        print(f"  missing: {x}")
    if check_only:
        return
    if missing:
        raise SystemExit("missing SHAP cache files: run on the machine that scored this fold (paper_study.heldout)")
    rows, worst = [], 0.0
    seg_cache: dict = {}
    for lab, g, files in todo:
        ref_csv = labels[lab]
        ref_csv = ref_csv[ref_csv.group == g].set_index("subject").lci_indep
        best = None
        for p1 in pick(files, 1):                              # normally one; several only if a model was rebuilt
            cfg1 = next(c for c, p in files if p == p1)
            key = (g, cfg1["window_ids"], cfg1["background"], cfg1["target"])
            if key not in seg_cache:
                r0 = pick(refs[g]["files"], 0, like=cfg1, model_state=sh0)
                r1 = pick(refs[g]["files"], 1, like=cfg1, model_state=sh0)
                if len(r0) != 1 or len(r1) != 1:
                    raise SystemExit(f"fold {k} {g}: {len(r0)} / {len(r1)} original SHAP files match {p1.name}")
                A0, ids = load_A(r0[0])
                A1, ids1 = load_A(r1[0])
                assert (ids == ids1).all()
                meta = refs[g]["meta"].loc[ids]
                seg_cache[key] = (aggregate_time_segments(A0), aggregate_time_segments(A1), ids,
                                  meta.subject.to_numpy(str), meta.class_index.to_numpy(int))
            S0, S1, ids, subj, cls = seg_cache[key]
            A, mids = load_A(p1)
            if not (mids == ids).all():
                raise SystemExit(f"{p1.name}: window order differs from the original's SHAP")
            crow, per_subject = class_rows(S0, S1, aggregate_time_segments(A), subj, cls)
            diff = max(abs(per_subject[s] - ref_csv[s]) for s in ref_csv.index)
            if best is None or diff < best[0]:
                best = (diff, crow, p1)
        diff, crow, p1 = best
        if diff > 1e-6:
            raise SystemExit(f"fold {k} {g} {lab}: per-subject LCI differs from the held-out CSV by {diff:.2e}")
        worst = max(worst, diff)
        rows += [{"fold": k, "machine_name": machine, "label": paper_label(lab), "group": g, **r,
                  "shap_file": p1.name} for r in crow]
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"paper-final-test-tinyhar-per-activity{'-enhance' if which == 'enhance' else ''}-fold{k}.csv"
    pd.DataFrame(rows).to_csv(f, index=False, lineterminator="\n")
    print(f"fold {k}: {len(rows)} rows -> {f.name}; check vs held-out per-subject LCI: max |diff| {worst:.2e}; "
          f"{time.perf_counter() - t0:.0f}s", flush=True)


def main() -> None:
    from har import runlog as R
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", required=True)
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--res", default=str(RES), help="folder with the held-out per-subject CSVs")
    ap.add_argument("--out", default=None, help="default = --res")
    ap.add_argument("--machine-name", default=R.machine_name())
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--labels", choices=["all", "paper", "enhance"], default="all",
                    help="paper = paper-final models only; enhance = plain OBC 80 / 90 %% only (cached where the "
                         "enhancement study's held-out test ran: Ansel for folds 0-4)")
    a = ap.parse_args()
    for k in a.folds:
        run_fold(k, Path(a.cache), Path(a.res), Path(a.out or a.res), a.check_only, a.machine_name, a.labels)


if __name__ == "__main__":
    main()
