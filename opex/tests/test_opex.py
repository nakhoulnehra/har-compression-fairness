"""python -m pytest opex/tests -q

Checks of the OPEX runners: stage parsing, that every held-out label is produced by a validation block, that the
pipeline and its ablation builders keep the layer budget exactly, bounds, dependency markers, checkpoint round trips
and the per-activity LCI rows. Uses fold 0's frozen TinyHAR (real weights) and random calibration windows; no data
loading.
"""

import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import opex.run_heldout as H
import opex.run_validation as PS
from opex import prune as PR
from opex import scoring as S


@pytest.fixture(scope="module")
def ctx():
    from har.run_baseline_gap import load_fold_model
    try:
        net0, _ = load_fold_model(0, {})
    except FileNotFoundError:
        pytest.skip("fold-0 TinyHAR checkpoint not on this machine")
    torch.manual_seed(0)
    return SimpleNamespace(net0=net0.eval(), X=torch.randn(48, 6, 128))


def _same(a, b) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[n], sb[n]) for n in sa)


def test_blocks_parse_and_cover_every_stage():
    for name, stages in PS.BLOCKS.items():
        rows = PS.plan(stages)
        ids = [PS.run_id(r) for r in rows]
        assert len(ids) == len(set(ids)), name
    with pytest.raises(ValueError):
        PS.plan(["pipe:Pnope:0.8:0"])
    with pytest.raises(ValueError):
        PS.plan(["ext:park_kd_9a:0.8:0"])
    pipe = {PS.run_id(r) for r in PS.plan(PS.BLOCKS["pipeline"])}
    assert {f"P-{p}pct-seed{s}" for p in (50, 70, 80, 90) for s in (0, 1, 2)} <= pipe


def test_every_heldout_label_is_built_on_validation():
    made = set()
    for stages in PS.BLOCKS.values():
        for r in PS.plan(stages):
            rid = PS.run_id(r)
            made.add(rid)
            if r["stage"] == "pipe" and PS.VARIANTS[r["method"]]["bounds"]:
                made |= {rid.replace("P-", "P-ub-", 1), rid.replace("P-", "P-lb-", 1)}
    for s, ids in H.SETS.items():
        assert len(ids) == len(set(ids)), s
        missing = [i for i in ids if i not in made]
        assert not missing, (s, missing)
    assert len(H.SETS["A"]) == 5 * 8 and len(H.SETS["B"]) == 6 + 8 + 2
    assert H.labels_for(["A"], r"^P-80")["A"] == ["P-80pct-seed0", "P-80pct-seed1", "P-80pct-seed2"]


def test_pipeline_keeps_budget_and_plainobc_differs(ctx):
    for level, alloc in ((0.8, "a3"), (0.9, "a0")):
        net, keep = PS.build_candidate(ctx, PS.VARIANTS["P"], level, alloc, ctx.X)
        PS.check(net, "P", keep)
        assert keep == PR.alloc_keep_counts(ctx.net0, level, alloc)
    a, keep = PS.build_candidate(ctx, PS.VARIANTS["P"], 0.8, "a3", ctx.X)
    b, _ = PS.build_candidate(ctx, PS.VARIANTS["P"], 0.8, "a3", ctx.X)
    assert _same(a, b)                                       # deterministic
    plain, keep = PS.build_candidate(ctx, PS.VARIANTS["P-plainobc"], 0.8, "a3", ctx.X)
    PS.check(plain, "P-plainobc", keep)
    assert not _same(a, plain)


def test_ablation_builders_keep_budget_and_differ(ctx):
    nets = {}
    for v in ("P", "P-norefit", "P-l1mask"):
        nets[v], keep = PS.build_candidate(ctx, PS.VARIANTS[v], 0.8, "a3", ctx.X)
        PS.check(nets[v], v, keep)
    assert not _same(nets["P"], nets["P-norefit"])
    assert not _same(nets["P"], nets["P-l1mask"])
    with torch.no_grad():
        assert all(torch.isfinite(n(ctx.X)).all() for n in nets.values())
    with pytest.raises(RuntimeError, match="infeasible"):     # a budget the level cannot hold is skipped, not built
        for al in PS.ALLOCS:
            PR.alloc_keep_counts(ctx.net0, 0.2, al)


def test_baselines_keep_uniform_counts(ctx):
    uni = PR.uniform_keep_counts(ctx.net0, 0.8)
    for m in ("l1_fullrecon", "wanda_fullrecon", "obc_fullrecon", "sparsegpt_fullrecon"):
        net = PR.build_baseline(m, ctx.net0, 0.8, ctx.X)
        assert {t: int(mk.sum()) for t, mk in net.prune_masks.items()} == uni, m
    lamp = PR.build_baseline("lamp_recon", ctx.net0, 0.8, ctx.X)
    assert sum(int(mk.sum()) for mk in lamp.prune_masks.values()) == sum(uni.values())


def test_cal_set_sizes():
    X = torch.randn(100, 6, 128)
    fake = SimpleNamespace()
    orig = S.calibration
    try:
        S.calibration = lambda c, s, n, smoke: X
        assert len(PS.cal_set(fake, PS.VARIANTS["P"], 0, False)) == 200
        assert len(PS.cal_set(fake, PS.VARIANTS["P-noblend"], 0, False)) == 100
        assert len(PS.cal_set(fake, PS.VARIANTS["P-n64"], 0, False)) == 128
        a = PS.cal_set(fake, PS.VARIANTS["P-n64"], 1, False)
        assert torch.equal(a, PS.cal_set(fake, PS.VARIANTS["P-n64"], 1, False))
    finally:
        S.calibration = orig


def test_bounds_ties_and_order():
    d = pd.DataFrame({"alloc": ["a0", "a1", "a2", "a3"], "lci_indep": [0.80, 0.90, 0.90, 0.70]})
    assert PS.bounds_from(d) == ("a1", "a3")
    d = pd.DataFrame({"alloc": ["a5", "a2"], "lci_indep": [0.8, 0.8]})
    assert PS.bounds_from(d) == ("a2", "a2")


def test_markers_and_wait(tmp_path):
    mk = PS.marker_path(tmp_path, 0, "m", "P-80pct-seed0")
    with pytest.raises(FileNotFoundError):
        PS.wait_for(mk, 0, "x")
    PS.write_marker(mk, {"ub": "a1"})
    PS.wait_for(mk, 0, "x")
    assert not list(mk.parent.glob("*.tmp"))


def test_save_ckpt_roundtrip(ctx, tmp_path):
    net, _ = PS.build_candidate(ctx, PS.VARIANTS["P-uniform"], 0.9, "a0", ctx.X)
    p = tmp_path / "x.pt"
    PS.save_ckpt(net, p, "r", 0)
    back = S.load_ckpt(SimpleNamespace(net0=ctx.net0, dev="cpu"), p)
    assert _same(net, back) and set(back.prune_masks) == set(net.prune_masks)
    assert not list(tmp_path.glob("*.tmp"))


def test_heldout_ckpt_names_match_validation(tmp_path):
    rid = PS.run_id({"method": "P-ub", "level": 0.8, "seed": 0})
    assert H.ckpt_path(tmp_path, 3, "m", rid).name == "fold3-m-P-ub-80pct-seed0.pt"
    assert all(re.fullmatch(r"[A-Za-z0-9_\-]+-\d+pct-seed\d", i) for ids in H.SETS.values() for i in ids)


def test_per_activity_rows_match_subject_lci():
    from lci.metric import compute_lci
    import opex.per_activity as PA
    rng = np.random.default_rng(0)
    S0, S1 = rng.normal(size=(40, 48)), rng.normal(size=(40, 48))
    Sm = S0 + 0.5 * rng.normal(size=(40, 48))
    subj = np.array(["a"] * 20 + ["b"] * 20)
    cls = np.array(([0] * 10 + [4] * 8 + [6] * 2) * 2)
    rows, per_subject = PA.class_rows(S0, S1, Sm, subj, cls)
    assert per_subject["a"] == compute_lci(S0[:20], Sm[:20], k=10, omega=0.5)["lci"]
    assert {(r["subject"], r["class_name"]) for r in rows} == {(s, c) for s in "ab" for c in ("walking", "standing")}
    r = next(r for r in rows if r["subject"] == "b" and r["class_index"] == 4)
    m = (subj == "b") & (cls == 4)
    assert r["n_windows"] == 8 and r["lci_indep"] == compute_lci(S0[m], Sm[m], k=10, omega=0.5)["lci"]
    assert PA.paper_label("ENH_P80_s2") == "P-plainobc-80pct-seed2" and PA.paper_label("ENH_P90") == \
        "P-plainobc-90pct-seed0" and PA.paper_label("P-80pct-seed1") == "P-80pct-seed1"
