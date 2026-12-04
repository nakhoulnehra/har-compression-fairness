"""Tests for har/pruning.py: calibration pick, keep scores, LAMP budgets and water-filling, ridge refit,
layer-wise reconstruction and budgeted iterative pruning."""

import numpy as np
import pytest
import torch

from har.compression import l1_scores, prune_by_score, size_record
from har.pruning import (bounded_budget, budget_bounds, calibration_pick, default_groups, iterative_prune_budget,
                         lamp_keep_counts, layerwise_reconstruct, masked_keep_scores, refit_modules,
                         ridge_refit_rows, uniform_keep_counts, unreconstructed_tensors, water_fill)
from har.tests.test_compression import tinyhar


def X_(n=16, seed=0):
    return torch.randn(n, 6, 128, generator=torch.Generator().manual_seed(seed))


def test_default_groups_and_calibration_pick():
    subj = np.array(["S2", "S1", "S2", "S1", "S3"])
    assert default_groups(subj).tolist() == subj.tolist()
    assert default_groups(subj, ["a", "a", "b", "b", "b"]).tolist() == ["a", "a", "b", "b", "b"]
    with pytest.raises(ValueError):
        default_groups(subj, ["a"])
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    g = np.array([f"S{i}" for i in rng.integers(0, 4, 300)])
    pick = calibration_pick(y, g, 5, 46)
    assert len(set(pick.tolist())) == len(pick)
    for gg in set(g.tolist()):
        for c in range(3):
            n_cell = int(((g == gg) & (y == c)).sum())
            assert int(((g[pick] == gg) & (y[pick] == c)).sum()) == min(5, n_cell)
    assert np.array_equal(pick, calibration_pick(y, g, 5, 46))


def test_masked_keep_scores_pruned_get_minus_one_and_beta0_ranks_like_l1():
    net = prune_by_score(tinyhar(), l1_scores(tinyhar()), 0.5)
    sc = masked_keep_scores(net, None, 0.0)
    w = l1_scores(net)
    for n, mk in net.prune_masks.items():
        assert torch.all(sc[n][~mk] == -1)
        assert torch.equal(torch.argsort(sc[n][mk]), torch.argsort(w[n][mk]))


def test_water_fill_sum_bounds_and_proportional():
    lo, hi = {"a": 0, "b": 0, "c": 0}, {"a": 100, "b": 100, "c": 100}
    k = water_fill({"a": 0.5, "b": 0.3, "c": 0.2}, 100, lo, hi)
    assert k == {"a": 50, "b": 30, "c": 20}
    k = water_fill({"a": 0.9, "b": 0.05, "c": 0.05}, 120, {"a": 0, "b": 10, "c": 0}, {"a": 60, "b": 100, "c": 100})
    assert sum(k.values()) == 120 and k["a"] == 60 and k["b"] >= 10 and k["b"] == k["c"] == 30
    with pytest.raises(ValueError):
        water_fill({"a": 1.0}, 5, {"a": 10}, {"a": 20})


def test_unreconstructed_tensors_are_lstm_and_attention_projections():
    net = tinyhar()
    names = unreconstructed_tensors(net, X_(4))
    assert any("lstm.weight_ih" in n for n in names) and any("lstm.weight_hh" in n for n in names)
    assert any(n.endswith("in_proj_weight") for n in names) and any(n.endswith("out_proj.weight") for n in names)
    assert not any("convs" in n or "fusion" in n or "linear1" in n for n in names)


@pytest.mark.parametrize("level", [0.8, 0.95])
def test_lamp_budget_keeps_total_floor_and_protection(level):
    net = tinyhar()
    protect = unreconstructed_tensors(net, X_(4))
    uni = uniform_keep_counts(net, level)
    total = sum(uni.values())
    cnt = lamp_keep_counts(net, total)
    assert sum(cnt.values()) == total and min(cnt.values()) >= 1
    params = dict(net.named_parameters())
    keep = bounded_budget(net, level, protect, "lamp")
    assert sum(keep.values()) == total
    for n in uni:
        assert keep[n] >= params[n].shape[0] and keep[n] >= int(np.ceil(0.02 * params[n].numel() - 1e-9))
        assert keep[n] <= params[n].numel()
        if n in protect:
            assert keep[n] >= uni[n]
    lo, _, _ = budget_bounds(net, level, protect)
    assert all(lo[n] >= uni[n] for n in protect)


def test_ridge_rows_match_lstsq_on_support():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(200, 5, generator=g, dtype=torch.float64)
    W = torch.randn(3, 5, generator=g, dtype=torch.float64)
    Y = X @ W.T + 0.5
    keep = torch.tensor([[1, 1, 0, 1, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=torch.bool)
    X1 = torch.cat([X, torch.ones(200, 1, dtype=X.dtype)], 1)
    sol = ridge_refit_rows(X1.T @ X1, X1.T @ Y, keep, True, damp=0.0)
    for i in range(3):
        S = torch.cat([torch.nonzero(keep[i]).flatten(), torch.tensor([5])])
        ref = torch.linalg.lstsq(X1[:, S], Y[:, i:i + 1]).solution.squeeze(1)
        torch.testing.assert_close(sol[i, S], ref, rtol=1e-6, atol=1e-8)
        assert torch.all(sol[i, [j for j in range(5) if not keep[i, j]]] == 0)
    torch.testing.assert_close(sol[1, :5], W[1], rtol=1e-6, atol=1e-8)        # dense row recovered


def test_refit_modules_tinyhar():
    names = refit_modules(tinyhar(), X_(2))
    convs = [n for n in names if "convs" in n]
    assert len(convs) == 4
    assert any(n.endswith("linear1") for n in names) and any(n.endswith("linear2") for n in names)
    assert any("fusion" in n for n in names) and any(n.endswith("attn_score") for n in names)
    assert not any("out_proj" in n for n in names) and not any(n.endswith("head") for n in names)


def test_reconstruction_keeps_masks_and_reduces_error():
    net0 = tinyhar()
    X = X_(40)
    net = prune_by_score(net0, l1_scores(net0), 0.7)
    nnz = size_record(net)["n_nonzero"]
    log = layerwise_reconstruct(net, net0, X, damp=0.01, batch_size=16)
    assert size_record(net)["n_nonzero"] == nnz
    params = dict(net.named_parameters())
    for n, mk in net.prune_masks.items():
        assert torch.all(params[n][~mk] == 0)
    assert len(log["refit"]) == 8
    assert all(r["rel_error_after"] <= r["rel_error_before"] + 1e-9 for r in log["refit"])
    assert any("lstm" in n for n in log["not_refit"]) and any("in_proj" in n for n in log["not_refit"])
    assert torch.equal(net.head.weight, net0.head.weight)


def test_reconstruction_of_unpruned_model_changes_little():
    net0 = tinyhar()
    X = X_(40)
    net = prune_by_score(net0, l1_scores(net0), 0.0)
    layerwise_reconstruct(net, net0, X, damp=1e-8, batch_size=16)
    with torch.no_grad():
        torch.testing.assert_close(net(X), net0(X), rtol=1e-3, atol=1e-3)


def test_budgeted_iterative_prune_exact_budget_rows_and_total():
    net = tinyhar()
    level = 0.9
    protect = unreconstructed_tensors(net, X_(4))
    keep = bounded_budget(net, level, protect, "lamp")
    X = X_(24)
    pruned, rows = iterative_prune_budget(net, keep, K=2, beta=0.0, importance_fn=None,
                                          recon_fn=lambda m: layerwise_reconstruct(m, net, X), log=lambda s: None)
    l1 = prune_by_score(net, l1_scores(net), level)
    assert size_record(pruned)["n_nonzero"] == size_record(l1)["n_nonzero"]
    for n, mk in pruned.prune_masks.items():
        assert int(mk.sum()) == keep[n]
        assert bool(mk.reshape(mk.shape[0], -1).any(1).all()), f"{n}: an output row lost every weight"
    params = dict(pruned.named_parameters())
    for n, mk in pruned.prune_masks.items():
        assert torch.all(params[n][~mk] == 0)
    assert len(rows) == 2 and rows[0]["n_nonzero"] > rows[1]["n_nonzero"]


def test_iterative_k1_no_recon_uniform_equals_l1():
    net0 = tinyhar()
    net, _ = iterative_prune_budget(net0, uniform_keep_counts(net0, 0.5), K=1, beta=0.0, importance_fn=None,
                                    recon_fn=None, log=lambda s: None)
    one = prune_by_score(net0, l1_scores(net0), 0.5)
    for n in one.prune_masks:
        assert int(net.prune_masks[n].sum()) == int(one.prune_masks[n].sum())
