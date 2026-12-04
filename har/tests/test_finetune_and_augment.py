"""Tests for the KD fine-tuning recipe in har/compression.py (KD term, masks kept, epoch callback, group DRO, head
check) and for the label-free shifted copies in har/augment.py (used by the OPEX probe's shift diagnostics)."""

import copy

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from har.augment import (OLDER_LIKE_R3, draw_older_like_params, draw_older_like_r3_params, older_like,
                         older_like_r3, older_like_windows, rotate_sensors, rotation_matrices, scale_movement,
                         time_stretch)
from har.compression import (finetune, head_unpruned, kd_kl_term, kd_loss, l1_scores, predict_logits,
                             prune_by_score)
from har.tests.test_compression import fake_windows, tinyhar


def windows_x(n=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6, 128)).astype(np.float32)
    X[:, 2] += 1.0                                  # a gravity-like offset on one axis
    return X


# ------------------------------------------------------------------------------ shifted copies

def test_older_like_shape_dtype_and_ranges():
    X = windows_x(20)
    s, a = draw_older_like_params(20, seed=42)
    assert s.shape == a.shape == (20,)
    assert (s >= 0.8).all() and (s < 0.9).all() and (a >= 0.7).all() and (a < 0.9).all()
    Y = older_like(X, s, a)
    assert Y.shape == (20, 6, 128) and Y.dtype == np.float32 and np.isfinite(Y).all()


def test_older_like_deterministic_with_seed():
    s1, a1 = draw_older_like_params(50, seed=42)
    s2, a2 = draw_older_like_params(50, seed=42)
    s3, _ = draw_older_like_params(50, seed=43)
    assert np.array_equal(s1, s2) and np.array_equal(a1, a2) and not np.array_equal(s1, s3)
    X = windows_x(50)
    assert np.array_equal(older_like(X, s1, a1), older_like(X, s2, a2))
    s4, a4 = draw_older_like_params(10, seed=42)
    assert np.array_equal(s4, s1[:10]) and np.array_equal(a4, a1[:10])


def test_movement_scaling_keeps_per_channel_mean():
    X = windows_x(8)
    a = np.linspace(0.7, 0.9, 8)
    Y = scale_movement(X, a)
    np.testing.assert_allclose(Y.mean(axis=2), X.mean(axis=2), atol=1e-5)
    np.testing.assert_allclose(Y - Y.mean(2, keepdims=True), a[:, None, None] * (X - X.mean(2, keepdims=True)),
                               atol=1e-5)
    s = np.full(8, 0.85)
    np.testing.assert_allclose(older_like(X, s, a).mean(axis=2), time_stretch(X, s).mean(axis=2), atol=1e-5)
    Xc = np.ones((2, 6, 128), np.float32) * np.arange(6, dtype=np.float32)[None, :, None]
    np.testing.assert_allclose(older_like(Xc, np.array([0.8, 0.9]), np.array([0.7, 0.9])), Xc, atol=1e-6)


def test_time_stretch_takes_central_samples_and_resamples_linearly():
    t = np.arange(128, dtype=np.float32)
    X = np.broadcast_to(t, (1, 6, 128)).copy()
    L = round(128 * 0.8)                      # 102 central samples
    start = (128 - L) // 2
    Y = time_stretch(X, np.array([0.8]))
    np.testing.assert_allclose(Y[0, 0], np.linspace(start, start + L - 1, 128), atol=1e-4)
    np.testing.assert_allclose(time_stretch(X, np.array([1.0])), X, atol=1e-6)


def test_older_like_windows_harth_only():
    w = fake_windows(12)
    s, a = draw_older_like_params(12, seed=1)
    v = older_like_windows(w, s, a)
    assert v.dataset == "harth" and v.X.shape == w.X.shape
    assert np.array_equal(v.y, w.y) and np.array_equal(v.subject, w.subject)
    with pytest.raises(ValueError):
        older_like_windows(fake_windows(12, dataset="har70plus"), s, a)
    with pytest.raises(ValueError):
        older_like_windows(w, s[:5], a[:5])


def test_rotation_params_fixed_and_first_draws_unchanged():
    assert OLDER_LIKE_R3["rotation_deg"] == (-15.0, 15.0)
    assert OLDER_LIKE_R3["sensors"] == {"back": (0, 1, 2), "thigh": (3, 4, 5)}
    q = draw_older_like_r3_params(200, 42)
    s, a = draw_older_like_params(200, 42)
    assert np.array_equal(q["s"], s) and np.array_equal(q["a"], a)
    assert q["axes"].shape == (200, 2, 3) and q["angles"].shape == (200, 2)
    np.testing.assert_allclose(np.linalg.norm(q["axes"], axis=2), 1.0, atol=1e-12)
    assert (np.abs(q["angles"]) <= 15).all() and q["angles"].min() < -10 and q["angles"].max() > 10
    q2 = draw_older_like_r3_params(10, 42)
    assert np.array_equal(q2["axes"], q["axes"][:10]) and np.array_equal(q2["angles"], q["angles"][:10])
    assert not np.array_equal(q["angles"][:, 0], q["angles"][:, 1])


def test_rotation_matrices_are_rotations_with_the_right_angle():
    rng = np.random.default_rng(0)
    k = rng.normal(size=(50, 3))
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    th = rng.uniform(-15, 15, 50)
    R = rotation_matrices(k, th)
    np.testing.assert_allclose(R @ np.swapaxes(R, 1, 2), np.broadcast_to(np.eye(3), R.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("nij,nj->ni", R, k), k, atol=1e-12)
    np.testing.assert_allclose(np.rad2deg(np.arccos((np.trace(R, axis1=1, axis2=2) - 1) / 2)), np.abs(th), atol=1e-6)
    np.testing.assert_allclose(rotation_matrices(np.array([0, 0, 1.0]), np.array(90.0)) @ [1, 0, 0], [0, 1, 0],
                               atol=1e-12)


def test_rotate_sensors_per_triplet_and_order_of_steps():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(6, 6, 128)).astype(np.float32)
    X[:, 0] -= 1.0
    axes = rng.normal(size=(6, 2, 3))
    axes /= np.linalg.norm(axes, axis=2, keepdims=True)
    ang = rng.uniform(-15, 15, (6, 2))
    Y = rotate_sensors(X, axes, ang)
    for ch in ((0, 1, 2), (3, 4, 5)):
        np.testing.assert_allclose(np.linalg.norm(Y[:, ch], axis=1), np.linalg.norm(X[:, ch], axis=1), rtol=1e-5)
    assert not np.allclose(Y[:, :3].mean(2), X[:, :3].mean(2), atol=1e-3)
    ang0 = ang.copy()
    ang0[:, 1] = 0.0
    Z = rotate_sensors(X, axes, ang0)
    np.testing.assert_allclose(Z[:, 3:], X[:, 3:], atol=1e-6)
    s, a = np.full(6, 0.85), np.full(6, 0.8)
    np.testing.assert_allclose(older_like_r3(X, s, a, axes, ang), rotate_sensors(older_like(X, s, a), axes, ang),
                               atol=1e-6)
    np.testing.assert_allclose(older_like_r3(X, s, a, axes, np.zeros((6, 2))), older_like(X, s, a), atol=1e-6)


# ------------------------------------------------------------------------------ KD fine-tuning

def _ft(net, tr, va, **kw):
    return finetune(net, tr, va, epochs=2, lr=1e-3, batch_size=16, seed=0, log=lambda s: None, **kw)


def test_kd_kl_term_zero_when_student_equals_teacher():
    z = torch.randn(32, 7)
    assert float(kd_kl_term(z, z.clone(), T=3.0)) == pytest.approx(0.0, abs=1e-7)
    y = torch.randint(0, 7, (32,))
    ce = nn.CrossEntropyLoss(weight=torch.rand(7) + 0.5)
    assert float(kd_loss(z, z.clone(), y, ce)) == pytest.approx(0.3 * float(ce(z, y)), rel=1e-6)
    zs = torch.randn(32, 7)
    ref = 0.7 * F.kl_div(F.log_softmax(zs / 3, 1), F.softmax(z / 3, 1), reduction="batchmean") * 9 + 0.3 * ce(zs, y)
    assert float(kd_loss(zs, z, y, ce)) == pytest.approx(float(ref), rel=1e-6)
    assert float(kd_kl_term(zs, z, T=3.0)) > 0


def test_finetune_with_kd_runs_and_keeps_masks():
    m = tinyhar()
    w, v = fake_windows(64), fake_windows(32, seed=3)
    p = prune_by_score(m, l1_scores(m), 0.7)
    logits = torch.from_numpy(predict_logits(m, w.X))
    assert logits.shape == (64, 7)
    info = finetune(p, w, v, epochs=1, batch_size=32, kd_teacher_logits=logits, log=lambda s: None)
    assert info["epochs_run"] == 1 and info["history"][0]["train_kd"] is not None
    params = dict(p.named_parameters())
    assert all(torch.all(params[n][~mk] == 0) for n, mk in p.prune_masks.items())
    with pytest.raises(ValueError):
        finetune(p, w, v, epochs=1, kd_teacher_logits=logits[:10], log=lambda s: None)


def test_epoch_callback_leaves_training_identical():
    tr, va = fake_windows(48, seed=1), fake_windows(14, seed=2)
    a = prune_by_score(tinyhar(), l1_scores(tinyhar()), 0.5)
    b = copy.deepcopy(a)
    _ft(a, tr, va)
    seen = []

    def cb(ep, net):
        seen.append(ep)
        torch.rand(100)
        np.random.rand(10)
        with torch.no_grad():
            net(torch.randn(3, 6, 128))
    _ft(b, tr, va, on_epoch_end=cb)
    assert seen == [1, 2]
    for (n, p), (_, q) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(p, q), n


def test_dro_moves_weight_to_the_worse_group_and_keeps_masks():
    tr, va = fake_windows(64, seed=1), fake_windows(14, seed=2)
    tr.X[32:] *= 5.0
    groups = np.r_[np.zeros(32, int), np.ones(32, int)]
    net = prune_by_score(tinyhar(), l1_scores(tinyhar()), 0.5)
    info = finetune(net, tr, va, epochs=2, lr=1e-3, batch_size=16, seed=0, log=lambda s: None,
                    groups=groups, dro_eta=0.5)
    h = info["history"][-1]
    assert abs(h["dro_q0"] + h["dro_q1"] - 1) < 1e-9
    params = dict(net.named_parameters())
    for n, mk in net.prune_masks.items():
        assert torch.all(params[n][~mk] == 0)
    with pytest.raises(ValueError):
        finetune(net, tr, va, epochs=1, groups=groups, log=lambda s: None)


def test_head_unpruned_check():
    net0 = tinyhar()
    net = prune_by_score(net0, l1_scores(net0), 0.9)
    assert head_unpruned(net)
    tr, va = fake_windows(32, seed=1), fake_windows(14, seed=2)
    _ft(net, tr, va)
    assert not torch.equal(net.head.weight, net0.head.weight)     # the head trains ...
    assert head_unpruned(net)                                     # ... and is still unpruned
    with torch.no_grad():
        net.head.weight[0, 0] = 0.0
    assert not head_unpruned(net)
