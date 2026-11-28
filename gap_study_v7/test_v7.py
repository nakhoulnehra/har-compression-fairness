"""python -m pytest gap_study_v7/test_v7.py -q"""

import copy

import numpy as np
import torch

import gap_study_v7.actquant as AQ
from gap_study_v7.timeres import k_for
from har.attributions import state_hash
from har.models import TinyHAR


def _net():
    torch.manual_seed(0)
    return TinyHAR(filters=8).eval()


def test_identity_until_calibrated_and_minmax_8bit_close():
    net, X = _net(), torch.randn(16, 6, 128)
    q = AQ.attach(net, 8)
    assert torch.allclose(q(X), net(X))
    q, _ = AQ.build("minmax", net, net, 8, X)
    assert (q(X) - net(X)).abs().max() < 0.05 * net(X).abs().max()
    q4, _ = AQ.build("minmax", net, net, 2, X)
    assert not torch.allclose(q4(X), net(X), atol=1e-4)


def test_deepcopy_keeps_quantizers_and_ranges_in_state():
    net, X = _net(), torch.randn(16, 6, 128)
    a, _ = AQ.build("minmax", net, net, 4, X)
    b, _ = AQ.build("mse", net, net, 4, X)
    c = copy.deepcopy(a)
    assert torch.equal(c(X), a(X))
    AQ.aq_of(c)["fus"].hi.fill_(1e-3)                 # changing the copy must not touch the original
    assert not torch.equal(c(X), a(X))
    assert any(k.endswith("aq.fus.hi") for k in a.state_dict())
    assert state_hash(a) != state_hash(b) or AQ.aq_of(a)["fus"].hi == AQ.aq_of(b)["fus"].hi


def test_ste_gradient_flows_to_input():
    net, X = _net(), torch.randn(4, 6, 128)
    q, _ = AQ.build("kl", net, net, 4, X)
    x = X.clone().requires_grad_(True)
    q(x)[:, 0].sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_k_scales_with_resolution():
    assert [k_for(s) for s in (16, 8, 4, 2, 1)] == [10, 20, 40, 80, 160]


def test_aggregate_16_is_the_48_feature_definition():
    from lci.metric import aggregate_time_segments
    A = np.random.default_rng(0).normal(size=(3, 6, 128))
    assert aggregate_time_segments(A, 16).shape == (3, 48)
    assert np.allclose(aggregate_time_segments(A, 1), A.reshape(3, -1))
