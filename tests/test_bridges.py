import pytest
import torch

from bridgebench.bridges import (GELUBridge, GLUBridge, LinearBridge, OrthogonalBridge,
                                calibrated_bridges, fit_ridge, parameter_count, weight_svd_bridges)
from bridgebench.training import fold_normalization, train_bridge


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(123)
    torch.set_num_threads(2)


@pytest.mark.parametrize("cls", [GELUBridge, GLUBridge])
def test_shape_and_gradient(cls):
    model = cls(7, 13, 9)
    x = torch.randn(3, 5, 7, requires_grad=True)
    output = model(x)
    assert output.shape == (3, 5, 13)
    output.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None for p in model.parameters())


def test_glu_uses_sigmoid_gate():
    model = GLUBridge(4, 6, 3)
    x = torch.randn(5, 4)
    value, gate = model.input(x).chunk(2, -1)
    torch.testing.assert_close(model(x), model.output(value*gate.sigmoid()))


def test_full_rank_svd_recovers_teacher_and_monotonic_error():
    w, b, x = torch.randn(13, 7), torch.randn(13), torch.randn(100, 7)
    models = weight_svd_bridges(w, b, [1, 3, 7])
    target = x @ w.T+b
    errors = [(m(x)-target).square().sum().item() for m in models.values()]
    assert errors[0] > errors[1] > errors[2]
    torch.testing.assert_close(models[7](x), target, atol=1e-5, rtol=1e-5)
    for rank, model in models.items():
        assert parameter_count(model) == rank*(7+13+1)+13
        assert model.orthogonality_error() < 1e-5
        assert not any(p.requires_grad for p in model.parameters())


def test_calibrated_solution_beats_weight_svd_on_anisotropic_training_inputs():
    x = torch.randn(200, 7)*torch.tensor([10., 4., 2., 1., .2, .1, .01])+3
    w, b = torch.randn(13, 7), torch.randn(13)
    calibrated, info = calibrated_bridges(w, b, x, [2, 7])
    ordinary = weight_svd_bridges(w, b, [2])[2]
    target = x @ w.T+b
    assert ((calibrated[2](x)-target)**2).mean() <= ((ordinary(x)-target)**2).mean()
    torch.testing.assert_close(calibrated[7](x), target, atol=1e-3, rtol=1e-3)
    assert calibrated[2].orthogonality_error() < 1e-5
    assert info["covariance_supported_rank"] == 7


def test_ridge_recovers_known_affine_map():
    x, w, b = torch.randn(100, 7), torch.randn(13, 7), torch.randn(13)
    fitted = fit_ridge(x, x @ w.T+b, 1e-7)
    torch.testing.assert_close(fitted(x), x @ w.T+b, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("factory", [lambda: LinearBridge(7, 13), lambda: GELUBridge(7, 13, 9), lambda: GLUBridge(7, 13, 9)])
def test_normalization_fold_is_exact(factory):
    model, x = factory(), torch.randn(4, 7)
    mx, my, sx, sy = torch.randn(7), torch.randn(13), torch.tensor(2.3), torch.tensor(.7)
    expected = model((x-mx)/sx)*sy+my
    folded = fold_normalization(model, mx, sx, my, sy)
    torch.testing.assert_close(folded(x), expected)
    assert parameter_count(model) == parameter_count(folded)


def test_bridge_training_learns_and_uses_best_validation_checkpoint():
    x, w, b = torch.randn(90, 4), torch.randn(6, 4), torch.randn(6)
    y = x @ w.T+b
    cfg = {"epochs": 100, "weight_decay": 0., "batch_size": 30, "patience": 15}
    model, record = train_bridge(lambda: LinearBridge(4, 6), x[:60], y[:60], x[60:75], y[60:75], 11, .05, cfg)
    assert ((model(x[75:])-y[75:])**2).mean() < 0.01
    assert record["best_epoch"] == min(record["history"], key=lambda h: h["validation_normalized_mse"])["epoch"]


def test_exact_nonlinear_realizations():
    d, o = 4, 6
    x, w, b, eye = torch.randn(20, d), torch.randn(o, d), torch.randn(o), torch.eye(d)
    g, l = GELUBridge(d, o, 2*d), GLUBridge(d, o, d)
    with torch.no_grad():
        g.layers[0].weight.copy_(torch.cat([eye, -eye])); g.layers[0].bias.zero_()
        g.layers[-1].weight.copy_(torch.cat([w, -w], dim=1)); g.layers[-1].bias.copy_(b)
        l.input.weight.zero_(); l.input.weight[:d].copy_(eye); l.input.bias.zero_()
        l.output.weight.copy_(2*w); l.output.bias.copy_(b)
    for model in [g, l]:
        torch.testing.assert_close(model(x), x @ w.T+b, atol=1e-5, rtol=1e-5)
