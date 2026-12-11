"""Loss/gradient consistency and the other callers of the same losses."""
import numpy as np
import pytest
import torch
from conftest import central_gradient


@pytest.mark.parametrize("magnitude", [0.3, 50.0])
@pytest.mark.parametrize("kind", ["binary", "multiclass"])
def test_objective_matches_finite_difference(chapter_module, kind, magnitude):
    x = np.array([[-1.0], [1.0]])
    if kind == "binary":
        module = chapter_module("Supervised_Learning", "binomial_logistic_regression")
        model = module.BinomialLogisticRegression()
        y = np.array([1, 0])
        parameters = np.array([magnitude, 0.0])
        objective = lambda p: model._compute_loss_and_gradients(p, x, y)
    else:
        module = chapter_module("Supervised_Learning", "multinomial_logistic_regression")
        model = module.MultinomialLogisticRegression()
        model._init_parameters(1, 2)
        y = np.array([0, 1])
        parameters = np.array([magnitude, -magnitude, 0.0, 0.0])
        objective = lambda p: model._compute_loss_and_gradients(p, x, y, np.eye(2)[y])
    loss, analytic = objective(parameters)
    numeric = central_gradient(lambda p: objective(p)[0], parameters)
    print(f"{kind}, weight={magnitude}: loss={loss:.9f}, analytic={analytic}, numeric={numeric}")
    np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("kind", ["binary", "multiclass"])
def test_gd_log_matches_unclipped_loss(chapter_module, kind):
    x = np.zeros((3, 1))
    y = np.array([0, 0, 1])
    if kind == "binary":
        module = chapter_module("Supervised_Learning", "binomial_logistic_regression")
        model = module.BinomialLogisticRegression(num_iterations=1, learning_rate=1000.0)
        model.train_gd(x, y)
        logits = model._compute_logits(x, model.weights, model.bias)
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            torch.tensor(logits), torch.tensor(y, dtype=torch.float64)).item()
    else:
        module = chapter_module("Supervised_Learning", "multinomial_logistic_regression")
        model = module.MultinomialLogisticRegression(num_iterations=1, learning_rate=1000.0)
        model.train_gd(x, y)
        logits = model._compute_logits(x, model.weights, model.biases)
        expected = torch.nn.functional.cross_entropy(torch.tensor(logits), torch.tensor(y)).item()
    print(f"{kind}: GD logged={model.loss_log[-1]:.9f}, reference={expected:.9f}")
    assert model.loss_log[-1] == pytest.approx(expected)


@pytest.mark.parametrize("kind", ["binary", "multiclass"])
def test_boosting_loss_does_not_cap_large_errors(chapter_module, kind):
    if kind == "binary":
        cls = chapter_module("Supervised_Learning", "gradient_boosting_binary").GradientBoostingBinary
        loss = cls._compute_loss(np.array([0, 1]), np.array([100.0, -100.0]))
    else:
        cls = chapter_module("Supervised_Learning", "gradient_boosting_multiclass").GradientBoostingMulticlass
        loss = cls._compute_loss(np.array([1, 0]), np.array([[100.0, 0.0], [0.0, 100.0]]))
    assert loss == pytest.approx(100.0)


@pytest.mark.parametrize("kind", ["binary", "multiclass"])
def test_feedforward_log_matches_unclipped_loss(chapter_module, kind):
    x = np.array([[-1.0], [0.0], [1.0]])
    y = np.array([0, 0, 1])
    if kind == "binary":
        cls = chapter_module("Supervised_Learning", "feedforward_network_binary").FeedforwardBinary
        model = cls(num_epochs=1, learning_rate=1000.0)
        model.train(x, y)
        logits = model.hidden_acts @ model.output_weights + model.output_biases
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            torch.tensor(logits.ravel()), torch.tensor(y, dtype=torch.float64)).item()
    else:
        cls = chapter_module("Supervised_Learning", "feedforward_network_multiclass").FeedforwardMulticlass
        model = cls(num_epochs=1, learning_rate=1000.0)
        model.train(x, y)
        logits = model.hidden2_acts @ model.output_weights + model.output_biases
        expected = torch.nn.functional.cross_entropy(torch.tensor(logits), torch.tensor(y)).item()
    assert model.loss_log[-1] == pytest.approx(expected)


@pytest.mark.parametrize("kind", ["binary", "multiclass"])
def test_bfgs_still_trains_on_small_data(chapter_module, kind):
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    if kind == "binary":
        cls = chapter_module("Supervised_Learning", "binomial_logistic_regression").BinomialLogisticRegression
    else:
        cls = chapter_module("Supervised_Learning", "multinomial_logistic_regression").MultinomialLogisticRegression
    model = cls(num_iterations=100)
    model.train_bfgs(x, y)
    np.testing.assert_array_equal(model.predict(x), y)
    assert np.isfinite(model.loss_log).all()
    assert model.loss_log[-1] < 1e-3
