"""Check the GAN scripts' real discriminator/loss pairing and training entry points."""
import ast
import math
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


MODELS = ["gan_ffn", "gan_cnn"]


def script_criterion(module):
    """Instantiate the loss assignment actually used by the script's CLI."""
    tree = ast.parse(Path(module.__file__).read_text())
    assignments = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "criterion"
                for target in node.targets)
    ]
    assert len(assignments) == 1
    expression = ast.Expression(body=assignments[0].value)
    return eval(compile(expression, module.__file__, "eval"), module.__dict__)


def set_output_logit(discriminator, value):
    """Control the last affine output while preserving its derivative upstream."""
    affine = [layer for layer in discriminator.modules()
              if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d))][-1]
    outputs = []

    def hook(_layer, _inputs, output):
        controlled = output - output.detach() + value
        outputs.append(controlled)
        return controlled

    return affine.register_forward_hook(hook), outputs


@pytest.mark.parametrize("module_name", MODELS)
@pytest.mark.parametrize("logit,target", [(-2.0, 1.0), (2.0, 0.0),
                                         (-50.0, 1.0), (20.0, 0.0)])
def test_discriminator_loss_and_logit_gradient(chapter_module, module_name, logit, target):
    module = chapter_module("Deep_Learning", module_name)
    discriminator = module.Discriminator(1, 28).eval()
    criterion = script_criterion(module)
    handle, outputs = set_output_logit(discriminator, logit)
    try:
        predictions = discriminator(torch.randn(2, 1, 28, 28))
        loss = criterion(predictions, torch.full_like(predictions, target))
        gradient, = torch.autograd.grad(loss, outputs[0])
    finally:
        handle.remove()

    # Independent scalar cross-entropy and derivative, evaluated in float64.
    expected_loss = max(logit, 0.0) - target * logit + math.log1p(math.exp(-abs(logit)))
    sigmoid = 1.0 / (1.0 + math.exp(-logit))
    expected_gradient = (sigmoid - target) / predictions.numel()
    print(f"{module_name}, z={logit:g}, y={target:g}: loss={loss.item():.9g}, "
          f"dL/dz={gradient.flatten()[0].item():.9g}, "
          f"expected=({expected_loss:.9g}, {expected_gradient:.9g})")
    assert predictions.shape == (2, 1)
    assert torch.isfinite(loss) and torch.isfinite(gradient).all()
    torch.testing.assert_close(
        gradient, torch.full_like(gradient, expected_gradient), rtol=1e-5, atol=1e-7)
    assert loss.item() == pytest.approx(expected_loss, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("module_name", MODELS)
def test_generator_receives_saturated_discriminator_gradient(chapter_module, module_name):
    module = chapter_module("Deep_Learning", module_name)
    model = module.GAN(1, 28, 8).eval()
    criterion = script_criterion(module)
    handle, outputs = set_output_logit(model.discriminator, -50.0)
    try:
        generated = model.generator(torch.randn(2, 8))
        predictions = model.discriminator(generated)
        loss = criterion(predictions, torch.ones_like(predictions))
        parameters = tuple(model.generator.parameters())
        actual = torch.autograd.grad(loss, parameters, retain_graph=True)
        # At z=-50, y=1, the float32 mean-BCE derivative is -1 / batch_size.
        expected = torch.autograd.grad(
            outputs[0], parameters,
            grad_outputs=torch.full_like(outputs[0], -1.0 / predictions.numel()))
    finally:
        handle.remove()
    actual = torch.cat([g.flatten() for g in actual])
    expected = torch.cat([g.flatten() for g in expected])
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    assert expected.norm().item() > 0
    ratio = (actual.norm() / expected.norm()).item()
    relative_error = ((actual - expected).norm() / expected.norm()).item()
    print(f"{module_name}, generator gradient: norm ratio={ratio:.9g}, "
          f"relative error={relative_error:.9g}")
    assert relative_error < 1e-4


@pytest.mark.parametrize("module_name", MODELS)
def test_cli_trains_and_generates_with_synthetic_data(chapter_module, monkeypatch, module_name):
    module = chapter_module("Deep_Learning", module_name)
    images = torch.rand(4, 1, 28, 28) * 2 - 1
    dataset = TensorDataset(images, torch.zeros(4))
    plotted = []
    optimizers = []
    adam = torch.optim.Adam

    class ObservedAdam(adam):
        def __init__(self, params, *args, **kwargs):
            params = list(params)
            self.initial_parameters = [p.detach().clone() for p in params]
            self.observed_parameters = params
            self.steps = 0
            super().__init__(params, *args, **kwargs)
            optimizers.append(self)

        def step(self, *args, **kwargs):
            self.steps += 1
            return super().step(*args, **kwargs)

    monkeypatch.setattr(module.dl, "load_mnist_generation_data",
                        lambda batch_size, **kwargs: DataLoader(dataset, batch_size=batch_size))
    monkeypatch.setattr(module.uf, "set_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(module.pf, "plot_generated_images",
                        lambda images, **kwargs: plotted.append(images.detach().clone()))
    monkeypatch.setattr(module.pf, "plot_training_curve", lambda *args, **kwargs: None)
    monkeypatch.setattr(module.optim, "Adam", ObservedAdam)
    monkeypatch.setattr(sys, "argv", [module.__file__, "--num-epochs", "1",
                                      "--batch-size", "2", "--latent-size", "8"])
    result = runpy.run_path(module.__file__, run_name="__main__")
    for name in ["generator_loss_log", "discriminator_loss_log"]:
        assert len(result[name]) == 2
        assert np.isfinite(result[name]).all()
    assert len(optimizers) == 2
    for optimizer in optimizers:
        assert optimizer.steps == 2
        assert any(not torch.equal(before, after)
                   for before, after in zip(optimizer.initial_parameters,
                                             optimizer.observed_parameters))
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in optimizer.observed_parameters)
    assert len(plotted) == 1 and plotted[0].shape == (module.NUM_GEN_IMAGES, 1, 28, 28)
    assert torch.isfinite(plotted[0]).all()
    assert plotted[0].min() >= -1 and plotted[0].max() <= 1
    print(f"{module_name}, CLI: 2 generator steps, 2 discriminator steps; "
          f"generated {tuple(plotted[0].shape)}")
