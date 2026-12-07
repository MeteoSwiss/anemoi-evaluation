"""The fixture forecaster of the downscaled-forecast tests, built the same way in the worker and in the test."""

import _multi_dataset as fixture
import torch

NAMES = ("era5",)


def make_runner(checkpoint, noise=0.0):
    """The fixture runner over `checkpoint`; its model adds `noise` times a draw of the global RNG."""
    runner = fixture.make_runner(checkpoint, NAMES)
    if noise:
        predict_step = runner.predict_step

        def noisy(*args, **kwargs):
            outputs = predict_step(*args, **kwargs)
            return {name: y + noise * torch.randn(y.shape) for name, y in outputs.items()}

        runner.predict_step = noisy
    return runner


def forecaster(checkpoint, noise=0.0, fail=None, **kwargs):
    """The worker's source: an `InferenceForecastSource` over the fixture runner; `fail` raises it at construction."""
    import anemoi.inference.runners as runners

    from anemoi.evaluation.sources.anemoi_inference import InferenceForecastSource

    if fail:
        raise ValueError(fail)
    runners.create_runner = lambda config: make_runner(checkpoint, noise)
    return InferenceForecastSource(checkpoint=checkpoint, device="cpu", **kwargs)
