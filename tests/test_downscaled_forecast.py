"""A temporal downscaler after a forecaster that runs in a worker process.

The forecaster is the fixture's runner, built in the worker by `_chain_worker` (the launcher puts this directory on
the worker's path), with `noise` so that its states change from step to step and its members differ. The downscaler is
the fixture downscaler of `test_temporal_downscaler` (a window of 18 h), whose model interpolates its bounds linearly.
"""

import datetime
import functools
import os
from pathlib import Path

import _chain_worker
import _multi_dataset as fixture
import pytest
import torch
from pydantic import ValidationError
from test_temporal_downscaler import downscaler_patch
from test_temporal_downscaler import interpolating_model

from anemoi.evaluation import config as config_module
from anemoi.evaluation import evaluate as evaluate_module
from anemoi.evaluation.config import load_config
from anemoi.evaluation.evaluate import build
from anemoi.evaluation.sources.anemoi_inference import InferenceForecastSource
from anemoi.evaluation.sources.anemoi_inference import member_seed
from anemoi.evaluation.sources.downscaled_forecast import DownscaledForecastSource
from anemoi.evaluation.sources.forecast_worker import WorkerError

HOUR = datetime.timedelta(hours=1)
WINDOW = 18 * HOUR
LEAD = 2 * WINDOW
T0 = datetime.datetime(2020, 1, 2)
CPU = torch.device("cpu")
FACTORY = "_chain_worker:forecaster"
VARIABLES = ["2t", "msl", "tp"]


def launcher():
    """A launcher that puts this directory on the worker's path."""
    paths = [str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]
    return ["env", "PYTHONPATH=" + os.pathsep.join(path for path in paths if path)]


def patch_downscaler(monkeypatch, noise=0.0):
    """Make this process build the fixture downscaler runner, its prognostics and forcings read separately."""
    import anemoi.inference.runners as runners
    from anemoi.inference.inputs.empty import EmptyInput
    from anemoi.inference.runners.temporal_downscaler import TemporalDownscalerMultiOutRunner
    from anemoi.inference.variables import Variables

    input_class = fixture._fixture_input_class()

    def create_runner(config):
        runner = TemporalDownscalerMultiOutRunner(config)
        metadata = runner.checkpoint.multi_dataset_metadata["era5"]
        dataset, variables = fixture.FixtureDataset("era5"), Variables(metadata)
        constants = metadata.select_variables(include=["constant"], exclude=["computed"])
        prognostic = variables.retrieved_prognostic_variables()
        others = [v for v in metadata.variable_to_input_tensor_index if v not in constants and v not in prognostic]
        runner.prognostics_inputs["era5"] = input_class(runner, dataset, metadata, prognostic)
        runner.constant_forcings_inputs["era5"] = input_class(runner, dataset, metadata, constants)
        runner.dynamic_forcings_inputs["era5"] = (
            input_class(runner, dataset, metadata, others) if others else EmptyInput(runner, metadata)
        )
        runner.boundary_forcings_inputs["era5"] = EmptyInput(runner, metadata)
        runner.predict_step = interpolating_model(runner, noise)
        return runner

    monkeypatch.setattr(runners, "create_runner", create_runner)


def checkpoints(tmp_path, targets=(1, 2, 3), forecaster_patch=None):
    """The forecaster's and the downscaler's fixture checkpoints."""
    forecaster = fixture.save_checkpoint(tmp_path / "f.ckpt", ("era5",), patch=forecaster_patch)
    downscaler = fixture.save_checkpoint(tmp_path / "d.ckpt", ("era5",), patch=downscaler_patch(targets))
    return str(forecaster), str(downscaler)


def chain(monkeypatch, tmp_path, targets=(1, 2, 3), at_boundary=("tp",), members=1, downscaler_noise=0.0, **options):
    """A downscaled forecast over the fixture checkpoints; `options` go to the forecaster."""
    forecaster, downscaler = checkpoints(tmp_path, targets, options.pop("forecaster_patch", None))
    patch_downscaler(monkeypatch, downscaler_noise)
    return DownscaledForecastSource(
        forecaster={"checkpoint": forecaster, "launcher": launcher(), "noise": 1.0, **options},
        temporal_downscaler={"checkpoint": downscaler, "device": "cpu"},
        downscaled_at_boundary=list(at_boundary),
        members=members,
        worker_factory=FACTORY,
    )


def forecaster_states(monkeypatch, tmp_path, variables, members=1):
    """The forecaster's states up to `LEAD` by lead time, computed in this process."""
    import anemoi.inference.runners as runners

    checkpoint = str(tmp_path / "f.ckpt")
    monkeypatch.setattr(runners, "create_runner", lambda config: _chain_worker.make_runner(checkpoint, 1.0))
    source = InferenceForecastSource(checkpoint=checkpoint, device="cpu", members=members)
    states = {datetime.timedelta(0): source.initial_frame(T0, variables, CPU).data}
    states.update({frame.lead_time: frame.data for frame in source.frames(T0, LEAD, variables, CPU)})
    return states


def linear(states, lead):
    """The interpolation of `states` between the window bounds around `lead`, as the fixture model does it."""
    window, offset = divmod(lead, WINDOW)
    a = offset / WINDOW
    return (1 - a) * states[window * WINDOW] + a * states[(window + 1) * WINDOW]


def test_the_downscaler_interpolates_the_forecasters_states(monkeypatch, tmp_path):
    source = chain(monkeypatch, tmp_path)
    try:
        assert source.lead_times(LEAD) == [k * 6 * HOUR for k in range(1, 7)]
        assert source.model_calls(LEAD) == (6 + 2, LEAD)
        with pytest.raises(ValueError, match="a positive multiple of the downscaler's window 18h, got 1d"):
            source.lead_times(24 * HOUR)
        frames = list(source.frames(T0, LEAD, VARIABLES, CPU))
        states = forecaster_states(monkeypatch, tmp_path, VARIABLES[:2])
        assert [frame.lead_time for frame in frames] == source.lead_times(LEAD)
        for frame in frames:
            offset = frame.lead_time % WINDOW
            output = (offset or WINDOW) // (6 * HOUR)
            torch.testing.assert_close(frame.data[:, 2], torch.full_like(frame.data[:, 2], float(output)))
            if offset:
                torch.testing.assert_close(frame.data[:, :2], linear(states, frame.lead_time))
            else:  # the forecaster's, through the worker, bit for bit
                torch.testing.assert_close(frame.data[:, :2], states[frame.lead_time], rtol=0, atol=0)
        assert source.provenance()["forecaster_checkpoint"] == str(tmp_path / "f.ckpt")
        source.worker.process.kill()
        with pytest.raises(WorkerError, match="stopped"):
            list(source.frames(T0, LEAD, VARIABLES, CPU))
    finally:
        source.close()


def test_members_get_their_own_bounds_and_seeds(monkeypatch, tmp_path):
    source = chain(monkeypatch, tmp_path, members=2, downscaler_noise=1.0)
    outputs = source.downscaler.runner.checkpoint.multi_dataset_metadata["era5"].output_tensor_index_to_variable
    try:
        frames = list(source.frames(T0, LEAD, VARIABLES, CPU))
    finally:
        source.close()
    states = forecaster_states(monkeypatch, tmp_path, VARIABLES[:2], members=2)
    assert not torch.equal(states[WINDOW][0], states[WINDOW][1])
    columns = [next(i for i, v in outputs.items() if v == name) for name in VARIABLES]
    for member in range(2):
        for window in (1, 2):
            torch.manual_seed(member_seed(0, T0, member, -window))
            draw = torch.randn(1, 3, 1, 288, len(outputs))[0, :, 0][:, :, columns].transpose(1, 2)
            for step in range(3):
                frame = frames[(window - 1) * 3 + step]
                if step < 2:
                    expected = linear(states, frame.lead_time)[member] + draw[step, :2]
                else:
                    expected = states[frame.lead_time][member]
                torch.testing.assert_close(frame.data[member, :2], expected)
                torch.testing.assert_close(frame.data[member, 2], step + 1 + draw[step, 2])


def test_without_a_right_bound_output_the_bounds_are_the_forecasters(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match=r"downscaled_at_boundary must be \[\] for a downscaler without an output"):
        chain(monkeypatch, tmp_path, targets=(1, 2))
    with pytest.raises(ValueError, match=r"the downscaler does not predict \['nope'\]"):
        chain(monkeypatch, tmp_path, at_boundary=("nope",))
    source = chain(monkeypatch, tmp_path, targets=(1, 2), at_boundary=())
    try:
        frames = list(source.frames(T0, LEAD, VARIABLES, CPU))
    finally:
        source.close()
    states = forecaster_states(monkeypatch, tmp_path, VARIABLES)
    assert [frame.lead_time for frame in frames] == [k * 6 * HOUR for k in range(1, 7)]
    for frame in frames[2::3]:
        torch.testing.assert_close(frame.data, states[frame.lead_time], rtol=0, atol=0)


def test_variables_the_models_describe_differently_must_be_downscaled(monkeypatch, tmp_path):
    def twelve_hour_tp(metadata):
        metadata["dataset"]["era5"]["variables_metadata"]["tp"]["period"] = ["0:00:00", "12h"]

    with pytest.raises(
        ValueError, match=r"describe these variables differently.*tp.*add them to downscaled_at_boundary"
    ):
        chain(monkeypatch, tmp_path, at_boundary=(), forecaster_patch=twelve_hour_tp)
    with pytest.raises(ValueError, match="forecaster worker: ValueError: no forecaster today"):
        chain(monkeypatch, tmp_path, fail="no forecaster today")


def test_the_config(monkeypatch):
    def arguments(checkpoint):
        return {"data": (({"dataset": f"{checkpoint}.zarr"},), {})}

    monkeypatch.setattr(config_module, "checkpoint_dataset_arguments", arguments)
    models = {
        "forecaster": {"checkpoint": "f.ckpt", "launcher": ["pin", "{checkpoint}", "--"]},
        "temporal_downscaler": {"checkpoint": "d.ckpt", "input": {"dataset": {"from_checkpoint": True}}},
    }
    base = {"lead_time": "36h", "init_times": {"dates": [T0.isoformat()]}}
    forecast = {"downscaled_forecast": {**models, "downscaled_at_boundary": ["tp"], "members": 2}}
    config = load_config({**base, "forecast": forecast, "targets": {"anemoi_dataset": {"from_checkpoint": True}}})
    block = config.forecast.downscaled_forecast
    assert block.forecaster.launcher == ["pin", "{checkpoint}", "--"] and block.members == 2
    assert block.temporal_downscaler.model_extra["input"] == {"dataset": {"dataset": "d.ckpt.zarr"}}
    assert config.targets.anemoi_dataset.open_dataset_kwargs() == {"dataset": "d.ckpt.zarr"}
    with pytest.raises(ValidationError, match="downscaled_at_boundary"):
        load_config({**base, "forecast": {"downscaled_forecast": models}})
    with pytest.raises(ValidationError, match="set members once"):
        chained = {**models, "forecaster": {**models["forecaster"], "members": 2}, "downscaled_at_boundary": []}
        load_config({**base, "forecast": {"downscaled_forecast": chained}})


def test_a_run_from_the_config(monkeypatch, tmp_path):
    forecaster, downscaler = checkpoints(tmp_path)
    patch_downscaler(monkeypatch)
    monkeypatch.setattr(
        evaluate_module, "DownscaledForecastSource", functools.partial(DownscaledForecastSource, worker_factory=FACTORY)
    )
    config = {
        "forecast": {
            "downscaled_forecast": {
                "forecaster": {"checkpoint": forecaster, "launcher": launcher(), "noise": 1.0},
                "temporal_downscaler": {"checkpoint": downscaler, "device": "cpu"},
                "downscaled_at_boundary": ["tp"],
            }
        },
        "lead_time": "36h",
        "init_times": {"dates": [T0.isoformat(), (T0 + 6 * HOUR).isoformat()]},
        "variables": VARIABLES,
        "weights": {"uniform": {}},
    }
    evaluation = build(config, targets=fixture.make_targets("era5"))
    try:
        plan = evaluation.plan()
        state = evaluation.run()
    finally:
        evaluation.close()
    assert plan["forecast"]["source"] == "downscaled_forecast" and plan["model_calls"] == 2 * 8
    assert state.lead_times == [k * 6 * HOUR for k in range(1, 7)]
    assert state.attrs["forecaster_checkpoint"] == forecaster
    assert "forecaster_anemoi_models" in state.attrs and state.attrs["checkpoint"] == downscaler
    assert evaluation.to_config()["forecast"]["downscaled_forecast"]["downscaled_at_boundary"] == ["tp"]
