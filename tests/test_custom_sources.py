import datetime
import sys

import anemoi.utils.registry
import numpy as np
import pytest
import xarray as xr
import yaml
from anemoi.utils.dates import frequency_to_timedelta
from anemoi.utils.registry import Registry
from pydantic import ValidationError

from anemoi.evaluation import forecasts
from anemoi.evaluation.config import load_config
from anemoi.evaluation.evaluate import Evaluation
from anemoi.evaluation.frame import Grid
from anemoi.evaluation.sources.anemoi_dataset import DatasetTargets
from anemoi.evaluation.sources.fake import ArrayTargets
from anemoi.evaluation.sources.fake import FakeForecastSource

HOUR = datetime.timedelta(hours=1)
T0 = datetime.datetime(2024, 1, 1)
CONFIG = {
    "forecast": {"kwargs-fake": {"seed": 1, "members": 2}},
    "lead_time": "24h",
    "init_times": {"start": "2024-01-01", "end": "2024-01-01T06", "frequency": "6h"},
    "metrics": ["rmse", "bias", "crps"],
    "weights": {"uniform": {}},
    "bins": {"time": "none"},
}
INFERENCE = {"anemoi_inference": {"checkpoint": "/x/inference-last.ckpt"}}
PERSISTENCE = {"persistence": {"timestep": "6h", "members": 2}}


def make_targets(seed: int, n: int = 30) -> ArrayTargets:
    """Constant-in-time targets on a random grid."""
    rng = np.random.default_rng(seed)
    grid = Grid(rng.uniform(-90, 90, n), rng.uniform(0, 360, n))
    field = (rng.integers(-8, 9, (2, n)) / 4).astype(np.float32)
    return ArrayTargets(grid, ["t", "q"], {T0 + k * 6 * HOUR: field for k in range(7)})


class KwargsForecast(FakeForecastSource):
    """A `FakeForecastSource` built from YAML keyword arguments only, as a registered source is."""

    def __init__(
        self, seed: int = 0, timestep: str = "6h", members: int = 1, drift: float = 0.5, label: str | None = None
    ) -> None:
        super().__init__(make_targets(seed), frequency_to_timedelta(timestep), members, drift, 0.1, device="cpu")
        self.label = label


class SharedForecast(KwargsForecast):
    """A registered source that shares its dataset with the targets."""

    def dataset_args_kwargs(self) -> tuple[tuple, dict]:
        return (), {"dataset": "shared"}


@pytest.fixture
def registry(monkeypatch):
    """A fresh forecast-source registry in place of the package's; its first lookup imports any installed plugin."""
    monkeypatch.setattr(anemoi.utils.registry, "_BY_KIND", {})
    fresh = Registry(forecasts.__name__)
    monkeypatch.setattr(forecasts, "registry", lambda: fresh)
    return fresh


def test_registered_names_validate(registry, monkeypatch):
    registry.register("kwargs_fake", KwargsForecast)
    dashes, underscores = (
        load_config(CONFIG),
        load_config({**CONFIG, "forecast": {"kwargs_fake": {"seed": 1, "members": 2}}}),
    )
    assert dashes.model_dump(mode="json") == underscores.model_dump(mode="json")
    assert dashes.forecast.registered() == ("kwargs_fake", {"seed": 1, "members": 2})

    for kwargs, recorded in [(None, {}), ({"label": None}, {"label": None})]:
        config = load_config({**CONFIG, "forecast": {"kwargs_fake": kwargs}})
        dumped = config.model_dump(mode="json", exclude_none=True)
        assert dumped["forecast"] == {"kwargs_fake": recorded}
        assert load_config(dumped).model_dump(mode="json", exclude_none=True) == dumped

    with pytest.raises(ValidationError, match=r"unknown forecast source 'nope'.*anemoi_inference.*kwargs_fake"):
        load_config({**CONFIG, "forecast": {"nope": {}}})
    with pytest.raises(ValidationError, match="forecast.kwargs_fake must be a mapping of keyword arguments, got int"):
        load_config({**CONFIG, "forecast": {"kwargs_fake": 3}})
    with pytest.raises(ValidationError, match="twice"):
        load_config({**CONFIG, "forecast": {"kwargs_fake": {}, "kwargs-fake": {}}})
    with pytest.raises(ValidationError, match="write forecast.anemoi_inference, not forecast.anemoi-inference"):
        load_config({**CONFIG, "forecast": {"anemoi-inference": INFERENCE["anemoi_inference"]}})
    with pytest.raises(ValidationError, match="exactly one source"):
        load_config({**CONFIG, "forecast": {"kwargs_fake": {}, **PERSISTENCE}})
    with pytest.raises(ValueError, match="from_checkpoint"):
        load_config({**CONFIG, "forecast": {"kwargs_fake": {"from_checkpoint": True}}})

    class Untouched:
        def __getattr__(self, name: str) -> None:
            raise AssertionError("a built-in source looked up the registry")

    monkeypatch.setattr(forecasts, "registry", Untouched)
    for builtin in (INFERENCE, PERSISTENCE):
        config = load_config({**CONFIG, "forecast": builtin})
        assert config.forecast.registered() is None
        assert list(config.model_dump(mode="json", exclude_none=True)["forecast"]) == list(builtin)
    with pytest.raises(ValidationError, match="exactly one source"):
        load_config({**CONFIG, "forecast": {"persistence": None}})


def test_entry_points(tmp_path, monkeypatch, request):
    monkeypatch.setattr(anemoi.utils.registry, "_BY_KIND", {})
    request.addfinalizer(lambda: sys.modules.pop("custom_source_plugin", None))
    (tmp_path / "custom_source_plugin.py").write_text(
        "class Source:\n    def __init__(self, **kwargs):\n        pass\n"
    )
    (tmp_path / "custom_source_broken.py").write_text("raise ImportError('missing dependency xyz')\n")
    info = tmp_path / "custom_source_plugin-1.2.3.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: custom-source-plugin\nVersion: 1.2.3\n")
    (info / "entry_points.txt").write_text(
        "[anemoi.evaluation.forecasts]\n"
        "plugin-source = custom_source_plugin:Source\n"
        "broken_source = custom_source_broken:Source\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    fresh = Registry(forecasts.__name__)  # the entry points are read on the first lookup, then cached
    monkeypatch.setattr(forecasts, "registry", lambda: fresh)

    config = load_config({**CONFIG, "forecast": {"plugin_source": {"archive": "/x"}}})
    assert config.forecast.registered() == ("plugin_source", {"archive": "/x"})
    assert fresh.lookup("plugin_source").__module__ == "custom_source_plugin"
    with pytest.raises(ValidationError, match=r"'broken_source' \(from custom-source-plugin 1.2.3\).*xyz"):
        load_config({**CONFIG, "forecast": {"broken_source": {}}})
    with pytest.raises(ValidationError) as unknown:  # the fresh registry also sees any plugin installed in the venv
        load_config({**CONFIG, "forecast": {"nope": {}}})
    assert "'broken_source'" in str(unknown.value) and "'plugin_source'" in str(unknown.value)


def test_registered_source_end_to_end(registry, monkeypatch):
    registry.register("kwargs_fake", KwargsForecast)
    dated = {**CONFIG, "forecast": {"kwargs-fake": {"seed": 1, "members": 2, "label": datetime.date(2024, 1, 2)}}}
    evaluation = Evaluation.from_config(dated, targets=make_targets(1))
    assert isinstance(evaluation.forecast, KwargsForecast) and evaluation.forecast.members == 2
    assert evaluation.forecast.label == "2024-01-02"  # the JSON form, as a re-run from the recorded config gets it
    state = evaluation.run()
    result = state.to_xarray(evaluation.metrics)
    by_hand = Evaluation.from_config(CONFIG, forecast=KwargsForecast(seed=1, members=2), targets=make_targets(1))
    xr.testing.assert_equal(result, by_hand.run().to_xarray(by_hand.metrics))

    recorded = load_config(yaml.safe_load(state.attrs["config"]))
    assert recorded.model_dump(mode="json", exclude_none=True) == evaluation.to_config()
    assert evaluation.to_config()["forecast"] == {"kwargs_fake": {"seed": 1, "members": 2, "label": "2024-01-02"}}
    rerun = Evaluation.from_config(recorded, targets=make_targets(1))
    assert rerun.to_config() == evaluation.to_config() and rerun.forecast.label == "2024-01-02"
    xr.testing.assert_equal(result, rerun.run().to_xarray(rerun.metrics))

    with pytest.raises(ValueError, match="kwargs_fake shares no dataset, give targets.anemoi_dataset"):
        Evaluation.from_config(CONFIG)
    with pytest.raises(ValueError, match="give targets.datasets.a.anemoi_dataset"):
        Evaluation.from_config(
            {**CONFIG, "targets": {"datasets": {"a": {"anemoi_dataset": {}}, "b": {"anemoi_dataset": {}}}}}
        )
    registry.register("shared_fake", SharedForecast)
    monkeypatch.setattr(DatasetTargets, "from_forecast", staticmethod(lambda forecast, **settings: forecast.targets))
    shared = Evaluation.from_config({**CONFIG, "forecast": {"shared_fake": {"seed": 1, "members": 2}}})
    assert shared.targets is shared.forecast.targets
