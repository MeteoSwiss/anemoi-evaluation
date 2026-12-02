import datetime
import json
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
from anemoi.evaluation.__main__ import main
from anemoi.evaluation.config import load_config
from anemoi.evaluation.distributed import MemberGroup
from anemoi.evaluation.evaluate import Evaluation
from anemoi.evaluation.frame import Grid
from anemoi.evaluation.output import RESULT_ATTRS
from anemoi.evaluation.output import write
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
FROM = {"from_checkpoint": True}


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


class AttrsForecast(KwargsForecast):
    """A registered source whose `provenance()` and `stats` are the attributes `given` and `counters`."""

    given: dict = {}
    counters: dict = {}

    def provenance(self) -> dict:
        return self.given

    @property
    def stats(self) -> dict:
        return self.counters


def install(path, monkeypatch, entry_points: str) -> Registry:
    """The distribution custom-source-plugin 1.2.3 with `entry_points` installed in `path` on `sys.path`, and a fresh
    forecast-source registry that reads it (the entry points are read on the first lookup, then cached)."""
    info = path / "custom_source_plugin-1.2.3.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: custom-source-plugin\nVersion: 1.2.3\n")
    (info / "entry_points.txt").write_text(f"[anemoi.evaluation.forecasts]\n{entry_points}")
    monkeypatch.syspath_prepend(str(path))
    monkeypatch.setattr(anemoi.utils.registry, "_BY_KIND", {})
    fresh = Registry(forecasts.__name__)
    monkeypatch.setattr(forecasts, "registry", lambda: fresh)
    return fresh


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
    dashed = {"anemoi-inference": INFERENCE["anemoi_inference"]}
    for config in (
        {**CONFIG, "forecast": dashed},
        {**CONFIG, "forecast": {"anemoi-inference": {**dashed["anemoi-inference"], "input": {"dataset": FROM}}}},
        {**CONFIG, "forecast": dashed, "targets": {"anemoi_dataset": FROM}},
    ):
        with pytest.raises(ValueError, match="write forecast.anemoi_inference, not forecast.anemoi-inference"):
            load_config(config)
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
    request.addfinalizer(lambda: sys.modules.pop("custom_source_plugin", None))
    (tmp_path / "custom_source_plugin.py").write_text(
        "class Source:\n    def __init__(self, **kwargs):\n        pass\n"
    )
    (tmp_path / "custom_source_broken.py").write_text("raise ImportError('missing dependency xyz')\n")
    fresh = install(
        tmp_path,
        monkeypatch,
        "plugin-source = custom_source_plugin:Source\nbroken_source = custom_source_broken:Source\n",
    )

    config = load_config({**CONFIG, "forecast": {"plugin_source": {"archive": "/x"}}})
    assert config.forecast.registered() == ("plugin_source", {"archive": "/x"})
    assert fresh.lookup("plugin_source").__module__ == "custom_source_plugin"
    with pytest.raises(ValidationError, match=r"'broken_source' \(from custom-source-plugin 1.2.3\).*xyz"):
        load_config({**CONFIG, "forecast": {"broken_source": {}}})
    with pytest.raises(ValidationError) as unknown:  # the fresh registry also sees any plugin installed in the venv
        load_config({**CONFIG, "forecast": {"nope": {}}})
    assert "'broken_source'" in str(unknown.value) and "'plugin_source'" in str(unknown.value)


def test_registered_source_end_to_end(registry):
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


def test_registered_source_refusals(registry, monkeypatch, tmp_path):
    """No dataset to share, no member split, and result attrs that a netcdf4 file cannot hold or that clash."""
    registry.register("kwargs_fake", KwargsForecast)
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
    per_dataset = {"datasets": {"a": {"anemoi_dataset": {}}, "b": {"anemoi_dataset": {}}}}
    multi = Evaluation.from_config({**CONFIG, "forecast": {"shared_fake": {"members": 2}}, "targets": per_dataset})
    persistence = Evaluation.from_config({**CONFIG, "forecast": PERSISTENCE}, targets=make_targets(1))
    for evaluation, name in ((shared, "shared_fake"), (multi, "shared_fake"), (persistence, "persistence")):
        with pytest.raises(ValueError, match=f"^{name} cannot split its members over ranks, only an anemoi_inference"):
            evaluation.split_members(MemberGroup(0, 2))

    registry.register("attrs_fake", AttrsForecast)

    def with_attrs(provenance: dict, counters: dict | None = None) -> Evaluation:
        monkeypatch.setattr(AttrsForecast, "given", provenance)
        monkeypatch.setattr(AttrsForecast, "counters", counters or {})
        return Evaluation.from_config({**CONFIG, "forecast": {"attrs_fake": {"members": 2}}}, targets=make_targets(0))

    kept = {"archive": "/x", "n": 3, "f": np.float32(1.5), "u": np.uint64(2**64 - 1), "nan": float("nan")}
    evaluation = with_attrs(kept)
    write(evaluation.run().to_xarray(evaluation.metrics), tmp_path / "attrs.nc")
    with xr.open_dataset(tmp_path / "attrs.nc") as written:
        assert written.attrs["u"] == 2**64 - 1 and written.attrs["archive"] == "/x"
    for value, kind in (
        ([1, 2], "list"),
        (True, "bool"),
        (None, "NoneType"),
        (np.float16(1), "float16"),
        (2**64, "int"),
        (-(2**63) - 1, "int"),
    ):
        with pytest.raises(ValueError, match=rf"attrs_fake gives provenance\(\)\['value'\] as {kind}, a result"):
            with_attrs({"value": value})
    for value in ("a\x00b", "\ud800"):
        with pytest.raises(ValueError, match=r"provenance\(\)\['value'\] as str, a str attr must be valid UTF-8"):
            with_attrs({"value": value})
    for key in (1, "", "a/b", "_NCProperties", " lead", "2t", "t\ud800"):
        with pytest.raises(ValueError, match=r"attrs_fake gives the provenance\(\) key .*, a result attr name must be"):
            with_attrs({key: 1})
    for provenance, counters, what in ((None, {}, r"provenance\(\)"), ({}, [("n", 1)], "stats")):
        monkeypatch.setattr(AttrsForecast, "given", provenance)
        monkeypatch.setattr(AttrsForecast, "counters", counters)
        with pytest.raises(ValueError, match=rf"the forecast source attrs_fake gives {what} as \w+, not a mapping"):
            Evaluation.from_config({**CONFIG, "forecast": {"attrs_fake": {}}}, targets=make_targets(0))
    for key in ("dataset", "bin_kind", "shard", "time_model_s", "forecast"):
        with pytest.raises(ValueError, match=rf"provenance\(\)\['{key}'\], a result attr the evaluation writes itself"):
            with_attrs({key: "mine"})

    # stats: checked at build, then a counter that is not an int is left out of the attrs rather than losing the run
    for counters, match in (
        ({"files_read": 2.7}, r"stats\['files_read'\] as float, a counter must be an int"),
        ({"last_file": "/x.grib"}, r"stats\['last_file'\] as str, a counter must be an int"),
        ({"model_calls": 0}, r"stats\['model_calls'\], a result attr the evaluation writes itself"),
    ):
        with pytest.raises(ValueError, match=match):
            with_attrs({}, counters)
    evaluation = with_attrs({}, {"files_read": 0})
    evaluation.forecast.counters = {"files_read": 4, "last_file": "/x.grib", "model_calls": 99}
    attrs = evaluation.run().attrs
    assert attrs["files_read"] == 4 and "last_file" not in attrs and attrs["model_calls"] == evaluation.model_calls
    assert attrs["forecast"] == "attrs_fake"  # the registered name, as the baselines record theirs

    with pytest.raises(TypeError, match=r"^forecast.kwargs_fake: .*unexpected keyword argument 'archve'") as wrong:
        Evaluation.from_config({**CONFIG, "forecast": {"kwargs_fake": {"archve": "/x"}}}, targets=make_targets(0))
    assert isinstance(wrong.value.__cause__, TypeError)


@pytest.mark.parametrize("registered", [True, False])
def test_source_attrs_that_turn_bad_are_left_out(registry, monkeypatch, tmp_path, caplog, registered):
    """A `provenance()` or `stats` item that turns bad after the build is left out with a warning, and the shard is
    written; the evaluation's own attrs win, whether the source is registered or given from Python."""
    registry.register("attrs_fake", AttrsForecast)
    config = {**CONFIG, "forecast": {"attrs_fake": {"members": 2}}}
    forecast = None if registered else AttrsForecast(members=2)
    evaluation = Evaluation.from_config(config, forecast=forecast, targets=make_targets(0))
    name = "attrs_fake" if registered else "AttrsForecast"
    bad = {"none": None, "path": tmp_path, "flag": True, "a/b": 1, "bin_kind": "mine", "shard": "9/9"}
    evaluation.forecast.given = {"kept": "yes", "forecast": "mine", **bad}
    evaluation.forecast.counters = {"files_read": 4, "bin_by": 1, "member_ranks": 2, "dataset": 3}
    with caplog.at_level("WARNING", logger="anemoi.evaluation.evaluate"):
        write(evaluation.run().to_xarray(evaluation.metrics), tmp_path / "late.nc")
    with xr.open_dataset(tmp_path / "late.nc") as written:
        attrs = dict(written.attrs)
    assert attrs["kept"] == "yes" and attrs["files_read"] == 4
    assert attrs["bin_kind"] == "none" and attrs["bin_by"] == "init_time"
    assert not {"none", "path", "flag", "a/b", "shard", "member_ranks", "dataset"} & set(attrs)
    assert attrs["forecast"] == (name if registered else "mine")  # reserved for a registered source only
    warnings = [record.getMessage() for record in caplog.records]
    for key in [*bad, "bin_by", "member_ranks", "dataset", *(["forecast"] if registered else [])]:
        assert any(f"the forecast source {name} gives" in text and repr(key) in text for text in warnings), key
    assert not any("'kept'" in text or "'files_read'" in text for text in warnings)

    caplog.clear()
    evaluation.forecast.given, evaluation.forecast.counters = None, None
    with caplog.at_level("WARNING", logger="anemoi.evaluation.evaluate"):
        attrs = evaluation.run().attrs
    assert "provenance() as NoneType, not a mapping" in caplog.text and "stats as NoneType" in caplog.text
    assert "model_calls" in attrs


def test_registered_source_through_the_cli(tmp_path, monkeypatch, capsys):
    """run --dry-run, run --shard and merge with an installed plugin, as the run with the source given from Python."""
    monkeypatch.setitem(sys.modules, "test_custom_sources", sys.modules[__name__])  # whatever the import mode
    install(tmp_path / "site", monkeypatch, "cli-fake = test_custom_sources:SharedForecast\n")
    monkeypatch.setattr(DatasetTargets, "from_forecast", staticmethod(lambda forecast, **settings: forecast.targets))
    path = tmp_path / "config.yaml"
    output = {"path": str(tmp_path / "run-{shard}.nc")}
    path.write_text(yaml.safe_dump({**CONFIG, "forecast": {"cli_fake": {"seed": 1, "members": 2}}, "output": output}))

    main(["run", str(path), "--dry-run"])
    assert "source: SharedForecast" in capsys.readouterr().out
    for shard in ("0/2", "1/2"):
        main(["run", str(path), "--shard", shard])
    main(["merge", str(tmp_path / "run-0.nc"), str(tmp_path / "run-1.nc"), "-o", str(tmp_path / "merged.nc")])
    with xr.open_dataset(tmp_path / "merged.nc", decode_timedelta=True) as merged:
        merged = merged.load()
    by_hand = Evaluation.from_config(str(path), forecast=SharedForecast(seed=1, members=2))
    expected = by_hand.run().to_xarray(by_hand.metrics)
    xr.testing.assert_equal(merged.drop_attrs(), expected.drop_attrs())
    with xr.open_dataset(tmp_path / "run-0.nc") as shard:
        assert set(shard.attrs) | set(merged.attrs) <= RESULT_ATTRS | {"forecast"}  # the source adds no attrs
        assert shard.attrs["forecast"] == merged.attrs["forecast"] == "cli_fake"
    assert json.loads(merged.attrs["package_versions"])["custom-source-plugin"] == "1.2.3"
    assert "custom-source-plugin" not in json.loads(expected.attrs["package_versions"])

    with pytest.raises(SystemExit, match="--member-group: cli_fake cannot split its members over ranks"):
        main(["run", str(path), "--member-group", "--dry-run", "--ranks", "2"])
