"""YAML config model: a serialisation of the `Evaluation` constructor arguments."""

from __future__ import annotations

import datetime
import logging
from collections.abc import Iterable
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any
from typing import Literal

import numpy as np
import yaml
from anemoi.utils.dates import as_datetime
from anemoi.utils.dates import frequency_to_string
from anemoi.utils.dates import frequency_to_timedelta
from anemoi.utils.humanize import human_to_bytes
from anemoi.utils.registry import Error
from anemoi.utils.registry import Registry
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import TypeAdapter
from pydantic import field_serializer
from pydantic import field_validator
from pydantic import model_validator

from anemoi.evaluation import binning
from anemoi.evaluation import forecasts
from anemoi.evaluation import metrics as metrics_module
from anemoi.evaluation import regions
from anemoi.evaluation import weights
from anemoi.evaluation.frame import Grid

LOG = logging.getLogger(__name__)
FROM_CHECKPOINT = "from_checkpoint"


def _positive_timedelta(value: int | str | datetime.timedelta) -> datetime.timedelta:
    value = frequency_to_timedelta(value)
    if value <= datetime.timedelta(0):
        raise ValueError(f"duration must be positive, got {value}")
    return value


def _exactly_one(model: BaseModel, what: str) -> None:
    given = [name for name, value in model if value is not None]
    if len(given) != 1:
        raise ValueError(f"{what} needs exactly one source, got {given or 'none'}")


def plugin_distribution(registry: Registry, name: str) -> tuple[str, str] | None:
    """Name and version of the distribution whose entry point registers `name` in `registry`, None when none does;
    the Registry loads its groups shortest first and keeps the last one registered, so the search runs backwards."""
    bits = registry.package.split(".")
    groups = [".".join([bits[0], *bits[1:index], bits[-1]]) for index in range(1, len(bits))]
    for group in reversed(groups):  # e.g. anemoi.evaluation.forecasts, then anemoi.forecasts
        for entry_point in reversed(list(entry_points(group=group))):
            if entry_point.name.replace("-", "_") == name and entry_point.dist is not None:
                return entry_point.dist.name, entry_point.dist.version
    return None


def _refuse_dashed_built_ins(value: object, built_in: Iterable[str], what: str) -> None:
    """Refuse a built-in source key of the block `value` spelled with dashes: only a registered name may be."""
    if isinstance(value, dict):
        for key in value:
            name = str(key).replace("-", "_")
            if name != str(key) and name in built_in:
                raise ValueError(
                    f"write {what}.{name}, not {what}.{key}: built-in sources are spelled with underscores"
                )


def _registered_sources(value: object, built_in: Iterable[str], registry: Registry, what: str) -> object:
    """A source block with its keys in canonical underscore form and every key that is not one of `built_in` looked up
    in `registry`, its null arguments as `{}`; the built-in keys never touch the registry, and only a registered name
    may be spelled with dashes."""
    if not isinstance(value, dict):
        return value
    built_in = list(built_in)
    _refuse_dashed_built_ins(value, built_in, what)
    canonical = {}
    for key, kwargs in value.items():
        name = str(key).replace("-", "_")
        if name in canonical:
            raise ValueError(f"{what} gives {name!r} twice, spelled with dashes and with underscores")
        if name not in built_in:
            factory = registry.lookup(name, return_none=True)
            if factory is None:
                registered = sorted(entry.replace("-", "_") for entry in registry.registered)
                hint = f"the registered ones {registered}" if registered else "none is registered"
                raise ValueError(
                    f"unknown {what} source {name!r}: the built-in ones are {built_in}, {hint}; a plugin registers "
                    f"its name under the entry-point group {registry.package} once installed in this environment"
                )
            if isinstance(factory, Error):
                distribution = plugin_distribution(registry, name)
                origin = f" (from {' '.join(distribution)})" if distribution else ""
                raise ValueError(f"{what} source {name!r}{origin} failed to load: {factory.error!r}") from factory.error
            kwargs = {} if kwargs is None else kwargs
            if not isinstance(kwargs, dict):
                raise ValueError(f"{what}.{name} must be a mapping of keyword arguments, got {type(kwargs).__name__}")
        canonical[name] = kwargs
    return canonical


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Spec(_Model):
    """Single-key mapping that builds a per-node array from the grid and the sources."""

    def spec(self) -> dict:
        """The YAML form."""
        return self.model_dump(mode="json")

    def build(self, grid: Grid, forecast: Any = None, targets: Any = None) -> np.ndarray:
        """The (N,) array the spec describes."""
        raise NotImplementedError


class InitTimesRange(_Model):
    """Init times from `start` to `end` inclusive, every `frequency`."""

    start: datetime.datetime
    end: datetime.datetime
    frequency: datetime.timedelta

    @field_validator("start", "end", mode="before")
    @classmethod
    def _parse_date(cls, value: object) -> datetime.datetime:
        return as_datetime(value)

    @field_validator("frequency", mode="before")
    @classmethod
    def _parse_frequency(cls, value: object) -> datetime.timedelta:
        return _positive_timedelta(value)

    @field_serializer("frequency", when_used="json")
    def _frequency_string(self, value: datetime.timedelta) -> str:
        return frequency_to_string(value)

    @model_validator(mode="after")
    def _check_order(self) -> InitTimesRange:
        if self.end < self.start:
            raise ValueError(f"end {self.end} is before start {self.start}")
        return self

    def resolve(self) -> list[datetime.datetime]:
        """The dates in the range."""
        dates, date = [], self.start
        while date <= self.end:
            dates.append(date)
            date += self.frequency
        return dates


class InitTimesList(_Model):
    """An explicit list of init times."""

    dates: list[datetime.datetime] = Field(min_length=1)

    @field_validator("dates", mode="before")
    @classmethod
    def _parse_dates(cls, value: object) -> object:
        return [as_datetime(date) for date in value] if isinstance(value, list) else value

    def resolve(self) -> list[datetime.datetime]:
        """The dates."""
        return list(self.dates)


InitTimesConfig = InitTimesRange | InitTimesList


class AnemoiInferenceConfig(BaseModel):
    """The `anemoi_inference` block: `members`, `seed`, `quiet` and `forcings_cache_bytes`, the rest goes to the runner
    configuration."""

    model_config = ConfigDict(extra="allow")

    members: int = Field(1, ge=1)
    seed: int = 0
    quiet: bool = True
    forcings_cache_bytes: int = Field(2**30, ge=0)


class PersistenceConfig(_Model):
    """Persistence of the target at init time; needs an explicit `targets` block."""

    timestep: datetime.timedelta
    members: int = Field(1, ge=1)

    @field_validator("timestep", mode="before")
    @classmethod
    def _parse_timestep(cls, value: object) -> datetime.timedelta:
        return _positive_timedelta(value)

    @field_serializer("timestep", when_used="json")
    def _timestep_string(self, value: datetime.timedelta) -> str:
        return frequency_to_string(value)


class LinearInterpolationConfig(PersistenceConfig):
    """Linear interpolation of the target between the bounds of a window (the run's `lead_time`), the baseline of a
    temporal downscaler; needs an explicit `targets` block."""


class ChainedInferenceConfig(BaseModel):
    """A model of `downscaled_forecast`: `seed`, `quiet` and `forcings_cache_bytes`, the rest goes to the runner."""

    model_config = ConfigDict(extra="allow")

    seed: int = 0
    quiet: bool = True
    forcings_cache_bytes: int = Field(2**30, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _no_members(cls, value: object) -> object:
        if isinstance(value, dict) and "members" in value:
            raise ValueError("set members once, in downscaled_forecast")
        return value


class ForecasterConfig(ChainedInferenceConfig):
    """The forecaster of `downscaled_forecast`, run behind `launcher`, where `{checkpoint}` is its checkpoint."""

    launcher: list[str] = []


class DownscaledForecastConfig(_Model):
    """A temporal downscaler after a forecaster; `downscaled_at_boundary` is required."""

    forecaster: ForecasterConfig
    temporal_downscaler: ChainedInferenceConfig
    downscaled_at_boundary: list[str]
    members: int = Field(1, ge=1)


class ForecastConfig(_Model):
    """Forecast source, exactly one key: a built-in source, or a name registered under the entry-point group
    `anemoi.evaluation.forecasts` with the keyword arguments of its factory."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[str, dict[str, Any]]

    anemoi_inference: AnemoiInferenceConfig | None = None
    persistence: PersistenceConfig | None = None
    linear_interpolation: LinearInterpolationConfig | None = None
    downscaled_forecast: DownscaledForecastConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def _registered(cls, value: object) -> object:
        return _registered_sources(value, cls.model_fields, forecasts.registry(), "forecast")

    @model_validator(mode="after")
    def _one_source(self) -> ForecastConfig:
        _exactly_one(self, "forecast")
        return self

    def registered(self) -> tuple[str, dict[str, Any]] | None:
        """Name and factory arguments, in JSON form, of a registered source; None for a built-in one."""
        if not self.model_extra:
            return None
        name = next(iter(self.model_extra))
        return name, self.model_dump(mode="json")[name]


class AnemoiDatasetConfig(BaseModel):
    """The `anemoi_dataset` block: `prefetch` (rows read ahead; null means 2 or the forecast's frames per model call,
    whichever is larger) and `cache_bytes` (host cache, `2GiB` style strings accepted) are consumed by the source, the
    rest goes to `open_dataset`; nothing else means the forecast's dataset."""

    model_config = ConfigDict(extra="allow")

    prefetch: int | None = Field(None, ge=0)
    cache_bytes: int = Field(0, ge=0)

    @field_validator("cache_bytes", mode="before")
    @classmethod
    def _parse_bytes(cls, value: object) -> object:
        return human_to_bytes(value) if isinstance(value, str) else value

    def open_dataset_kwargs(self) -> dict[str, Any]:
        """The keys that go to `open_dataset`."""
        return dict(self.model_extra or {})


class TargetsConfig(_Model):
    """Target source, exactly one key."""

    anemoi_dataset: AnemoiDatasetConfig | None = None

    @model_validator(mode="after")
    def _one_source(self) -> TargetsConfig:
        _exactly_one(self, "targets")
        return self


class GraphAttributeSpec(_Spec):
    """Node attribute of the forecast model's graph, e.g. `area_weight` or `cutout_mask`."""

    graph_attribute: str

    def build(self, grid: Grid, forecast: Any = None, targets: Any = None) -> np.ndarray:
        return weights.graph_node_attribute(forecast, self.graph_attribute, grid)


class FileSpec(_Spec):
    """Precomputed (N,) array in a .npy file."""

    file: str

    def build(self, grid: Grid, forecast: Any = None, targets: Any = None) -> np.ndarray:
        return grid.check_shape(np.load(self.file), self.file)


class UniformSpec(_Spec):
    """Equal weights."""

    uniform: dict[str, Any]

    @field_validator("uniform", mode="before")
    @classmethod
    def _none_to_empty(cls, value: object) -> object:
        return {} if value is None else value

    def build(self, grid: Grid, forecast: Any = None, targets: Any = None) -> np.ndarray:
        return weights.uniform(grid)


class SphericalVoronoiSpec(_Spec):
    """Spherical Voronoi cell areas of the grid."""

    spherical_voronoi: dict[str, Any]

    @field_validator("spherical_voronoi", mode="before")
    @classmethod
    def _none_to_empty(cls, value: object) -> object:
        return {} if value is None else value

    def build(self, grid: Grid, forecast: Any = None, targets: Any = None) -> np.ndarray:
        return weights.spherical_voronoi(grid)


class Bbox(_Model):
    north: float
    west: float
    south: float
    east: float


class BboxSpec(_Spec):
    """Nodes inside a latitude/longitude box."""

    bbox: Bbox

    def build(self, grid: Grid, forecast: Any = None, targets: Any = None) -> np.ndarray:
        return regions.bbox(grid, **self.bbox.model_dump())


class GridSpec(_Spec):
    """Nodes of sub-grid `grid` of the target dataset (a cutout or join)."""

    grid: int

    def build(self, grid: Grid, forecast: Any = None, targets: Any = None) -> np.ndarray:
        if targets is None:
            raise ValueError(f"a target source with sub-grids is needed for the region 'grid: {self.grid}'")
        return grid.check_shape(np.asarray(targets.grid_mask(self.grid), dtype=bool), f"grid {self.grid}")


WeightsConfig = GraphAttributeSpec | SphericalVoronoiSpec | UniformSpec | FileSpec
RegionConfig = Literal["all"] | BboxSpec | GraphAttributeSpec | GridSpec | FileSpec
RegionsConfig = dict[str, RegionConfig]


def build_weights(spec: dict, grid: Grid, forecast: Any = None) -> np.ndarray:
    """(N,) float64 weights from a YAML spec (see `WeightsConfig`)."""
    return TypeAdapter(WeightsConfig).validate_python(spec).build(grid, forecast).astype(np.float64)


def build_region(spec: str | dict, grid: Grid, forecast: Any = None, targets: Any = None) -> np.ndarray:
    """(N,) boolean mask from a YAML spec: `all` or one of `RegionConfig`."""
    if spec == "all":
        return regions.all(grid)
    return TypeAdapter(RegionConfig).validate_python(spec).build(grid, forecast, targets).astype(bool)


class PerDataset(_Model):
    """A block given once per dataset, `datasets: {name: block}`, as anemoi-inference's own per-dataset config
    entries are; a block that is not in this form is shared by every dataset."""

    def value(self, dataset: str) -> Any:
        """The block of `dataset`."""
        return self.datasets[dataset]

    def names(self) -> list[str]:
        """The dataset names the block names."""
        return list(self.datasets)


class DatasetsTargets(PerDataset):
    datasets: dict[str, TargetsConfig] = Field(min_length=1)


class DatasetsVariables(PerDataset):
    datasets: dict[str, list[str]] = Field(min_length=1)


class DatasetsWeights(PerDataset):
    datasets: dict[str, WeightsConfig] = Field(min_length=1)


class DatasetsRegions(PerDataset):
    datasets: dict[str, RegionsConfig] = Field(min_length=1)


def per_dataset(block: Any, names: list[str], what: str) -> dict[str, Any]:
    """`block` for each of `names`: one block shared by every dataset, or the `datasets:` mapping, which must name
    every dataset the run scores and no other (anemoi-inference's all-or-nothing rule).

    `names` are the datasets the run scores, which the top-level `datasets:` key may have narrowed: a block for a
    dataset that is only predicted is refused like any other unknown name."""
    if not isinstance(block, PerDataset):
        return dict.fromkeys(names, block)
    given = block.names()
    unknown = [name for name in given if name not in names]
    if unknown:
        raise ValueError(f"{what}.datasets names unknown datasets {unknown}, the run scores {names}")
    missing = [name for name in names if name not in given]
    if missing:
        raise ValueError(f"{what}.datasets is missing the datasets {missing}: give a block for every one or none")
    return {name: block.value(name) for name in names}


def config_dataset_names(config: Any) -> list[str]:
    """The dataset names the `datasets:` blocks of a config agree on, empty when none is in that form."""
    blocks = [getattr(config, key, None) for key in ("targets", "variables", "weights", "regions", "climatology")]
    found = [block.names() for block in blocks if isinstance(block, PerDataset)]
    if not found:
        return []
    first = found[0]
    for names in found[1:]:
        if set(names) != set(first):
            raise ValueError(f"the datasets: blocks name different datasets, {first} and {names}")
    return list(first)


class BinsConfig(_Model):
    """Time binning: one bin per season, month, hour or date (`time`), of the init or valid time (`by`)."""

    time: Literal["season", "month", "hour", "init_time", "none"] = "season"
    by: Literal["init_time", "valid_time"] = "init_time"

    def build(
        self, init_times: list[datetime.datetime] = (), lead_times: list[datetime.timedelta] = ()
    ) -> binning.Binning:
        """The binning object."""
        return binning.build(self.time, self.by, init_times, lead_times)


class ClimatologyConfig(_Model):
    """Climatology for the anomaly statistics: a netcdf written by `ArrayClimatology.to_netcdf`."""

    file: str


class DatasetsClimatology(PerDataset):
    datasets: dict[str, ClimatologyConfig] = Field(min_length=1)


class OutputConfig(_Model):
    path: str


class EvaluationConfig(_Model):
    """Everything `anemoi-evaluation run` needs; see `Evaluation.from_config`."""

    forecast: ForecastConfig
    targets: DatasetsTargets | TargetsConfig | None = None
    datasets: list[str] | None = None
    lead_time: datetime.timedelta
    init_times: InitTimesConfig
    variables: DatasetsVariables | list[str] | None = None
    metrics: list[str | dict[str, dict[str, Any] | None]] = ["rmse", "mae", "bias"]
    weights: DatasetsWeights | WeightsConfig | None = None
    regions: DatasetsRegions | RegionsConfig = {"global": "all"}
    bins: BinsConfig = BinsConfig()
    climatology: DatasetsClimatology | ClimatologyConfig | None = None
    output: OutputConfig | None = None
    on_missing_target: Literal["skip", "raise"] = "skip"
    include_lead_zero: bool = False
    log_level: str = "INFO"

    @field_validator("datasets")
    @classmethod
    def _check_datasets(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and not value:
            raise ValueError("datasets: must name at least one dataset of the checkpoint, or be left out")
        return value

    @field_validator("lead_time", mode="before")
    @classmethod
    def _parse_lead_time(cls, value: object) -> datetime.timedelta:
        return _positive_timedelta(value)

    @field_serializer("lead_time", when_used="json")
    def _lead_time_string(self, value: datetime.timedelta) -> str:
        return frequency_to_string(value)

    @field_validator("metrics")
    @classmethod
    def _check_metrics(cls, value: list) -> list:
        metrics_module.build(value)
        return value


def _load_yaml(path: Path) -> dict:
    with open(path) as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"config {path} must be a mapping, got {type(config).__name__}")
    return config


def _merge(base: dict, override: dict) -> dict:
    """`override` on top of `base`: mappings merge key by key in `base`'s order, anything else replaces."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_base(config: dict, directory: Path, source: str, seen: tuple[Path, ...] = ()) -> dict:
    """`config` merged on top of the `base:` file it names, recursively; a `base` is relative to the file naming it."""
    config = dict(config)
    base = config.pop("base", None)
    if base is None:
        return config
    path = Path(base)
    path = path if path.is_absolute() else directory / path
    if not path.is_file():
        raise ValueError(f"base config {path} of {source} not found")
    path = path.resolve()
    if path in seen:
        raise ValueError("base config cycle: " + " -> ".join(str(seen_path) for seen_path in (*seen, path)))
    LOG.info("%s extends %s", source, path)
    return _merge(resolve_base(_load_yaml(path), path.parent, str(path), (*seen, path)), config)


def checkpoint_dataset_arguments(checkpoint: str) -> dict[str, tuple[tuple, dict]]:
    """The `open_dataset` arguments a checkpoint records for each of its datasets, with the dataset paths it was
    trained on; a single-dataset checkpoint gives a one-entry mapping."""
    from anemoi.inference.checkpoint import Checkpoint

    metadata = Checkpoint(str(checkpoint)).multi_dataset_metadata
    arguments = {}
    for name, dataset in metadata.items():
        args, kwargs = dataset.open_dataset_args_kwargs(use_original_paths=True)
        arguments[name] = (tuple(args), dict(kwargs))
    return arguments


def _dataset_from_checkpoint(
    block: dict, checkpoint: str | None, where: str, owner: str = "forecast.anemoi_inference"
) -> dict[str, dict] | None:
    """The `block` of each of the checkpoint's datasets: `from_checkpoint` replaced by that dataset's recorded
    arguments, the rest of `block` on top. None when `from_checkpoint` is false (the block stands as it is)."""
    block = dict(block)
    source = block.pop(FROM_CHECKPOINT)
    if source is False:
        return None
    if source is True:
        if checkpoint is None:
            raise ValueError(f"{where}.from_checkpoint: true needs {owner}.checkpoint, give a checkpoint path instead")
        source = checkpoint
    if not isinstance(source, str):
        raise ValueError(f"{where}.from_checkpoint must be true, false or a checkpoint path, got {source!r}")
    resolved = {}
    for name, (args, kwargs) in checkpoint_dataset_arguments(source).items():
        if len(args) != 1 or not isinstance(args[0], dict):
            raise ValueError(
                f"checkpoint {source} records the open_dataset arguments {args} for {name!r}, only a single mapping "
                "can be reused; spell the dataset out instead"
            )
        dataset = {**args[0], **kwargs, **block}
        select = dataset.get("select")
        LOG.info(
            "%s: dataset %r recorded in %s, %s variables, start %s, end %s",
            where,
            name,
            source,
            len(select) if isinstance(select, (list, tuple, dict)) else "all",
            dataset.get("start"),
            dataset.get("end"),
        )
        resolved[name] = dataset
    return resolved


def _check_resolved(config: Any, where: str = "") -> None:
    if isinstance(config, dict):
        if FROM_CHECKPOINT in config:
            raise ValueError(
                f"from_checkpoint at {where or 'the top level'} is only resolved in "
                "forecast.anemoi_inference.input.dataset, the input.dataset of the forecast.downscaled_forecast "
                "models and targets.anemoi_dataset"
            )
        for key, value in config.items():
            _check_resolved(value, f"{where}.{key}" if where else str(key))
    elif isinstance(config, list):
        for index, value in enumerate(config):
            _check_resolved(value, f"{where}[{index}]")


def _resolve_input(inference: dict, where: str) -> dict:
    """The inference block `inference` with its `input.dataset` resolved from its own checkpoint."""
    block = inference.get("input") if isinstance(inference.get("input"), dict) else {}
    dataset = block.get("dataset") if isinstance(block.get("dataset"), dict) else {}
    if FROM_CHECKPOINT not in dataset:
        return inference
    resolved = _dataset_from_checkpoint(dataset, inference.get("checkpoint"), f"{where}.input.dataset", where)
    if resolved is None:
        block = {**block, "dataset": {key: value for key, value in dataset.items() if key != FROM_CHECKPOINT}}
    elif len(resolved) == 1:
        block = {**block, "dataset": next(iter(resolved.values()))}
    else:
        # anemoi-inference keys per-dataset run-config entries by the dataset name itself
        rest = {key: value for key, value in block.items() if key != "dataset"}
        block = {name: {**rest, "dataset": value} for name, value in resolved.items()}
    return {**inference, "input": block}


def resolve_from_checkpoint(config: dict) -> dict:
    """`config` with the dataset blocks that ask for it replaced by the checkpoint's recorded `open_dataset`
    arguments; `from_checkpoint: true` means the checkpoint of the model whose block it is in, and for the targets that
    of the `anemoi_inference` forecast or of the `downscaled_forecast`'s temporal downscaler."""
    config = dict(config)
    forecast = config.get("forecast") if isinstance(config.get("forecast"), dict) else {}
    _refuse_dashed_built_ins(forecast, ForecastConfig.model_fields, "forecast")
    inference = forecast.get("anemoi_inference") if isinstance(forecast.get("anemoi_inference"), dict) else None
    checkpoint, owner = (inference.get("checkpoint") if inference is not None else None), "forecast.anemoi_inference"
    if inference is not None:
        forecast = {**forecast, "anemoi_inference": _resolve_input(inference, owner)}
    chained = forecast.get("downscaled_forecast") if isinstance(forecast.get("downscaled_forecast"), dict) else None
    if chained is not None:
        models = {
            key: _resolve_input(chained[key], f"forecast.downscaled_forecast.{key}")
            for key in ("forecaster", "temporal_downscaler")
            if isinstance(chained.get(key), dict)
        }
        forecast = {**forecast, "downscaled_forecast": {**chained, **models}}
        checkpoint = (models.get("temporal_downscaler") or {}).get("checkpoint")
        owner = "forecast.downscaled_forecast.temporal_downscaler"
    if forecast:
        config["forecast"] = forecast
    targets = config.get("targets") if isinstance(config.get("targets"), dict) else {}
    dataset = targets.get("anemoi_dataset") if isinstance(targets.get("anemoi_dataset"), dict) else {}
    if FROM_CHECKPOINT in dataset:
        where = "targets.anemoi_dataset"
        resolved = _dataset_from_checkpoint(dataset, checkpoint, where, owner)
        if resolved is not None:
            # the targets of a run that scores a subset are the selected datasets' only; an unknown name
            # in `datasets:` is left to the build, which names the checkpoint's datasets in its message
            selected = config.get("datasets")
            if isinstance(selected, list) and any(name in resolved for name in selected):
                resolved = {name: block for name, block in resolved.items() if name in selected}
        if resolved is None:
            config["targets"] = {
                **targets,
                "anemoi_dataset": {key: value for key, value in dataset.items() if key != FROM_CHECKPOINT},
            }
        elif len(resolved) == 1:
            config["targets"] = {**targets, "anemoi_dataset": next(iter(resolved.values()))}
        else:
            config["targets"] = {"datasets": {name: {"anemoi_dataset": value} for name, value in resolved.items()}}
    _check_resolved(config)
    return config


def load_config(source: str | Path | dict | EvaluationConfig) -> EvaluationConfig:
    """Validated config from a YAML path, a dict, or an existing config; a `base:` chain and the `from_checkpoint:`
    dataset blocks are resolved first, so the returned config is the resolved one."""
    if isinstance(source, EvaluationConfig):
        return source
    if isinstance(source, (str, Path)):
        path = Path(source)
        source = resolve_base(_load_yaml(path), path.parent, str(path), (path.resolve(),))
    else:
        source = resolve_base(source, Path.cwd(), "config")
    return EvaluationConfig.model_validate(resolve_from_checkpoint(source))
