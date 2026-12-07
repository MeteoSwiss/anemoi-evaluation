"""A temporal downscaler after a forecaster: the forecaster runs in a worker process, the downscaler in this one."""

from __future__ import annotations

import datetime
from collections.abc import Iterator
from collections.abc import Sequence

import numpy as np
import torch
from anemoi.transform.variables import Variable
from anemoi.utils.dates import frequency_to_string

from anemoi.evaluation.frame import Frame
from anemoi.evaluation.frame import Grid
from anemoi.evaluation.sources.anemoi_inference import InferenceForecastSource
from anemoi.evaluation.sources.base import ForecastSourceBase
from anemoi.evaluation.sources.base import compare_variables
from anemoi.evaluation.sources.base import select_variables
from anemoi.evaluation.sources.forecast_worker import DEFAULT_FACTORY
from anemoi.evaluation.sources.forecast_worker import ForecastWorker
from anemoi.evaluation.sources.forecast_worker import WorkerError
from anemoi.evaluation.sources.temporal_downscaler import bound_variables

FORECASTER_TASKS = ("forecaster", "offset-forecaster")


class DownscaledForecastSource(ForecastSourceBase):
    """A downscaler's frames over windows bounded by a forecaster's states; at a right bound the variables of
    `downscaled_at_boundary` are the downscaler's and the others the forecaster's."""

    temporal_downscaling = True
    has_graph = True

    def __init__(
        self,
        forecaster: dict,
        temporal_downscaler: dict,
        downscaled_at_boundary: Sequence[str],
        members: int = 1,
        worker_factory: str = DEFAULT_FACTORY,
    ) -> None:
        forecaster, temporal_downscaler = dict(forecaster), dict(temporal_downscaler)
        for where, block in (("forecaster", forecaster), ("temporal_downscaler", temporal_downscaler)):
            if "members" in block:
                raise ValueError(f"{where}.members: set members once, for the downscaled forecast")
        self._config = {
            "forecaster": dict(forecaster),
            "temporal_downscaler": dict(temporal_downscaler),
            "downscaled_at_boundary": list(downscaled_at_boundary),
            "members": members,
        }
        self.members = members
        self.downscaled_at_boundary = list(downscaled_at_boundary)
        checkpoint = str(forecaster.get("checkpoint"))
        launcher = [str(arg).replace("{checkpoint}", checkpoint) for arg in forecaster.pop("launcher", [])]
        self.downscaler = InferenceForecastSource(members=members, **temporal_downscaler)
        try:
            self._check_downscaler()
            self.worker = ForecastWorker({**forecaster, "members": members}, launcher, worker_factory)
        except BaseException:
            self.downscaler.close()
            raise
        try:
            self._check_forecaster()
        except BaseException:
            self.close()
            raise
        self._leads: dict[datetime.timedelta, tuple[list[datetime.timedelta], int]] = {}

    def _check_downscaler(self) -> None:
        downscaler = self.downscaler
        if downscaler.task != "temporal-downscaler":
            raise ValueError(f"temporal_downscaler: the checkpoint's task is {downscaler.task!r}")
        if downscaler.multi_dataset:
            raise ValueError(
                f"temporal_downscaler: the datasets {downscaler.dataset_names}, only one is supported so far"
            )
        self.window = downscaler.window
        self.right_output = self.window in downscaler.window_leads
        self.dataset_name = downscaler.dataset_name
        self.prognostic = bound_variables(downscaler.runner, self.dataset_name)
        unknown = [name for name in self.downscaled_at_boundary if name not in downscaler.variables]
        if unknown:
            raise ValueError(f"downscaled_at_boundary: the downscaler does not predict {unknown}")
        if self.downscaled_at_boundary and not self.right_output:
            raise ValueError(
                "downscaled_at_boundary must be [] for a downscaler without an output at its right bound "
                f"({frequency_to_string(self.window)}): every variable there is the forecaster's"
            )

    def _check_forecaster(self) -> None:
        info = self.worker.info
        if info["task"] not in FORECASTER_TASKS:
            raise ValueError(f"forecaster: the checkpoint's task is {info['task']!r}")
        try:
            Grid(self.worker.latitudes, self.worker.longitudes).check_compatible(self.downscaler.grid)
        except ValueError as error:
            raise ValueError(f"the forecaster's and the downscaler's grids differ: {error}") from None
        missing = [name for name in self.prognostic if name not in info["prognostic"]]
        if missing:
            raise ValueError(
                f"the downscaler reads {missing} at its bounds, which are not prognostic in the forecaster"
            )
        self.forecaster_variables = info["variables"]
        recorded = {name: Variable.from_dict(name, entry) for name, entry in info["recorded"].items()}
        at_boundary = [
            name
            for name in self.downscaler.variables
            if name in self.forecaster_variables and name not in self.downscaled_at_boundary
        ]
        differ, _ = compare_variables(recorded, self.downscaler.recorded_variables(), at_boundary)
        if differ:
            described = "; ".join(f"{', '.join(names)}: {reason}" for reason, names in differ.items())
            raise ValueError(
                "the forecaster and the downscaler describe these variables differently (forecaster vs downscaler): "
                f"{described}; add them to downscaled_at_boundary"
            )

    @property
    def grid(self) -> Grid:
        """The downscaler's grid."""
        return self.downscaler.grid

    @property
    def grid_indices(self) -> object:
        """The downscaler's grid indices."""
        return self.downscaler.grid_indices

    @property
    def variables(self) -> list[str]:
        """The downscaler's variables that are delivered at every lead time."""
        boundary = set(self.downscaled_at_boundary) | set(self.forecaster_variables)
        return [name for name in self.downscaler.variables if name in boundary]

    @property
    def device(self) -> torch.device:
        """The downscaler's device."""
        return self.downscaler.device

    @property
    def frames_per_pass(self) -> int:
        """Frames per downscaler call."""
        return len(self.downscaler.window_leads)

    def _schedule(self, lead_time: datetime.timedelta) -> tuple[list[datetime.timedelta], int]:
        if lead_time not in self._leads:
            if lead_time <= datetime.timedelta(0) or lead_time % self.window:
                raise ValueError(
                    f"the lead time must be a positive multiple of the downscaler's window "
                    f"{frequency_to_string(self.window)}, got {frequency_to_string(lead_time)}"
                )
            answer = self.worker.call("lead_times", lead_time=lead_time.total_seconds())
            available = {datetime.timedelta(seconds=lead) for lead in answer["lead_times"]}
            windows = lead_time // self.window
            bounds = [k * self.window for k in range(1, windows + 1)]
            missing = [frequency_to_string(bound) for bound in bounds if bound not in available]
            if missing:
                raise ValueError(f"the forecaster has no output at the window bounds {missing}")
            leads = {k * self.window + lead for k in range(windows) for lead in self.downscaler.window_leads}
            self._leads[lead_time] = (sorted(leads | set(bounds)), answer["model_calls"] + windows)
        return self._leads[lead_time]

    def lead_times(self, lead_time: datetime.timedelta) -> list[datetime.timedelta]:
        """Every downscaler output and window bound up to `lead_time`, a multiple of the window."""
        return list(self._schedule(lead_time)[0])

    def model_calls(self, lead_time: datetime.timedelta) -> tuple[int, datetime.timedelta]:
        """The forecaster's calls plus one downscaler call per window."""
        return self._schedule(lead_time)[1], lead_time

    def check_init_times(self, init_times: list[datetime.datetime], lead_time: datetime.timedelta) -> None:
        """The forecaster's inputs, and the downscaler's at every window."""
        dates = [date.isoformat() for date in init_times]
        self.worker.call("check_init_times", init_times=dates, lead_time=lead_time.total_seconds())
        starts = {date + k * self.window for date in init_times for k in range(lead_time // self.window)}
        self.downscaler.check_init_times(sorted(starts), self.window)

    def frames(
        self,
        init_time: datetime.datetime,
        lead_time: datetime.timedelta,
        variables: list[str],
        device: torch.device,
    ) -> Iterator[Frame]:
        """One frame per lead time: the downscaler's, with the forecaster's variables at the right bounds."""
        variables = list(variables)
        select_variables(variables, self.variables)
        self._schedule(lead_time)
        windows = lead_time // self.window
        prognostic, name = self.prognostic, self.dataset_name
        from_forecaster = [v for v in variables if not self.right_output or v not in self.downscaled_at_boundary]
        requested = prognostic + [v for v in from_forecaster if v not in prognostic]
        columns = [requested.index(v) for v in from_forecaster]
        targets = [variables.index(v) for v in from_forecaster]
        left, window = None, 0
        for lead, _, data in self.worker.frames(init_time, lead_time, requested, initial=prognostic):
            if lead == datetime.timedelta(0):
                left = data
                continue
            if lead % self.window:
                continue
            window += 1
            start = init_time + (window - 1) * self.window
            bounds = [
                {name: {v: np.stack([left[m, i], data[m, i]]) for i, v in enumerate(prognostic)}}
                for m in range(self.members)
            ]
            stream = self.downscaler._window_frames(
                start, self.window, {name: variables}, device, bounds=bounds, seeding=(init_time, -window)
            )
            for frames in stream:
                frame = frames[name]
                values = frame.data
                if frame.lead_time == self.window and columns:
                    values[:, targets] = torch.from_numpy(data[:, columns]).to(device)
                offset = (window - 1) * self.window + frame.lead_time
                yield Frame(init_time, offset, frame.valid_time, variables, values)
            if not self.right_output:
                values = torch.from_numpy(data[:, columns]).to(device)
                yield Frame(init_time, window * self.window, init_time + window * self.window, variables, values)
            left = data
        if window != windows:
            raise RuntimeError(f"the forecaster gave {window} of the {windows} window bounds at {init_time}")

    def graph_node_attribute(self, name: str, nodes: str = "data") -> np.ndarray:
        """A node attribute of the downscaler's graph."""
        return self.downscaler.graph_node_attribute(name, nodes)

    def dataset_args_kwargs(self) -> tuple[tuple, dict]:
        """The downscaler's dataset, for the targets."""
        return self.downscaler.dataset_args_kwargs()

    def variable_info(self, name: str) -> dict:
        """The downscaler's `param` and `level` of a variable."""
        return self.downscaler.variable_info(name)

    def recorded_variables(self) -> dict:
        """The downscaler's recorded variables."""
        return self.downscaler.recorded_variables()

    def provenance(self) -> dict:
        """The downscaler's provenance, and the forecaster's prefixed `forecaster_`."""
        try:
            forecaster = self.worker.call("provenance")["provenance"]
        except (WorkerError, OSError):
            forecaster = {"checkpoint": str(self._config["forecaster"].get("checkpoint"))}
        attrs = {**self.downscaler.provenance(), **{f"forecaster_{key}": value for key, value in forecaster.items()}}
        attrs["forecaster_anemoi_models"] = self.worker.info["anemoi_models"]
        return attrs

    @property
    def stats(self) -> dict[str, int]:
        """The downscaler's counters."""
        return self.downscaler.stats

    def describe(self) -> dict:
        """The downscaler's facts, with the forecaster's under `forecaster`."""
        return {
            **self.downscaler.describe(),
            "source": "downscaled_forecast",
            "forecaster": self.worker.info["describe"],
            "downscaled_at_boundary": list(self.downscaled_at_boundary),
        }

    def to_config(self) -> dict:
        """The `forecast:` block that rebuilds this source."""
        return {"downscaled_forecast": self._config}

    def close(self) -> None:
        """Stop the forecaster's worker and release the downscaler."""
        worker = getattr(self, "worker", None)
        if worker is not None:
            worker.close()
        if self.downscaler.runner is not None:
            self.downscaler.close()
