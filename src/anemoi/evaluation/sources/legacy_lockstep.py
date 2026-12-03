"""Compatibility with anemoi-inference releases that have no `Runner.run_members`.

`InferenceForecastSource` runs its members through `Runner.run_members` when the runner has it. With an older
anemoi-inference it falls back to the loops below: the evaluation's own lockstep loops of 0.4.0, unchanged. They
advance one `run()` per member and reseed the global RNG with `member_seed` before the `next()` that makes a model
call, which gives the same members as `run_members`.

Delete this module and the two `hasattr(self.runner, "run_members")` switches in `anemoi_inference.py` once the
minimum anemoi-inference has `run_members`.
"""

from __future__ import annotations

import datetime
import functools
import itertools
import logging
from collections.abc import Iterator
from collections.abc import Mapping
from importlib.metadata import version
from typing import TYPE_CHECKING

import torch

from anemoi.evaluation.sources.base import select_variables
from anemoi.evaluation.sources.temporal_downscaler import window_input_state

if TYPE_CHECKING:
    from anemoi.evaluation.frame import Frame
    from anemoi.evaluation.sources.anemoi_inference import InferenceForecastSource

LOG = logging.getLogger(__name__)


@functools.cache
def warn_legacy_lockstep() -> None:
    """Say once per process that the members run through the legacy loops."""
    LOG.warning(
        "anemoi-inference %s has no Runner.run_members: the members run through the evaluation's legacy lockstep "
        "loop, which later releases of anemoi-evaluation will drop",
        version("anemoi-inference"),
    )


def legacy_multi_frames(
    source: InferenceForecastSource,
    init_time: datetime.datetime,
    lead_time: datetime.timedelta,
    variables: Mapping[str, list[str]],
    device: torch.device,
) -> Iterator[dict[str, Frame]]:
    """`multi_frames` of a forecaster, without `Runner.run_members`."""
    from anemoi.evaluation.sources.anemoi_inference import member_seed

    warn_legacy_lockstep()
    names = list(variables)
    for name in names:
        select_variables(list(variables[name]), source.datasets[source._resolve_dataset(name)].variables)
    states = {name: source._initial_state(name, init_time) for name in source.dataset_names}
    source.runner.reference_date = None
    # The runner enters inference mode inside each generator; interleaved generators exit out of
    # order, so this outer guard is what restores the caller's mode.
    with source._quiet(), torch.inference_mode():
        members = source._member_indices()
        generators = [source.runner.run(input_states=states, lead_time=lead_time, return_numpy=False) for _ in members]
        # reseeded before the `next()` that makes a call; every yielded step must be the scheduled one
        schedule = source.rollout_schedule(lead_time)
        try:
            for step_index in itertools.count():
                outputs = []
                call, lead = schedule[step_index] if step_index < len(schedule) else (None, None)
                new_call = call is not None and (step_index == 0 or schedule[step_index - 1][0] != call)
                for member, generator in zip(members, generators):
                    if new_call:
                        torch.manual_seed(member_seed(source.seed, init_time, member, call))
                    outputs.append(next(generator, None))
                if all(output is None for output in outputs) and lead is None:
                    return
                if any(output is None for output in outputs):
                    raise RuntimeError(f"members out of step, or fewer outputs than scheduled, at {init_time}")
                step, date = outputs[0][names[0]]["step"], outputs[0][names[0]]["date"]
                if any(output[names[0]]["step"] != step for output in outputs):
                    raise RuntimeError(f"members out of step at {init_time} + {step}")
                if lead is None:
                    raise RuntimeError(f"the runner yielded more outputs than scheduled at {init_time} + {step}")
                if step != lead:
                    raise RuntimeError(f"the runner yielded step {step} at {init_time}, lead time {lead} was due")
                yield source._frames(init_time, step, date, variables, outputs, device)
        finally:
            for generator in generators:
                generator.close()
            source._initial = {}


def legacy_window_frames(
    source: InferenceForecastSource,
    init_time: datetime.datetime,
    lead_time: datetime.timedelta,
    variables: Mapping[str, list[str]],
    device: torch.device,
) -> Iterator[dict[str, Frame]]:
    """`_window_frames` of a temporal downscaler, without `Runner.run_members`. The runner yields the left bound
    first when it writes the initial state (no model call), so a member is reseeded before every `next()` until
    its first output."""
    from anemoi.evaluation.sources.anemoi_inference import member_seed

    warn_legacy_lockstep()
    names = list(variables)
    for name in names:
        select_variables(list(variables[name]), source.datasets[source._resolve_dataset(name)].variables)
    leads = source.lead_times(lead_time)
    states = {
        name: window_input_state(source.runner, name, init_time, source.window, source._window_constants)
        for name in source.dataset_names
    }
    source.runner.reference_date = None
    with source._quiet(), torch.inference_mode():
        members = source._member_indices()
        generators = [
            source.runner.run(input_states=states, lead_time=source.window, return_numpy=False) for _ in members
        ]
        called, yielded = [False] * len(members), []
        try:
            while True:
                outputs = []
                for local, (member, generator) in enumerate(zip(members, generators)):
                    if not called[local]:
                        torch.manual_seed(member_seed(source.seed, init_time, member, 0))
                    output = next(generator, None)
                    if output is not None and output[names[0]]["step"] > datetime.timedelta(0):
                        called[local] = True
                    outputs.append(output)
                if all(output is None for output in outputs):
                    break
                if any(output is None for output in outputs):
                    raise RuntimeError(f"members out of step at {init_time}")
                first = outputs[0][names[0]]
                step, date = first["step"], first["date"]
                if any(output[names[0]]["step"] != step for output in outputs):
                    raise RuntimeError(f"members out of step at {init_time} + {step}")
                if step == datetime.timedelta(0) or first.get("temporally_downscaled") is False:
                    continue  # the left bound, an input
                if step not in leads:
                    raise RuntimeError(f"the runner yielded {step} at {init_time}, not a lead of the window")
                yielded.append(step)
                yield source._frames(init_time, step, date, variables, outputs, device)
        finally:
            for generator in generators:
                generator.close()
    if yielded != leads:
        raise RuntimeError(f"the runner yielded the steps {yielded} at {init_time}, the window's leads are {leads}")
