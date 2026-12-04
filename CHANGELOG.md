# Changelog

## Unreleased

### Breaking

* `spread_skill` now uses the unbiased RMSE of the ensemble mean (the WeatherBench-X `UnbiasedSpreadSkillRatio`). Merging older result files recomputes it with the new formula.
* `mae` scores the ensemble median instead of the ensemble mean, from the new statistic `absolute_median_error`,
  which replaces `absolute_error`. Values at one or two members are unchanged.
  Older result files with mae can no longer be merged or re-read.

### Features

* `forecast.anemoi_inference.member_inputs`: one anemoi-inference `input` block per member, with
  `{yyyy}`, `{mm}`, `{dd}`, `{hh}`, `{yyyymmdd}` and `{yyyymmddhh}` filled in from the init time and `{member}`
  (e.g. `{member:02}`) by the member number from 1, or one block for every member. Each
  member's prognostics, and for a checkpoint with boundary forcings (an `output_mask`) its boundaries at every
  lead time, are read from its own input (EDA members, initial conditions or boundary files per init time); the
  constant and dynamic forcings still come from `input`. The dates every anemoi-datasets member input needs
  are checked at every init time, and each input is opened once per run. Single-dataset checkpoints only.
* New time bins `bins: {time: hour}`, one per hour of day (`00` to `23`); by valid time they give the
  diurnal cycle.
* `run --member-group` spreads the members of every init time over the tasks of an `srun` or
  `torchrun` launch, one GPU each, and rank 0 writes the file the unsplit run would write, with a
  `member_ranks` attr and the timings and counters summed over the ranks. The tasks form one member
  group, not shards: init times are sharded by `--shard` or a job array, and a member-group shard
  merges like any other.
* The dry-run plan sizes the lockstep members and the ensemble scoring temporaries, and with
  `--member-group --ranks R` a rank's share of the model time and the member exchange.
* A run warns when the targets describe a scored variable differently than the checkpoint: units, time
  processing, accumulation period or type of level, as anemoi-transform compares them. The result file
  records each variable's accumulation `period` next to `param` and `level`, and `merge` refuses inputs
  whose `param`, `level` or `period` disagree.
* A forecast source from another package can be named in the YAML config, `forecast: {name: kwargs}`, once
  the package registers it under the entry-point group `anemoi.evaluation.forecasts`. The CLI runs, shards,
  plans and merges it like a built-in source, and the result records its name in `forecast` and the
  plugin's version in `package_versions`.

### Fixes

* A forecast source that shares no dataset, given from Python without `targets.anemoi_dataset`, is refused
  with a message naming the block to give instead of an `AttributeError`.
* `spherical_voronoi` weights work with anemoi-graphs main, where `compute_area_weights` became private, as well
  as with earlier releases.

### Fixes

* The init-time check no longer requires the boundary-forcing dates of a checkpoint without an `output_mask`:
  anemoi-inference builds no boundary-forcing providers for it and never reads that input, so a rollout longer
  than the `input` dataset's last date was refused for nothing.

### Changes

* A forecast source's `provenance()` and `stats` items that a result attr cannot hold, or that name an attr
  the evaluation writes itself, are left out of the result with a warning, also for sources given from
  Python. Before, they failed the write or overrode the evaluation's attrs, and a `stats` value that is not
  an integer was converted.
* The node reduction and the ensemble mean are taken one variable at a time. Results differ from 0.4.0
  in the last float64 bits, and files of both versions still merge.

## 0.4.0 — 2026-11-18

Offset forecasters and, for now between analysis bounds, temporal downscalers are scored, and the
score catalogue gains SEDI, ROC, relative economic value and other derived scores. Results of
existing configs are unchanged.

### Breaking

* anemoi-inference 0.12 or later is required.
* The `ForecastSource` protocol gains `model_calls(lead_time)`; sources built on `ForecastSourceBase`
  inherit a default.

### Features

* New metrics `error_std` (the error standard deviation) and `activity_ratio` (the forecast against the
  observed anomaly activity, with a climatology like `acc`).
* New contingency scores `pofd`, `sedi`, `odds_ratio`, `orss` and `f1`, configured with a label and a
  threshold map like `csi`. The first four store a new `correct_negative_<label>` sum; the existing scores
  and their sums are unchanged.
* New ROC metrics `roc_pod` and `roc_pofd` on the `probability` axis, and their area
  `roc_area`, from the reliability level sums.
* New metric `rev`, the relative economic value over a configured `cost_loss` list, written on a
  `cost_loss` axis.
* Offset forecasters are scored at the lead times of their own output offsets and rollout shift, and
  the init-time check reads the dates of their input offsets. The dry-run plan lists the offsets.
* Temporal downscalers are scored, for now between analysis bounds: an init time is the window's left bound
  and `lead_time` the window. Forecast bounds, a downscaler after a forecaster, are planned. Needs anemoi-inference 0.13 or later.
* New `linear_interpolation` forecast source, the downscaler baseline. A run warns when a downscaler's
  targets are opened with `interpolate_frequency`.

### Fixes

* Runs on anemoi-inference 0.13 and later, where `create_input_state` takes `dates=`, as well as on 0.12.
* A checkpoint saved without its training graph (anemoi-core's trimmed inference checkpoints) no longer fails
  with `'NoneType' object is not subscriptable`: the default weights fall back from `area_weight` to
  `spherical_voronoi` with a warning, and an explicit `graph_attribute` raises `MissingGraphError` naming it.
* Checkpoints of a task not supported yet (autoencoder, temporal downscaler trained on forecast trajectories,
  ...) are refused at construction with a message naming the task, instead of failing mid-run.
  `patch_metadata` can override the task.
* A checkpoint whose timing anemoi-core cannot produce (hand-edited or patched offsets) is refused at
  construction.
* A runner that does not fit the checkpoint's task is refused at construction, naming the `runner:` to set.
* The refusal of downscaling checkpoints no longer claims that anemoi-inference cannot run them.

## 0.3.0 — 2026-09-17

Checkpoints trained on multiple datasets, scored as one evaluation per dataset that share the
model rollout; single-dataset runs are unchanged.

### Breaking

* `config.checkpoint_dataset_arguments` returns one `open_dataset` argument set per dataset.
* `Evaluation.from_config` returns a `MultiEvaluation` for a checkpoint trained on multiple datasets.
* `output.path` must not contain `{dataset}` on a single-dataset run.

### Features

* Checkpoints trained on multiple datasets are scored: one evaluation per dataset, sharing one
  runner and one rollout, each with its own targets, variables, weights, regions, climatology and
  result file. Single-dataset runs are unchanged.
* `targets`, `variables`, `weights`, `regions` and `climatology` accept a `datasets:` mapping
  keyed by the checkpoint's dataset names, and `from_checkpoint:` resolves per dataset.
* `output.path` takes a `{dataset}` placeholder, required by a multi-dataset run; `merge` refuses
  results of different datasets.
* Checkpoints whose datasets disagree on the timing, and downscaling checkpoints whose model does
  not decode every dataset, are refused with a message naming the problem.
* A top-level `datasets:` key scores a subset of a multi-dataset checkpoint's datasets; the model
  still predicts every dataset, the skipped ones simply get no targets, no aggregator and no
  result file. Selecting one dataset gives an ordinary single-dataset run, whose result names the
  dataset it scored.

### Fixes

* `tools/inspect_results.py` compares the zero lead time with a unit, as numpy 2.5 requires.

## 0.2.0 — 2026-09-17

Categorical, calibration and reliability scores, all stored as additive per-element sums, so
sharding, `merge` and the existing metrics are unchanged. Verified on real deterministic and
ensemble checkpoints against numpy float64 references.

### Features

* Categorical scores (`pod`, `far`, `csi`, `ets`, `frequency_bias`, `hss`, `pss`) and probabilistic
  scores (`brier`, `bss`, `event_frequency`) at per-variable thresholds with a user-given label,
  for example `{csi: {label: heavy, thresholds: {tp: 0.005}}}`, written as `csi_heavy`. The
  contingency scores binarise the ensemble mean; `brier` and `bss` are what compares a
  deterministic checkpoint with an ensemble one.
* Variables a threshold map does not name read as NaN for that label; a variable the run does not
  have is an error at construction.
* `rank_histogram`, on an extra `rank` axis, and `outlier_fraction`. Ties are spread
  deterministically over the bins the target could occupy, with no seed.
* The reliability diagram of a label: `reliability` and `forecast_frequency` on an extra
  `probability` axis, and `brier_reliability`, `brier_resolution`, `brier_uncertainty`, which add
  up to the Brier score. The bins are the `M + 1` probability levels an `M`-member ensemble can
  produce, so there are no bin edges to configure; coarser diagrams can be derived from a result
  file.
* Refused at config load: duplicate metric names, one label with different thresholds, and
  malformed metric specs (previously a traceback).
* A metric may learn the run's ensemble size and declare an extra output dimension; the stored
  state is unchanged.

## 0.1.0 — 2026-09-16

First release of anemoi-evaluation: in-memory evaluation of anemoi forecasts in the spirit of
WeatherBench-X. Forecasts are produced on the fly by anemoi-inference and scored on the GPU
step by step against targets from an anemoi-datasets zarr; forecast fields never touch disk and
the output is one small netcdf of aggregated statistics.

### Features

* Statistics accumulated as float64 sums per (lead time, time bin, variable, region), metrics
  derived from the means: RMSE, MAE, bias, member RMSE and MAE, CRPS for any `alpha` (standard
  and fair), spread, spread-skill, ACC against a climatology.
* Ensembles as lockstep rollouts of one runner, reseeded per member and model call; the computed
  forcings are shared across members and init times through a host cache (`forcings_cache_bytes`).
* Multi-step-output models scored per output time; optional lead-0 scoring from the initial
  state.
* Sharding over init times (`--shard i/n`, Slurm job steps and job arrays); `merge` validates
  that the inputs are the complete `0..n-1` shards of one run, or merges an incomplete set with
  `--partial`.
* Target prefetch on a worker thread with an optional decoded-row cache.
* `--dry-run` plans a run without loading the model and, with `--step-time`, estimates model
  time, wall time and GPU-hours.
* YAML configuration validated with pydantic: `base:` merges a config on top of another one,
  `from_checkpoint` stands for the `open_dataset` arguments the checkpoint records. A Python API
  exposes the same objects.
* Small source protocols for forecasts, targets and climatologies; persistence baseline,
  in-memory climatology and fakes included.
* Result files record the resolved config, package versions, checkpoint ids, init times, GPU
  model, inference chunk counts, forcings cache counters and timings.
* Processor chunks default to 1 at inference when `ANEMOI_INFERENCE_NUM_CHUNKS` is set and
  `ANEMOI_INFERENCE_NUM_CHUNKS_PROCESSOR` is not: chunking the processor costs time and saves no
  memory.

### Validation

Validated on 1 km stretched-grid GraphTransformer checkpoints (1.7M nodes; deterministic,
ensemble and hourly multi-step-output) on one A100 against numpy float64 references, with
sharded runs bit-exact against unsharded ones. See `docs/benchmarks.md`.
