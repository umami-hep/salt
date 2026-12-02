# Data modules

**`SaltDataModule`** (`salt/data/datamodule.py:119`) is the Lightning
`LightningDataModule` salt provides: you configure it under `data:`, but you
never subclass it. **`SaltDatasetModule`** (`salt/data/base.py:106`) is the
base class of the things you put *inside* it, listed under `data.modules`.
Neither name appears anywhere else in the docs before this page.

## `SaltDataModule`

This symbol has zero documentation coverage in the tree before this page.

**What it is required to do.** Turn the configured `data.modules` dict into
per-stage dataloaders. The `modules:` dict must contain exactly one `Reader`
prototype plus any number of processors, or construction raises `ConfigError`
(the `SaltDatasetModule` type check at `salt/data/datamodule.py:238`, the
single-`Reader` guard at `:247`). A `None` entry deletes a module, which is
how a config layered with `--config` removes something an earlier layer
added.

**Constructor kwargs**, from the class docstring:

| kwarg | Meaning |
|---|---|
| `modules` | dataset modules by instance name; exactly one `Reader` plus any processors |
| `train_file` / `val_file` / `test_file` | per-stage source path (a wildcard filename makes `H5StructuredReader` build a VDS in `prepare`) |
| `batch_size` | rows per contiguous batch slab, default 1000 |
| `num_workers` | dataloader worker processes, default 0 |
| `num_train` / `num_val` / `num_test` | row counts per stage; `-1` means all |
| `test_suff` | suffix appended to the eval-file `{sample}` name by the writer callback |
| `move_files_temp` | opt-in staging root (e.g. `/dev/shm/<user>/tmp`); when set, `setup('fit')` restages the fit reader's files there and `teardown('fit')` removes the root; `None` leaves the read path byte-identical |
| `sinks` | per-mode model-boundary demand (`inputs.*` / `masks.*` / `labels.*` / `meta.rows` keys); usually set later via `set_sinks`, not at construction |
| `pin_memory` | pin host memory for faster GPU transfer, default `True` |
| `persistent_workers` | keep worker processes (and their H5 handles) alive between epochs, default `True` |
| `prefetch_factor` | batches prefetched per worker; `None` derives it from the map-style or streaming path |
| `multiprocessing_context` | worker start method (`fork` / `spawn` / `forkserver`) |
| `seed` | base augmentation seed for non-worker reads, default 42 |
| `debug` | enable the boundary non-aliasing assertion |
| `iterable` | build the streaming `IterableSaltDataset` instead of the map-style `SaltDataset`, default `False` |
| `block_rows` | rows per reader call when `iterable`, default 16,384 |
| `interleave_block` | rows per turn of the per-shard sample round robin when `iterable`, default 1 |
| `max_live_streams` | samples holding a resident block at once when `iterable`, default 2 |
| `manifest` | `CorpusManifest` path(s), required when `iterable`; a mapping gives one path per stage |
| `shuffle_stream` | shuffle block order and within-batch row order on the fit streaming loader, default `True` |
| `batch_transforms` | training-time augmentations that see every stream of a batch right after it is read, such as [`salt.data.SignFlip`](../configuration.md#sign-flip-augmentation); fit split only |

The streaming-specific kwargs (`iterable`, `block_rows`, `interleave_block`,
`max_live_streams`, `manifest`, `shuffle_stream`) are covered in full in
[`streaming.md`](../streaming.md); this table gives their one-line meaning
only.

```yaml
data:
  train_file: /data/train_*.h5
  val_file: /data/val.h5
  batch_size: 2000
  num_workers: 8
  modules:
    reader:
      class_path: salt.data.H5StructuredReader
      init_args: {groups: {jets: {global_object: true}, tracks: {global_object: false}}}
    features:
      class_path: salt.data.Features
      init_args: {variables: {jets: [pt, eta], tracks: [dphi, deta]}}
    labels:
      class_path: salt.data.Labels
```

`train_file`/`val_file`/`test_file` are the legacy per-stage source kwargs,
still accepted but superseded by `salt.data.InputSamples`
(`data.modules.input_samples`): when no `InputSamples` is configured,
`SaltDataModule` synthesises an implicit one from them (plus
`num_train`/`num_val`/`num_test`); see [the minimum graph that
compiles](../configuration.md#the-minimum-graph-that-compiles) for the
equivalent config written the current way.

## `SaltDatasetModule`

This symbol has zero documentation coverage in the tree before this page.

**What it is required to be.** The base of every data-graph participant. It
supplies `name` (the `GraphModule` protocol member) and the abstract
`declare_io`, plus the optional `bind` hook covered below. In practice you
almost never subclass `SaltDatasetModule` directly; you subclass `Reader` or
`Processor` (both below), which already implement the parts every reader or
every processor needs.

### `declare_io(self, mode: Mode) -> IO`

`salt/data/base.py:120`, `@abstractmethod`

**When salt calls it.** Once per mode, during the declare phase, before any
data file is opened, exactly like the model-side method of the same name.

**What you are required to do.** Return the bundle keys this module reads
and writes in `mode`, as a pure function of config. A `Reader` requires
nothing (`requires={}`) and produces `raw.<stream>`, `masks.<stream>` and
`meta.rows` only; it never produces `inputs.*`
(`salt/data/readers/reader.py:403-416`,
`salt/data/readers/uproot_reader.py:224-235`). `salt.data.Features` is the
only shipped producer of `inputs.<stream>`
(`salt/data/processors/features.py:79-91`); a normaliser or embed requiring
`inputs.*` with no `Features` in `data.modules` fails with
`ConnectivityError`. A `Processor` both requires and produces.

**What you must not do.** Do not open a data file, make a network call, or
build a numpy array here.

**Minimal snippet:**

```python
def declare_io(self, mode: Mode) -> IO:
    del mode
    requires = {"raw.jets": TensorSpec(kind="data", fields=("pt", "eta"))}
    produces = {"inputs.jets": TensorSpec(dtype="float32", kind="data", fields=("pt", "eta"))}
    return IO(requires=unflatten_spec(requires), produces=unflatten_spec(produces))
```

**Read as a real example:** `H5StructuredReader.declare_io`
(`salt/data/readers/reader.py:403`) is a source node (`requires={}`);
`Features.declare_io` (`salt/data/processors/features.py:79`) and
`Labels.declare_io` (`salt/data/processors/labels.py:107`) both require and
produce.

**Declaring a width you can only learn from the file.** `declare_io` runs
before any data file is opened, which raises a real question for a
self-describing format: how do you declare a stream's width or column list
when the only place that information lives is the file itself? Two answers,
both used by shipped modules:

- Take the column list as an `init_arg`. `Features(variables={stream:
  [names]})` is the pattern: the config states the columns explicitly, and
  `declare_io` builds the `fields` tuple from `self.variables` with no file
  access at all.
- Omit `fields` and declare a concrete last dimension instead, when you know
  the width but not the column names.

Do not declare `TensorSpec(fields=())` and expect an error to catch a
mistake later. It is accepted silently
(`salt/graph/spec.py:257-299`): the length check there only fires when the
last dim is a concrete `int` (`:295-298`), and a `shape=None` spec skips it
entirely. `bind` then resolves that stream's width to **zero**: with no
shape observation to bind a width, the declared column count becomes the
width (`salt/model/bind.py:150-153`), and an empty `fields` tuple has a
column count of zero. The model builds without complaint and is wrong, and
nothing downstream raises to say so.

### `bind`

`bind(self, ctx: WorkerCtx) -> None`, `salt/data/base.py:123`

**When salt calls it.** Once per (worker process, plan), by `SaltDataset`,
before the first batch that worker reads.

**What you are required to do.** Only implement this if the module needs
per-worker setup: opening a file handle, allocating a reusable buffer. The
default is a no-op. This is **the only place a data module may touch data
files at serving time**. Anything reading from disk once training has
started belongs here, not in `read` or `process`, unless it is reading via a
handle this method already opened.

**What you must not do.** Do not build a `torch.nn` layer here; that is the
model-side `bind`'s job, not this one, and the two are otherwise unrelated
despite the shared name (see the disambiguation box at the [bottom of this
page](#model-side-bind-vs-data-side-bind)).

**`WorkerCtx` fields** (`salt/data/base.py:86`), the argument this `bind`
receives:

| Field | Meaning |
|---|---|
| `mode` | the plan's primary mode for this worker |
| `read_fields` | the demand-narrowed per-stream read set, `{stream: {field: demanding module name}}` |
| `seed` | the per-worker seed, for read-time augmentations |
| `worker_id` | this worker's index, default 0 |
| `num_workers` | total worker count, default 0 |
| `step` | this module's own compiled plan step, or `None`; wildcard producers such as `Labels` use it to learn their narrowed key set |

**Minimal snippet:**

```python
def bind(self, ctx: WorkerCtx) -> None:
    self._handle = h5py.File(self.filename, "r")
    self._rng = np.random.default_rng(ctx.seed)
```

**Read as a real example:** `H5StructuredReader.bind`
(`salt/data/readers/reader.py:517`) opens the file handle and allocates
demand-narrowed per-group buffers; `Labels.bind`
(`salt/data/processors/labels.py:140`) uses `ctx.step` to learn which
`labels.<stream>.<field>` keys it was narrowed to, with no file I/O at all.

!!! note "Two different `bind` methods"

    Data-side: `bind(self, ctx: WorkerCtx) -> None` (`SaltDatasetModule`,
    `salt/data/base.py:123`). Model-side:
    `bind(self, schema: ResolvedSchema) -> None` (`SaltModelModule`,
    `salt/model/base.py:75`, see [`model.md#bind`](model.md#bind)). They take
    different arguments, run at different times, and a module is only ever
    one kind or the other.

### `read_fields(self, step: PlanStep) -> dict[str, dict[str, str]]`

`salt/data/base.py:130`

The default derives each stream's demanded fields from this module's bound
`raw.<stream>` requires, so most modules never override it. Override only
when the field demand is knowable only after narrowing a wildcard produce:
`Labels.read_fields` (`salt/data/processors/labels.py:145`) is the shipped
example, mapping each narrowed `labels.<stream>.<field>` key back to the
`raw.<stream>.<field>` read it needs.

## `Reader`

`salt/data/base.py:148`

**What it is required to do.** Turn a source file into a flat dotted dict of
numpy arrays for one contiguous batch slice. It is the source node of the
data graph: `declare_io` always returns `requires={}`.

| Member | Kind | Required to do | Override? |
|---|---|---|---|
| `streams` (`:182`) | abstract property | name the streams this reader serves, in config order | always |
| `__len__` (`:191`) | abstract | return the row count served | always |
| `read(rows, mode)` (`:195`) | abstract | read one contiguous batch, return produced keys | always |
| `prepare()` (`:185`) | concrete, default no-op | main-process file probing (wildcard->VDS resolution, row counts); idempotent, called lazily by `__len__` | only if there is something to probe |
| `with_source(...)` (`:287`) | concrete, default raises `NotImplementedError` | clone this reader onto another source file, config-only, signature `with_source(self, filename, num=-1, stage=None) -> Reader` (`salt/data/base.py:287-292`) | required if this reader is used as a `SaltDataModule` prototype |
| `sources()` (`:313`) | concrete, default introspects a `filename`/`files` attribute | list the concrete on-disk file(s) this reader will read | only when sources are not one such attribute (`MultiSampleReader`) |
| `restage(root)` (`:327`) | concrete, default copies each `sources()` file via `with_source` | clone this reader reading staged copies under `root` | only for a reader with more than one source |
| `row_blocks()` (`:200`) | concrete, default one whole-reader block | the reader's natural sequential read units for streaming | only when storage has a coarser natural grain (`UprootReader` per file) |
| `read_block(block, mode)` (`:213`) | concrete, default the plain row-slice `read` | read one `RowBlock` | only for a multi-sample reader mapping a block to a sub-reader |
| `schema_group(stream)` (`:246`) | concrete, default `None` | the schema for one served stream, for static validation | only if a schema artifact is configured |
| `label_universe()` (`:266`) | concrete, default `None` | the `labels.<stream>.<field>` universe, for wildcard narrowing validation | only with a schema |
| `config_fingerprint()` (`:255`) | concrete, default `{}` | everything about config that changes served rows/fields, without opening a file | only if the reader supports cached artifacts keyed on this |
| `h5_source` (`:275`) | property, default `None` | the h5py-openable file, when this reader has one | only for an H5-backed reader |
| `aliases(array)` (`:387`) | concrete, default `False` | whether `array` shares memory with a reusable buffer, for the `debug` boundary check | only if the reader has reusable buffers to check against |

`with_source` is the one method every `SaltDataModule` prototype reader must
implement. `SaltDataModule` calls it once per stage
(`salt/data/datamodule.py:417-418`), passing all three arguments:
`filename` is the resolved per-stage source; `num` is the per-stage row cap
taken from `data.num_train`/`num_val`/`num_test`, so a hand-written clone
that drops `num` silently disables those settings; `stage` is the
multi-source readers' per-stage sourcing hook, mapped from the Lightning
stage via `_STAGE_OF_MODE` (`salt/data/datamodule.py:116`).

Plus the class attributes `schema` (`Schema | None`, default `None`), `cuts`
(`GlobalObjectCuts | None`, sample-axis row eligibility, default `None`) and
`stage` (`str | None`, the bound `"train"`/`"val"`/`"test"` split).

**Arrays returned by `read` may alias reusable buffers.** A reader is free to
reuse its own scratch memory across batches for throughput; anything that
survives to the torch boundary must be copied first. `Features` is the one
place this copy is guaranteed to happen (`np.may_share_memory` guard,
`salt/data/processors/features.py:103`), which is why `raw.*` itself never
crosses into a tensor directly.

**Read as a real example:** `H5StructuredReader`
(`salt/data/readers/reader.py`), `UprootReader`
(`salt/data/readers/uproot_reader.py`), `xAODReader`
(`salt/data/readers/xaod_reader.py`), `MultiSampleReader`
(`salt/data/readers/multisample_reader.py`), and the tutorial reader built
from scratch in [`tutorials/mnist.md`](../tutorials/mnist.md).

## `Processor`

`salt/data/base.py:398`

This symbol has zero documentation coverage as a base-class name in the tree
before this page; concrete processors such as `Features` and `Labels` are
named, but the base itself never is.

**What it is required to do.** Transform one batch. Implement
`process(self, batch, rows: slice, mode: Mode) -> dict[str, np.ndarray]`
(`salt/data/base.py:409`, `@abstractmethod`): read declared requires via
`batch.get(key)`, and return only newly produced keys.

**What you must not do.** Do not return a key you did not declare in
`declare_io(mode).produces`. Do not hand back an array that aliases a reader
buffer without copying it first, for anything that will reach the torch
boundary.

**Minimal snippet:**

```python
class DoubledPt(Processor):
    def declare_io(self, mode: Mode) -> IO:
        del mode
        return IO(
            requires=unflatten_spec({"raw.jets": TensorSpec(kind="data", fields=("pt",))}),
            produces=unflatten_spec({"inputs.jets_pt2": TensorSpec(dtype="float32", kind="data")}),
        )

    def process(self, batch, rows: slice, mode: Mode) -> dict[str, np.ndarray]:
        del rows, mode
        pt = batch.get("raw.jets")["pt"]
        return {"inputs.jets_pt2": (pt * 2).astype(np.float32)}
```

**Read as a real example:** `Features`
(`salt/data/processors/features.py`), `Labels`
(`salt/data/processors/labels.py`), `FtagLabeller`
(`salt/data/processors/ftag_labeller.py`), `MultiTarget`
(`salt/data/processors/multi_target.py`) and `MaskFormerTargets`
(`salt/data/processors/maskformer_targets.py`).

## Shipped data modules

`salt/data/__init__.py`'s `__all__` holds 34 names. Thirteen of them are legal
`data.modules` entries; everything else is a base class, the datamodule
itself, a config or runtime dataclass, a constant, a function, or an
internal runtime object. The [Reference](#reference) table below classifies
every one. This section catalogues the thirteen real entries: `class_path`,
source line, `init_args`, the bundle keys each requires and produces, and
which hooks it defines.

`salt.data.SaltDataset` is the internal map-style dataset `SaltDataModule`
builds from the configured `data.modules`
(`salt/data/dataset.py:16`); it is never itself a `data.modules` entry, and
putting it there fails the `isinstance(module, SaltDatasetModule)` check at
`salt/data/datamodule.py:238-242`. The same holds for
`salt.data.IterableSaltDataset`, the streaming counterpart, and for
`salt.data.SaltDataModule` itself, which configures `data.modules` but is
never one of its own entries.

### `salt.data.InputSamples`

`salt/data/input_samples.py:17`, `__init__` `:40-44`

| `init_arg` | Type | Default |
|---|---|---|
| `files` | `dict[str, str \| Path]` | required |
| `num` | `dict[str, int] \| None` | `None` |

`files` keys are restricted to `train`/`val`/`test`; an empty `files` dict
or a key outside that set raises `ValueError` (`:46-56`). `num` gives the
per-stage row cap, `-1` meaning all.

This is a config holder, not a per-batch module: `declare_io` returns an
empty `IO` for every mode (`:60-63`), and `SaltDataModule` keeps it out of
the per-batch graph (`batch_modules`). For each stage the datamodule reads
`source(stage)` (`:65-70`): `files[stage]` as a string, passed through
verbatim (a wildcard is resolved by the reader), and `num.get(stage, -1)`.
A stage left out of `files` has no source, even when a legacy
`train_file`/`val_file`/`test_file` names it. It defines no `bind`.

```yaml
data:
  modules:
    input_samples:
      class_path: salt.data.InputSamples
      init_args:
        files: {train: /data/train_*.h5, val: /data/val.h5, test: /data/test.h5}
        num: {train: -1, val: -1, test: -1}
```

### `salt.data.H5StructuredReader`

`salt/data/readers/reader.py:176`, `__init__` `:230-240`

| `init_arg` | Type | Default |
|---|---|---|
| `groups` | `Mapping[str, GroupConfig \| Mapping \| None]` | required |
| `schema` | `Schema \| str \| Path \| None` | `None` |
| `filename` | `str \| Path \| None` | `None` |
| `num` | `int` | `-1` |
| `cuts` | `GlobalObjectCuts \| None` | `None` |
| `stage` | `str \| None` | `None` |
| `transforms` | `Sequence[Callable] \| None` | `None` |
| `vds_path` | `str \| Path \| None` | `None` |
| `h5_reopen_every` | `int` | `100` |
| `h5_rdcc_nbytes` | `int \| None` | `None` |

Requires nothing (`requires={}`, it is the source node). Produces
`raw.<stream>` (`("B",)` for a `global_object` group, else `("B", T)`),
`masks.<stream>` (bool, non-global groups only), and `meta.rows` (int64,
`modes=Mode.TEST`) (`:403-416`). **Never `inputs.*`.**

Defines `bind(ctx)` (`:517`), `prepare()` (`:418`) and `with_source(...)`
(`:381-401`).

Each entry in `groups` is a `GroupConfig` (`dataset`, `pad_max`,
`global_object`, all optional): `dataset` maps to a differently-named H5
dataset, `pad_max` caps a jagged stream to N rows (padding shorter rows,
truncating longer ones), and `global_object` declares a `[B, F]` stream with
no pad mask.

Files are opened without SWMR and without HDF5 file locking
(`HDF5_USE_FILE_LOCKING=FALSE` unless already set in the environment). Each
worker reopens its file handle every `h5_reopen_every` reads (`0` disables it)
and returns the freed memory to the OS, which bounds memory growth over long
trainings on a wildcard (VDS) source. `h5_rdcc_nbytes` sets the HDF5 chunk-cache size in
bytes per dataset (`None` keeps the h5py default).

```yaml
data:
  modules:
    reader:
      class_path: salt.data.H5StructuredReader
      init_args:
        groups:
          jets: {global_object: true}
          tracks: {global_object: false, pad_max: 40}
```

### `salt.data.Features`

`salt/data/processors/features.py:30`, `__init__` `:59-64`

| `init_arg` | Type | Default |
|---|---|---|
| `variables` | `Mapping[str, Sequence[str]]` | required |
| `non_finite_to_num` | `bool` | `False` |
| `ignore_finite_checks` | `bool` | `False` |

`variables` maps a stream name to an **ordered** list of column names; an
empty or duplicate-containing list raises `ConfigError` (`:66-74`). This is
the one place input column order is defined.

Requires `raw.<stream>` (with `fields`) and optionally `masks.<stream>`.
Produces `inputs.<stream>` float32, with the same `fields` (`:79-91`). This
is the only shipped producer of `inputs.*`; see the correction above at
[`declare_io`](#declare_ioself-mode-mode-io).

```yaml
data:
  modules:
    features:
      class_path: salt.data.Features
      init_args:
        variables:
          jets: [pt, eta, GN2v01_pb, GN2v01_pc, GN2v01_pu]
          tracks: [dphi, deta, qOverP, IP3D_signed_d0_significance]
```

### `salt.data.Labels`

`salt/data/processors/labels.py:17`, `__init__` `:72-78`

| `init_arg` | Type | Default |
|---|---|---|
| `streams` | `Sequence[str] \| None` | `None`, defaults to the reader's streams via `bind_streams` |
| `dtype_policy` | `Literal["int64-for-int", "file"]` | `"int64-for-int"` |
| `valid_ranges` | `Mapping[str, Sequence[int]] \| None` | `None` |
| `recover_malformed` | `bool` | `False` |

Every parameter has a default, so `labels: {class_path: salt.data.Labels}`
with no `init_args` is a complete entry.

Requires `raw.<stream>` per resolved stream. Produces the wildcard
`labels.**`, which the planner narrows to the concrete
`labels.<stream>.<label>` keys the task heads demand (`:107-119`).

Defines `bind(ctx)` (`:140-143`, learns its narrowed targets from
`ctx.step`) and `read_fields` (`:145-152`, maps each narrowed
`labels.<stream>.<label>` key back to the `raw.<stream>.<label>` read it
needs). `_parse_targets` (`:121-138`) raises `ConfigError` for a narrowed
key that does not split into exactly `labels.<stream>.<label>` (`:126-130`)
and for a stream outside the resolved set (`:132-136`).

### Compact reference: the remaining eight

| `class_path` | Source | `init_args` | Requires / produces / hooks |
|---|---|---|---|
| `salt.data.FtagLabeller` | `processors/ftag_labeller.py:17`, `__init__` `:70-77` | `stream: str = "jets"`; `label: str = "flavour_label"`; `class_names: Sequence[str] \| None = None` (empty or `None` raises `ConfigError`, `:87-91`); `require_labels: bool = True`; `dtype_policy = "int64-for-int"` | produces a **concrete** `labels.<stream>.<label>` (`:102-112`), which beats `Labels`' wildcard; `read_fields` overridden (`:114-122`) |
| `salt.data.UprootReader` | `readers/uproot_reader.py:101`, `__init__` `:138-147` | `groups` (required); `filename=None`; `tree: str = "CollectionTree"`; `unroll: str \| None = None`; `num: int = -1`; `cuts=None`; `stage=None` | same produced key families as `H5StructuredReader` (`:224-235`); its `with_source` (`:305-309`) takes `(filename, num=-1, stage=None)` — no VDS surface, ROOT has none; ElementLink/PHYSLITE `link`/`join` groups need `salt.data.xAODReader` instead (see the section below) |
| `salt.data.FTAG1LITEReader` | `readers/ftag1lite_reader.py:58`, `__init__` `:106-121` | `jets: str = "small_r"` (`small_r` / `large_r` / `both`); `small`, `large`: `Mapping` (`groups` + `cuts` only, one per active collection); `filename=None`; `tree="CollectionTree"`; `unroll="jets"`; `num=-1`; `stage=None`; `jet_type_field="jet_type"`; `small_type=0`; `large_type=1`; `shard_scope="per_rank"` (`per_rank` / `owner`, streaming only); `shuffle_pool_rows=100_000` (`null` = one batch; `owner` needs `null`) | one plain `UprootReader` per active collection over the same DAOD_FTAG1LITE files; `both` serves each event's small-R rows then its large-R rows with an int64 `jet_type` on the `unroll` stream, scalar streams as the union of both sides (float -> NaN / signed int -> -1 fill), jagged streams must agree on `pad_max` and fields, a one-sided jagged stream is all-padding; every jagged stream needs `pad_max`; `num` caps rows; in every `jets` mode injects int64 `subcampaign`/`shower`/`sim_type` code columns on the `unroll` stream (one constant per source file from its container directory name via `parse_container_categories`; `sim_type` is -1 without an a/s tag; served only when demanded and not in the schema; container names are parsed only when a code column is demanded — then an unparseable container is one `ConfigError` at `bind` listing every bad container; the codes are not part of `config_fingerprint`, so a manifest built before them stays valid) |
| `salt.data.ConstituentSelection` | `processors/cut.py` | `streams: Mapping[str, {cuts, pad_max, sort}]` | requires `raw.<s>` (fields = cut fields + sort var) and `masks.<s>`, REWRITES both in place — cut (drop + re-pad) → optional sort → truncate to `pad_max` → re-pad; runs between the reader and every other `raw.*` consumer; row/event cuts stay on the reader's `cuts:` |
| `salt.data.MultiSampleReader` | `readers/multisample_reader.py:64`, `__init__` `:91-97` | `samples: Sequence[SampleConfig \| Mapping]` (required); `label_stream: str = "event"`; `label_field: str = "process"`; `interleave_block: int = 1` | mirrors its sub-readers' `raw.*`/`masks.*`/`meta.rows`, extending the scalar `label_stream`'s field list with the injected `label_field` (`:140-155`); its `with_source` ignores `filename` and re-sources each sub-reader from its own per-stage `SampleConfig.sources` (`:263-278`) |
| `salt.data.MultiTarget` | `processors/multi_target.py:26`, `__init__` `:77` | `replacements: Sequence[Mapping[str, Any]]` (required) | requires `labels.<stream>.{sel_label,source}` and produces `labels.<stream>.<output>` float32, all `modes=Mode.TRAINING` (`:138-164`) |
| `salt.data.MaskFormerTargets` | `processors/maskformer_targets.py:35`, `__init__` `:134-149` | `object_class`, `object_id`, `constituent_id`, `class_map`, `object_stream`, `constituent_stream` (all required); then `regression_targets=None`, `cuts=None`, `sort_by=None`, `sort_descending=True`, `pv_class=0`, `max_objects=None`, `max_lxy_mm=None`, `lxy_field="Lxy"` | produces `labels.objects.object_class` (`[B,M]` int64), `labels.objects.masks` (`[B,M,T]` bool) and `labels.objects.<target>` per regression target (`:299-334`) |
| `salt.data.ContainerOneHot` | `readers/ftag1lite_categories.py` | `stream: str = "jets"`; `out: str = "container_onehot"`; `include_sim_type: bool = False` | requires `raw.<stream>` (`read_fields` demands the reader's `subcampaign`/`shower`[/`sim_type`] code columns), produces `inputs.<out>` float32 `[B, 11]` (`[B, 13]` with sim) in every mode with named `fields` `subcampaign_*`/`shower_*`/`sim_type_*`; a kinematic-prior conditioning input only, never a tagger input; 0/1, not normalised; an out-of-vocabulary code (a -1 `sim_type` with the sim block) is a `ValueError` |

`FTAG1LITEReader` has three `jets` modes: `small_r` (small-R EMPFlow jets only), `large_r`
(large-R UFO jets only) and `both` (one row stream, per event its small-R rows then its
large-R rows, `jets.jet_type` 0 / 1). Two configs ship: `readers/ftag1lite.yaml`
(`jets: small_r`) and the self-contained `readers/ftag1lite_joint.yaml` (`jets: both`, full
`small` and `large` blocks, no `include:`). `large_r` stays available by setting
`jets: large_r` with the joint config's `large` block alone. Both read every FTAG1LITE
collection — jets, tracks, flows, calo clusters, electrons, muons, towers (small-R only;
all-padding on large-R rows in `both`) and the broadcast `event` group — and both stream
with `shard_scope: owner` (see [streaming](../streaming.md)). A single FTAG1LITE corpus has
no pre-split files, so each side splits it per bound stage with `cuts.per_split` on `eventNumber % 10`
(`train: eventNumber % 10 < 8`, `val: == 8`, `test: == 9`); the cut reads `eventNumber`
through a `broadcast: true` event group (`EventInfoAuxDyn.`, `jagged: false`), which
repeats the per-event value onto every jet row.

### `salt.data.xAODReader`

`salt/data/readers/xaod_reader.py:122`

**What it is.** The `UprootReader` for xAOD POOL / DAOD_PHYSLITE files: it
dereferences the ElementLinks uproot can read but never follow (`:1-3`,
module docstring). A linked stream also serves a `valid` field (`:236`). It
has the **same constructor as `UprootReader`** (`:125`, class docstring; no
`__init__` of its own), so its `init_args` are exactly
`salt/data/readers/uproot_reader.py:138-147` (`groups`, `filename`, `tree`,
`unroll`, `num`, `cuts`, `stage`) — it produces the same `raw.<stream>` /
`masks.<stream>` / `meta.rows` key families as `UprootReader`.

**When to use it instead of `UprootReader`.** Use `xAODReader` when any
group in a config sets one of the 5 link/join keys below. Plain
`salt.data.UprootReader` refuses them — `XAOD_GROUP_KEYS`
(`salt/data/readers/uproot_reader.py:27-33`) — and raises `ConfigError`
naming `class_path: salt.data.xAODReader`, whether the keys arrive in raw
config (`salt/data/readers/uproot_reader.py:194-200`) or as an
already-built `xAODGroupConfig` passed to a plain `UprootReader`
(`salt/data/readers/uproot_reader.py:189-192`).
Flat ntuples and direct branches — easyjet `AnalysisMiniTree`, FTAG1LITE,
the event_classifier tutorial — stay on `UprootReader`; none of them set a
link/join key. The two shipped fragments that DO use `xAODReader` are
`salt/configs/readers/physlite_jets.yaml` (1:many link, jet axis) and
`salt/configs/readers/physlite_events.yaml` (1:1 join, event axis).

**The 5 keys** (`xAODGroupConfig`, `salt/data/readers/xaod_reader.py:27`),
added on top of `UprootGroupConfig`'s `branches`/`prefix`/`jagged`/`pad_max`:

- `link_branch` + `target_prefix` — the **1:many** pair that *builds* a
  constituent stream out of an ElementLink target container. Both must be
  set together (`:66-70`), only on a `jagged` group (`:71-75`), and only
  when the reader's `unroll` names a group (`:169-173`) — ElementLink
  dereference is per-row-object, with no meaning on the entry axis. The
  on-disk link vector is `<unroll-group prefix><link_branch>` (`:192-195`);
  target fields are read from `<target_prefix><bare>` (`:198-200`).

  ```yaml
  # from salt/configs/readers/physlite_jets.yaml:30-48 (condensed)
  unroll: jets
  groups:
    jets:
      prefix: AnalysisJetsAuxDyn.
      jagged: false
      branches: {pt: pt, eta: eta, phi: phi, mass: m}
    tracks:
      jagged: true
      pad_max: 40
      link_branch: GhostTrack               # -> AnalysisJetsAuxDyn.GhostTrack
      target_prefix: InDetTrackParticlesAuxDyn.
      branches: {d0: d0, z0SinTheta: z0}
  ```

- `join_branch` + `join_prefix` + `join_branches` — the **1:1 join** that
  appends fields onto a group's own existing elements (one link per
  element, so the group's shape is unchanged). All three must be set
  together (`:85-90`), cannot combine with `link_branch` (`:93-98`), and no
  field may appear in both `branches` and `join_branches` (`:99-104`). A
  joined jagged group cannot sit under an `unroll` (`:177-188`) — the 1:1
  by-index gather has no per-entry offset for a third nesting level. The
  join link is resolved with the group's own `prefix` (`:263`); served
  fields follow `branches` -> `join_branches` -> `valid`, in that order
  (`:117`, `:239-245`).

  ```yaml
  # from salt/configs/readers/physlite_events.yaml:133-150
  groups:
    jets:
      prefix: AnalysisJetsAuxDyn.
      jagged: true
      pad_max: 20
      branches: {pt: pt, eta: eta, phi: phi, m: m}
      join_branch: btaggingLink        # -> AnalysisJetsAuxDyn.btaggingLink
      join_prefix: BTagging_AntiKt4EMPFlowAuxDyn.
      join_branches: {GN2v01_pb: GN2v01_pb, GN2v01_pc: GN2v01_pc, GN2v01_pu: GN2v01_pu}
  ```

**Null links.** `m_persKey == 0` is the null-link sentinel (a thinned
target container).

- **1:many:** null links are silently dropped (`:408-411`), so the served
  multiplicity is the non-null count (`:280-297`, off the `pkey != 0` mask
  at `:292-293`).
- **1:1 join:** any null link **raises** `SchemaError` naming the count and
  the entry range (`:349-357`) — dropping or padding it would silently
  desynchronise the joined fields from the group's own. Also loud on
  joins: an out-of-range `m_persIndex` (`:372-380`) and a target whose
  entry count differs from the link's (`:366-371`) both raise; more than
  one distinct non-zero `m_persKey` in a link branch raises too
  (`_check_single_pers_key`, `:464-483`). Plain-integer links (synthetic
  fixtures, with no `m_persKey`) skip these key checks (`_pers_key`,
  `:457-461`). (`physlite_jets.yaml:18-19` notes that in practice about 88%
  of PHYSLITE `GhostTrack` links are null.)

## Reference

Every name below is exported from `salt/data/__init__.py`'s `__all__`
(34 names). The third column says what kind of thing it is, since a base
class, a config dataclass, a constant, a function and a runtime object all
sit in the same namespace as the thirteen real `data.modules` entries, and
only those thirteen belong under `data.modules` in a config.

| Class | Role | Legal `data.modules` entry? |
|---|---|---|
| `salt.data.SaltDataModule` | the Lightning datamodule you configure, never subclass | no, it is the datamodule itself |
| `salt.data.SaltDatasetModule` | base of everything under `data.modules` | no, base class |
| `salt.data.Reader` | base of a source node: file to `raw.*` batch dict | no, base class |
| `salt.data.Processor` | base of a batch transform | no, base class |
| `salt.data.WorkerCtx` | the per-worker context `bind(ctx)` receives | no, runtime dataclass |
| `salt.data.RowBlock` | one contiguous sequential read unit, for streaming | no, runtime dataclass |
| `salt.data.H5StructuredReader` | the structured-H5 reader | **yes** |
| `salt.data.UprootReader` | the ROOT/uproot reader | **yes** |
| `salt.data.FTAG1LITEReader` | DAOD_FTAG1LITE small-R / large-R / both reader built on `UprootReader` | **yes** |
| `salt.data.xAODReader` | ElementLink-dereferencing `UprootReader` for xAOD POOL / DAOD_PHYSLITE | **yes** |
| `salt.data.MultiSampleReader` | proportionally stratified multi-sample reader | **yes** |
| `salt.data.InputSamples` | the per-stage file/row-cap config holder | **yes** |
| `salt.data.Features` | `raw.*` to `inputs.*` float32 materialisation | **yes** |
| `salt.data.Labels` | `raw.*` to `labels.**` truth extraction | **yes** |
| `salt.data.FtagLabeller` | on-the-fly label relabelling | **yes** |
| `salt.data.MultiTarget` | multiple regression targets from one stream | **yes** |
| `salt.data.MaskFormerTargets` | MaskFormer object-selection targets | **yes** |
| `salt.data.ConstituentSelection` | constituent cuts (+sort/truncate/pad) as a post-read processor rewriting raw.<s>/masks.<s> | **yes** |
| `salt.data.ContainerOneHot` | FTAG1LITE container-category codes to a float32 one-hot (kinematic-prior conditioning) | **yes** |
| `salt.data.SaltDataset` | the map-style dataset `SaltDataModule` builds internally | no, internal runtime object; see [Shipped data modules](#shipped-data-modules) |
| `salt.data.IterableSaltDataset` | the streaming counterpart of `SaltDataset` | no, internal runtime object |
| `salt.data.GroupConfig` | one `H5StructuredReader` stream's group configuration | no, config dataclass (nested inside `groups:`) |
| `salt.data.StreamConfig` | the shared truncate/pad configuration for a jagged stream | no, config dataclass |
| `salt.data.UprootGroupConfig` | one `UprootReader` stream's group configuration | no, config dataclass (nested inside `groups:`) |
| `salt.data.xAODGroupConfig` | one `xAODReader` stream's group configuration, adding the 5 link/join keys | no, config dataclass (nested inside `groups:`) |
| `salt.data.SampleConfig` | one `MultiSampleReader` sample's sub-reader configuration | no, config dataclass (nested inside `samples:`) |
| `salt.data.Cut` | one cut expression string | no, config dataclass |
| `salt.data.GlobalObjectCuts` | sample-axis row eligibility, evaluated once in `prepare` | no, config dataclass |
| `salt.data.ManifestEntry` | one shard entry inside a `CorpusManifest` | no, runtime dataclass |
| `salt.data.CorpusManifest` | the streaming-mode shard-planning artifact | no, runtime dataclass; passed via `manifest:`, not `data.modules` |
| `salt.data.DEFAULT_BLOCK_ROWS` | the default `block_rows` value for streaming | no, constant |
| `salt.data.MODEL_VISIBLE_NAMESPACES` | the bundle namespaces a model may read | no, constant |
| `salt.data.build_manifest` | builds a `CorpusManifest` from a set of source files | no, function |

Verified against `salt/data/__init__.py`'s `__all__`.

## Model-side `bind` vs. data-side `bind`

The two methods share a name and nothing else. Landing on this page or
[`model.md`](model.md) from a search for "bind", check which one you
actually have:

| | Data-side `bind` | Model-side `bind` |
|---|---|---|
| Signature | `bind(self, ctx: WorkerCtx) -> None` | `bind(self, schema: ResolvedSchema) -> None` |
| Defined on | `SaltDatasetModule` (`salt/data/base.py:123`) | `SaltModelModule` (`salt/model/base.py:75`) |
| Called by | `SaltDataset`, once per (worker process, plan) | `bind_all`, once per model, after every mode's plan compiles |
| Typical use | open a file handle, allocate a per-worker read buffer | build `torch.nn` layers sized from resolved widths |
| May touch a file | yes; the only data-module hook that may | no |

See [`model.md#bind`](model.md#bind) for the model-side entry in full.
