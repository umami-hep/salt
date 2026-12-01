"""`SaltModule` — the LightningModule owning the configured graph-module dict.

Compiles per-mode execution plans against the datamodule's dataset boundary,
binds modules to the resolved schema exactly once, and drives the executor
from the Lightning step hooks.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, NoReturn

import lightning
import torch
from lightning.pytorch.trainer.states import TrainerFn
from torch import nn
from torch.optim import Optimizer

from salt.data.datamodule import SaltDataModule
from salt.data.dataset import SaltDataset
from salt.graph.bundle import Bundle
from salt.graph.errors import (
    ConfigError,
    GraphError,
    MutationError,
    NonFiniteError,
    UndeclaredAccessError,
)
from salt.graph.executor import Executor
from salt.graph.planner import SOURCES, Plan, compile_plan
from salt.graph.spec import Mode, SinkModule, TensorSpec, flatten_spec, unflatten_spec
from salt.model.base import ModuleGroup, SaltModelModule
from salt.model.bind import (
    ResolvedSchema,
    bind_all,
    materialise_all,
    reader_stream_datasets,
    resolve_bind_schema,
)
from salt.model.checkpoint import reject_v1_and_strip_orig_mod, warm_start_from_checkpoint
from salt.model.modules.losses import LossDWA, LossGLS, LossSum
from salt.model.multistage_training import TrainingController
from salt.model.mup import apply_mup_shapes, validate_mup_routing
from salt.model.sink_prep import (
    PreparedSinks,
    assert_no_dead_preds,
    boundary_demand,
    is_section_sink,
    prepare_sinks,
)
from salt.model.validation import check_class_names, resolve_origin_weighting, validate_edge_port
from salt.optim import (
    build_onecycle_scheduler,
    build_optimizer,
    build_stage_lr_scheduler,
    preflight_lr_schedulers,
    resolve_optimizer_class,
)
from salt.schedule import TrainingSchedule, clear_frozen_grads, trainable_named_params
from salt.utils.logging import get_logger

__all__ = [
    "CKPT_KEY",
    "SaltModule",
]

CKPT_KEY = "salt_core"
"""Checkpoint dict key for the schema + plan-hash payload."""

_LOG = get_logger(__name__)

_LRS_REQUIRED = ("initial", "max", "end", "pct_start")
_GUARDED_MODES = (Mode.FIT, Mode.VAL, Mode.TEST)
# the errors only a guarded run raises (any other GraphError is raised alike unguarded)
_GUARD_ERRORS = (UndeclaredAccessError, MutationError, NonFiniteError)
_OPTIMIZERS = ("AdamW", "lion", "lion-pytorch", "HybridMuonAdamW")


def _expand_module_groups(modules: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, SaltModelModule] = {}
    for key, mod in modules.items():
        for name, m in (mod.expand() if isinstance(mod, ModuleGroup) else {key: mod}).items():
            nest = isinstance(m, ModuleGroup)
            if nest or name in out or (name != key and name in modules):
                why = "groups cannot nest" if nest else "another entry already defines it"
                raise ConfigError(f"module group {key!r} expands to {name!r} — {why}")
            out[name] = m
    return out


def _accumulator_sinks(modules: Mapping[str, Any], mode: Mode) -> list[str]:
    """Produced keys of every ``freeze_accumulators`` module, so a skipped loss never starves it."""
    return [
        key
        for module in modules.values()
        if callable(getattr(module, "freeze_accumulators", None))
        for key in flatten_spec(module.declare_io(mode).produces)
    ]


def _upstream(plan: Plan, key: str) -> set[str]:
    """Modules feeding `key` by gradient path: `SOURCES` and label-kind (detached) edges stop it."""
    kinds = {(s.name, k): spec.kind for s in plan.steps for k, spec in s.produces.items()}
    feeds: dict[str, set[str]] = {}
    for e in plan.edges:
        if e.producer != SOURCES and kinds.get((e.producer, e.key)) != "label":
            feeds.setdefault(e.consumer, set()).add(e.producer)
    todo = {e.producer for e in plan.edges if e.key == key and e.producer != SOURCES}
    seen: set[str] = set()
    while todo:
        seen.add(name := todo.pop())
        todo |= feeds.get(name, set()) - seen
    return seen


class SaltModule(lightning.LightningModule):
    """Lightning wrapper around a configured graph-module dict.

    Parameters
    ----------
    modules : dict[str, SaltModelModule | None]
        Model-side graph modules by instance name. ``None`` entries are dropped (deletion via
        ``--model.modules.X=null``); a `ModuleGroup` entry is expanded in place into its members.
    lrs : Mapping[str, float]
        OneCycleLR schedule config: required keys ``initial``, ``max``,
        ``end``, ``pct_start``; optional ``weight_decay`` (default 1e-5) and
        ``last_epoch`` (default -1).
    optimizer : str, optional
        One of ``"AdamW"`` (default), ``"lion"`` (`salt.optim.Lion`,
        ``_foreach_``-batched, bit-identical to the reference), ``"lion-pytorch"``
        (per-parameter reference, kept for equivalence checks), or
        ``"HybridMuonAdamW"``. With `mup` configured the optimizer is swapped
        to ``mup.optim.MuAdamW`` regardless of this name.
    optimizer_kwargs : dict | None, optional
        Extra keyword arguments for the optimizer constructor, e.g.
        ``{"fused": true}`` for the fused CUDA AdamW kernel. They win over the
        ``lr``/``weight_decay`` from `lrs` and apply to every training stage's
        optimizer. By default None.
    mup : Mapping[str, Any], optional
        muP routing config; ``None`` = no muP. ``apply_to`` (required) lists
        module instance names carrying ``mup: true`` (each must exist and
        accept a ``mup`` init_arg). ``shape_path`` (optional) is a base-shapes
        file from ``salt mup-shapes``, applied at bind time.
    training_schedule : dict, optional
        Staged-training schedule ``{"stages": {name: {...}}}``. Config home is
        the TOP-LEVEL ``training_schedule:`` key; the CLI injects it into this
        arg and rejects a nested ``model.init_args.training_schedule``. Each
        stage may declare an epoch budget, a `frozen`/`trainable` module list,
        and per-stage `optimizer`/`lrs` overrides. ``None`` desugars to one
        `fit` stage using the top-level ``lrs:``/``optimizer:`` (bitwise-
        identical to unscheduled training). Multi-stage schedules run inside a
        single `trainer.fit()` via the auto-injected `TrainingScheduleCallback`.
    name : str, optional
        Model name (run naming/metadata), by default ``"salt"``.
    debug : bool, optional
        Guard EVERY batch with the executor's debug checks (undeclared reads,
        in-place mutation, per-module `NonFiniteError` localisation), by
        default False. Off, the sanity-check batches and the first FIT/VAL/TEST
        batch after each fit/validation/test start are still guarded. Linked
        from the top-level ``debug:`` key (not directly settable through the
        CLI). ``salt export``/``salt inference`` run their own executor and are
        never guarded. Slow.

    Raises
    ------
    ConfigError
        For an empty module dict, a non-`SaltModelModule` module, a bad
        optimizer name, or missing `lrs` keys.
    """

    def __init__(
        self,
        modules: dict[str, SaltModelModule | None],
        lrs: Mapping[str, float],
        optimizer: str = "AdamW",
        optimizer_kwargs: dict | None = None,
        mup: Mapping[str, Any] | None = None,
        # BARE `dict` (not Mapping[str, Any]): a subscripted type makes jsonargparse
        # eagerly instantiate nested {class_path, init_args} specs — impossible for
        # an LR scheduler (no optimizer yet). Bare `dict` keeps the specs raw.
        training_schedule: dict | None = None,
        name: str = "salt",
        debug: bool = False,
        outputs: dict[str, SaltModelModule | None] | None = None,
    ) -> None:
        super().__init__()
        # a null entry — from a config-file or CLI override — deletes the module.
        modules = {key: module for key, module in modules.items() if module is not None}
        if not modules:
            raise ConfigError("SaltModule needs a non-empty module dict")
        # module groups expand here, so frozen:/ckpt/CLI names are the EXPANDED names
        modules = _expand_module_groups(modules)
        for key, module in modules.items():
            if not isinstance(module, SaltModelModule):
                raise ConfigError(
                    f"module {key!r} ({type(module).__name__}) is not a SaltModelModule — "
                    "model-graph entries must subclass SaltModelModule; wrap or extend it"
                )
            # instance names come from the config dict key, before any declare_io/compile
            module.name = key
        # narrow the losses.** wildcard before any declare_io — wildcard requires are rejected
        for module in modules.values():
            if isinstance(module, LossSum) and not module.narrowed:
                module.narrow(LossSum.collect_loss_keys(modules, Mode.FIT))
            # GLS and DWA do not utilise task weights — fail loudly here, before declare_io
            if isinstance(module, (LossGLS, LossDWA)):
                module.check_task_weights(modules)
        if missing := [k for k in _LRS_REQUIRED if k not in lrs]:
            raise ConfigError(
                f"lrs is missing required keys {missing} — the OneCycleLR schema is "
                f"{list(_LRS_REQUIRED)} (+ optional weight_decay, last_epoch)"
            )
        if optimizer not in _OPTIMIZERS:
            raise ConfigError(
                f"optimizer {optimizer!r} is not supported — choose from {list(_OPTIMIZERS)}"
            )
        self.mup_cfg: dict[str, Any] | None = validate_mup_routing(mup, modules)
        # validated against model-module names NOW, before outputs: writers fold in.
        # The schedule is the single home for optimizer/LR config: no-schedule
        # configs desugar to one `fit` stage so configure_optimizers has ONE path.
        schedule: TrainingSchedule = (
            TrainingSchedule.from_config(training_schedule, tuple(modules))
            if training_schedule is not None
            else TrainingSchedule.desugar_legacy(tuple(modules))
        )
        validate_edge_port(modules)
        # resolved config only — the module dict is NOT pickled into hparams
        # (load_from_checkpoint takes modules= explicitly)
        self.save_hyperparameters(logger=False, ignore=["modules"])
        self.name = name
        self.lrs = dict(lrs)
        self.optimizer = optimizer
        self.optimizer_kwargs = optimizer_kwargs
        self.debug = debug
        self.net = nn.ModuleDict(modules)  # ckpt keys: net.<name>.* (dict order, not topo)
        # not an nn.Module: owns no params, so this adds no checkpoint keys
        self.training_controller = TrainingController(schedule, self.net, self.lrs, self.optimizer)
        # a tuple, not a Module attribute: no second registration under the LightningModule
        self._loss_sums = tuple(m for m in modules.values() if isinstance(m, LossSum))
        self._stage_plans: dict[int, dict[Mode, Plan]] = {}
        if schedule.has_skip_losses:
            if len(self._loss_sums) != 1:
                raise ConfigError(
                    "training_schedule skip_losses needs exactly one LossSum module in "
                    "model.modules"
                )
            for stage in schedule.stages:
                if stage.skip_losses:
                    self._loss_sums[0].resolve_active(stage.skip_losses)
        self.training_controller.stage_listener = self._activate_stage
        # model-only by construction: modules + non-manifest-only outputs: writers,
        # never a terminal sink.
        self._graph_modules: dict[str, SaltModelModule] = dict(modules)
        # bind the LIVE dict so section writers folded in below stay visible
        for module in modules.values():
            if callable(getattr(module, "bind_model_modules", None)):
                module.bind_model_modules(self._graph_modules)
        self._output_section: dict[str, SaltModelModule | SinkModule] = {}
        # section sinks, partitioned out: neither graph modules nor manifest
        # entries. On the programmatic path (no trainer) this list IS the registry.
        self._section_sinks: list[Any] = []
        self.plans: dict[Mode, Plan] = {}
        self._executors: dict[Mode, Executor] = {}
        self.schema: ResolvedSchema | None = None
        # lifecycle state: two-phase bind ran (exactly once); this instance ran
        # `materialise_all` (fresh fits only); any checkpoint was loaded into it
        self.bound = False
        self.materialised = False
        self.loaded_from_checkpoint = False
        self._ckpt_plan_hashes: dict[str, str] = {}
        # --init_from warm start (fresh trainer state; distinct from resume
        # ckpt_path). setup("fit") runs the load after bind; on_fit_start
        # materialises only modules that received no checkpoint weights.
        self._init_from: str | None = None
        self._init_warm_started = False
        self._init_loaded_modules: set[str] = set()
        self._compile_kwargs: dict[str, Any] | None = None
        self._compiled = False
        # automatic module-contract guard: the next batch of each mode runs the
        # executor's debug checks (re-armed by `_arm_guard`); the pre-forward RNG
        # state lets a non-finite loss be replayed
        self._guard_pending: dict[Mode, bool] = dict.fromkeys(_GUARDED_MODES, True)
        self._pre_forward_rng: dict[str, Any] | None = None
        # CLI path passes outputs=None and composes via instantiate_classes
        if outputs:
            self.compose_output_section({key: w for key, w in outputs.items() if w is not None})

    def compose_output_section(self, section: Mapping[str, SaltModelModule | SinkModule]) -> None:
        """Compose the top-level ``outputs:`` section onto the model.

        WRITERS fold into the planning module dict (and `net`, params-free); their
        declaration order is the eval-H5 per-group column order. SINKS go to
        `_section_sinks`, kept out of the graph dict (folded into the per-mode plan
        at ``compile_mode``) and out of the bound section manifest (a sink reads it,
        so it must not contain itself). Copy-spec-only writers (no ``produces``)
        would be pruned by the demand closure, so they stay in the section dict only,
        for the sink to read their copy spec at ``bind_output_section``.

        Raises `ConfigError` on an entry that is neither a `SaltModelModule`
        nor a `SinkModule`, or whose name collides with a model module.
        """
        section = {key: w for key, w in section.items() if w is not None}
        if not section:
            return
        for key, w in section.items():
            if not isinstance(w, (SaltModelModule, SinkModule)):
                raise ConfigError(
                    f"outputs: section writer {key!r} ({type(w).__name__}) is neither a "
                    "SaltModelModule nor a SinkModule — model-graph outputs: entries must "
                    "subclass SaltModelModule; wrap or extend it"
                )
            if key in self._graph_modules:
                raise ConfigError(
                    f"outputs: section writer {key!r} collides with a model module — instance "
                    "names are unique across the pipeline graph"
                )
            w.name = key
        # partition sinks out of BOTH graph_writers (else they collide with the
        # compile-time sink fold) and _output_section (else a sink binds a
        # manifest containing itself).
        sinks = {key: w for key, w in section.items() if is_section_sink(w)}
        writers = {key: w for key, w in section.items() if key not in sinks}
        # model-side modules before the section folds in — RunTaskOutput
        # resolves its tasks against these.
        model_modules = dict(self._graph_modules)
        for key, w in writers.items():
            if not (callable(getattr(w, "is_manifest_only", None)) and w.is_manifest_only()):
                self.net[key] = w  # ride the ModuleDict (params-free, state_dict unchanged)
                self._graph_modules[key] = w
        self._output_section = dict(writers)
        self._section_sinks = list(sinks.values())
        for w in writers.values():
            if callable(getattr(w, "bind_model_modules", None)):
                w.bind_model_modules(model_modules)

    # -- static declarations -----------------------------------------------------

    def sink_demand(self) -> dict[Mode, list[str]]:
        """The per-mode dataset-boundary demand, derived from module declarations.

        For each runtime mode, every non-optional required key that no
        sibling module produces must come from the dataset. ``meta.rows`` is
        added in TEST for writer row alignment. `SaltDataModule.setup`
        adopts this automatically when no explicit sinks were configured.

        Returns
        -------
        dict[Mode, list[str]]
            ``{mode: [dotted keys]}`` for FIT/VAL/TEST, in declaration order.
        """
        return {mode: demand for mode, (demand, _) in self._boundary_demand().items()}

    def sink_origins(self) -> dict[Mode, dict[str, str]]:
        """Per-mode demanded-key -> demanding-module description.

        The map is PER MODE: in TEST a label can be demanded by a *writer*
        while the same key is task-demanded in FIT — a merged map would
        misattribute TEST artifacts/errors to the inactive FIT demander.

        Returns
        -------
        dict[Mode, dict[str, str]]
            E.g. ``{Mode.FIT: {"labels.jets.flavour_label":
            "'jets_classification' (config:
            model.modules.jets_classification)"}}``.
        """
        return {mode: origins for mode, (_, origins) in self._boundary_demand().items()}

    def _boundary_demand(self) -> dict[Mode, tuple[list[str], dict[str, str]]]:
        """`boundary_demand` over the graph modules + the current sink selection (per call)."""
        return boundary_demand(self._graph_modules, self._sink_prep(()))

    def _reachable_sinks(self) -> list[Any]:
        """Every sink this model can reach: the trainer registry plus its own section
        sinks (programmatic ``SaltModule(outputs=...)`` has no trainer to register on).
        """
        from salt.outputs.sinks.registry import iter_sinks

        found = list(iter_sinks(self._trainer))
        for sink in self._section_sinks:
            if not any(seen is sink for seen in found):
                found.append(sink)
        return found

    def _sink_prep(
        self,
        modes: Sequence[Mode] = (Mode.FIT, Mode.VAL, Mode.TEST),
        *,
        writer_demand: bool = True,
    ) -> PreparedSinks:
        """Run the shared sink preparation for `modes` with the trainer-side inputs
        (``()`` = selection, binding and boundary inputs only, no anchors).
        """
        trainer = self._trainer
        return prepare_sinks(
            self._graph_modules,
            self._reachable_sinks(),
            output_section=self._output_section,
            reader=getattr(getattr(trainer, "datamodule", None), "reader", None),
            callbacks=getattr(trainer, "callbacks", None),
            modes=modes,
            writer_demand=writer_demand,
        )

    # -- compile + two-phase bind -------------------------------------------------

    def compile_mode(self, mode: Mode, boundary: Mapping[str, TensorSpec]) -> Plan:
        """Compile the model-side plan for one mode against a dataset boundary.

        Parameters
        ----------
        mode : Mode
            A primary mode.
        boundary : Mapping[str, TensorSpec]
            Flat ``{dotted key: spec}`` sources — the matching
            `SaltDataset.boundary_specs()`.

        Returns
        -------
        Plan
            The compiled plan (also stored on ``self.plans``); a stashed
            checkpoint plan hash for this mode is verified.

        Raises
        ------
        ConfigError
            If a recompile yields a different plan hash (the boundary or
            module config drifted mid-run), or the checkpoint's FIT hash
            mismatches; ONNX raises `ConfigError` (`compile_mode` prepares
            FIT/VAL/TEST only — `salt export` compiles ONNX separately).
        """
        if mode not in {Mode.FIT, Mode.VAL, Mode.TEST}:
            raise ConfigError(
                "compile_mode prepares FIT/VAL/TEST plans — ONNX plans are compiled by salt export "
                "(compile_onnx_plan)"
            )
        prep = self._sink_prep((mode,), writer_demand=False)
        # the TEST sink node is folded into the planning dict (renders its own card,
        # anchors demand via its declared requires); in FIT/VAL its declare_io is
        # empty, so the planner collects it as inactive and plan_hash is unchanged.
        plan = compile_plan(
            prep.modules,
            mode,
            sources=unflatten_spec(dict(boundary)),
            sinks=prep.by_mode[mode].anchors,
        )
        if mode is Mode.TEST and prep.test_sink is not None:
            assert_no_dead_preds(self._graph_modules, plan)
        previous = self.plans.get(mode)
        if previous is not None and previous.plan_hash != plan.plan_hash:
            raise ConfigError(
                f"recompiled {mode.name} plan hash changed within one run "
                f"({previous.plan_hash[:16]}… -> {plan.plan_hash[:16]}…) — the dataset "
                "boundary or module config drifted"
            )
        self.plans[mode] = plan
        self._executors[mode] = Executor(plan)
        self._verify_ckpt_hash(mode, plan)
        return plan

    def _compile_stage_plans(self, boundaries: Mapping[Mode, Mapping[str, TensorSpec]]) -> None:
        """One FIT and one VAL plan per stage: the full plans, or demand-pruned to the stage's
        active losses plus every accumulator module's outputs.
        """
        for index, stage in enumerate(self.training_controller.schedule.stages):
            if not stage.skip_losses:
                self._stage_plans[index] = {mode: self.plans[mode] for mode in boundaries}
                continue
            loss = self._loss_sums[0]
            loss.set_active(loss.resolve_active(stage.skip_losses))
            try:
                plans: dict[Mode, Plan] = {}
                for mode, boundary in boundaries.items():
                    prep = self._sink_prep((mode,), writer_demand=False)
                    keep = _accumulator_sinks(prep.modules, mode)
                    plans[mode] = compile_plan(
                        prep.modules,
                        mode,
                        sources=unflatten_spec(dict(boundary)),
                        sinks=[*prep.by_mode[mode].anchors, *keep],
                    )
                self._stage_plans[index] = plans
            finally:
                loss.set_active(None)

    def _activate_stage(self, index: int) -> None:
        """Install stage `index`'s FIT/VAL executors and active losses; logs what it skips."""
        if not self._stage_plans:
            return
        stage = self.training_controller.schedule.stages[index]
        plans = self._stage_plans[index]
        for loss in self._loss_sums:
            loss.set_active(loss.resolve_active(stage.skip_losses) if stage.skip_losses else None)
        for mode, plan in plans.items():
            self._executors[mode] = Executor(plan)
        skipped = sorted(set(self.plans[Mode.FIT].module_names) - set(plans[Mode.FIT].module_names))
        what = f"[{', '.join(skipped)}]" if skipped else "nothing"
        _LOG.info("training_schedule stage %r (%d): skipping %s", stage.name, index, what)

    def _check_frozen_losses(self) -> None:
        """Per stage and active loss, log the frozen share of its upstream params; error at 100%."""
        if self.hparams.get("training_schedule") is None:  # a plain fit logs nothing new
            return
        schedule = self.training_controller.schedule
        for index, stage in enumerate(schedule.stages):
            plan, frozen = self._stage_plans[index][Mode.FIT], schedule.frozen_names(stage)
            for key in [k for s in plan.steps if isinstance(s.module, LossSum) for k in s.requires]:
                up = [n for n in _upstream(plan, key) if n in self.net]
                counts = {n: sum(p.numel() for p in self.net[n].parameters()) for n in up}
                total, cold = sum(counts.values()), sum(v for n, v in counts.items() if n in frozen)
                msg = "training_schedule stage %r %s: %d/%d params frozen (%.0f%%)"
                _LOG.info(msg, stage.name, key, cold, total, 100 * cold / total if total else 100.0)
                if cold == total:
                    raise ConfigError(
                        f"training_schedule stage {stage.name!r}: every parameter upstream of "
                        f"{key!r} is frozen ({cold}/{total}; frozen modules "
                        f"{sorted(set(counts) & frozen)}) — add {key.removeprefix('losses.')!r} "
                        "to that stage's skip_losses"
                    )

    def setup(self, stage: str) -> None:
        """Compile the stage's plans (``fit`` -> FIT+VAL, ``validate`` -> VAL,
        ``test`` -> TEST) and run the two-phase bind, after the datamodule's own
        ``setup``; binds at most once, before any checkpoint state-dict load.
        """
        if stage not in {"fit", "validate", "test"}:
            raise ConfigError(
                f"stage {stage!r} is not supported by SaltModule — use trainer.fit, "
                "trainer.validate (salt validate) or trainer.test (predict is not supported)"
            )
        dm = self._graph_datamodule()
        if stage == "fit":
            for loss in self._loss_sums:  # a repeated setup compiles the FULL plans again
                loss.set_active(None)
            self.compile_mode(Mode.FIT, fit_boundary := self._boundary(dm.train_dset, "train"))
            self.compile_mode(Mode.VAL, val_boundary := self._boundary(dm.val_dset, "val"))
            self._assert_fit_val_identical()
            self._compile_stage_plans({Mode.FIT: fit_boundary, Mode.VAL: val_boundary})
            reader = dm.train_dset.reader
        elif stage == "validate":
            self.compile_mode(Mode.VAL, self._boundary(dm.val_dset, "val"))
            reader = dm.val_dset.reader
        else:
            self.compile_mode(Mode.TEST, self._boundary(dm.test_dset, "test"))
            reader = dm.test_dset.reader
        check_class_names(self._graph_modules, reader)
        resolve_origin_weighting(self._graph_modules, reader)
        # the reader's stream->dataset map rides on the schema so norm/class-dict
        # lookups resolve by dataset name, not the raw config stream name
        self._ensure_bound(reader_stream_datasets(reader))
        # --init_from: warm start weights AFTER bind (params now carry their
        # resolved shapes) and BEFORE optimizer construction / the first step
        # (both are strictly later in the Lightning fit sequence). Fit-only —
        # `test` never warm-starts.
        if stage == "fit":
            if self._init_from is not None:
                result = warm_start_from_checkpoint(
                    self,
                    self._init_from,
                    config_modules=self._graph_modules,
                    plans=self.plans,
                    payload_key=CKPT_KEY,
                )
                self._init_warm_started = True
                self._init_loaded_modules = set(result.loaded)
            # training_schedule: reset to stage 0 and apply its freeze mask AFTER any warm
            # start (freeze composes on the loaded weights) and BEFORE Lightning's
            # strategy.setup builds the optimizer, so it sees stage 0's requires_grad mask.
            # Later stages are driven by `TrainingScheduleCallback`. Fit-only.
            self._check_frozen_losses()
            self.training_controller.preflight(self._trainer)
            preflight_lr_schedulers(self.training_controller.schedule)
            self.training_controller.start_fit(self._trainer)
        # --compile LAST: dynamo traces each graph module in its final setup-time
        # state — after bind/materialise have resolved widths, after any
        # --init_from warm start has written weights, and after stage 0's freeze
        # mask is in place.
        self._apply_compile()

    # -- torch.compile -------------------------------------------------------------

    def enable_compile(self, **compile_kwargs: Any) -> None:
        """Request `torch.compile` of each graph module; applied at the end of `setup`.

        The compile unit is each graph module (the forward is a `Plan` run by
        `Executor` — there is no single inner nn.Module). Deferred to the end of
        `setup` so dynamo traces each module after bind/materialise have
        resolved widths. `compile_kwargs` are forwarded to `torch.compile`.
        """
        self._compile_kwargs = dict(compile_kwargs)

    def _apply_compile(self) -> None:
        """Compile each graph module's forward, in place.

        Uses ``nn.Module.compile()`` (not the ``OptimizedModule``-returning
        ``torch.compile``) because `Plan` steps and `Executor` hold the module
        INSTANCES — a wrapper would fail the executor's `GraphModule` protocol
        check. In-place compilation leaves ``state_dict`` keys untouched, so a
        checkpoint written under ``--compile`` loads uncompiled with no
        ``_orig_mod.`` rewriting.
        """
        if self._compile_kwargs is None or self._compiled:
            return
        if not hasattr(torch.compiler, "set_stance"):
            raise ConfigError(
                "--compile needs torch.compiler.set_stance (torch >= 2.6) so the automatic "
                "module-contract guard can run the guarded batches eagerly; this torch lacks "
                "it — run without --compile"
            )
        for module in self._graph_modules.values():
            if isinstance(module, nn.Module):
                module.compile(**self._compile_kwargs)
        self._compiled = True

    def _run_preflights(self, modules: Mapping[str, SaltModelModule] | None = None) -> None:
        """Fail-fast data-free checks of file-backed `materialise` sources: every
        module exposing a callable ``preflight()`` (e.g. `Normaliser`) is
        checked before any `materialise` writes buffers, so a bad path/content
        raises one `ConfigError` instead of a per-module mid-materialise crash.
        Called from ``on_fit_start`` on fresh fits only. On an ``--init_from``
        warm start only the to-be-materialised (checkpoint-uncovered) modules
        are passed — a retained module's file need not exist on this machine.
        The duck-typed contract is ``preflight(datasets=None)``: bound modules
        resolve dict keys through the map captured at `bind`; ``salt graph
        validate`` passes the reader map explicitly because it never binds.
        """
        for module in (self._graph_modules if modules is None else modules).values():
            if callable(preflight := getattr(module, "preflight", None)):
                preflight()

    def _assert_fit_val_identical(self) -> None:
        """Assert the VAL plan is structurally identical to the FIT plan (a cheap
        hash comparison — the hash is mode-independent). VAL-divergent module
        ports are not yet supported; raises `ConfigError` on mismatch.
        """
        fit_hash = self.plans[Mode.FIT].plan_hash
        val_hash = self.plans[Mode.VAL].plan_hash
        if fit_hash != val_hash:
            raise ConfigError(
                f"the VAL plan ({val_hash[:16]}…) differs structurally from the FIT plan "
                f"({fit_hash[:16]}…) — VAL is contractually the identical plan "
                "(VAL-divergent module ports would need an exemption mechanism)"
            )

    def _graph_datamodule(self) -> SaltDataModule:
        """The attached `SaltDataModule` (model plans need its boundary); raises
        `ConfigError` when none is attached or it is not a `SaltDataModule`.
        """
        dm = getattr(self._trainer, "datamodule", None)
        if not isinstance(dm, SaltDataModule):
            raise ConfigError(
                "SaltModule compiles its plans against a SaltDataModule's dataset boundary — "
                f"pass one to trainer.fit/test (got {type(dm).__name__}; raw dataloaders are "
                "not supported)"
            )
        return dm

    @staticmethod
    def _boundary(dset: SaltDataset | None, stage: str) -> dict[str, TensorSpec]:
        """A stage dataset's model-visible boundary specs; raises `ConfigError`
        if the stage dataset was never built.
        """
        if dset is None:
            raise ConfigError(
                f"the datamodule has no {stage} dataset — its setup did not run or the "
                f"{stage}_file is unset"
            )
        return dset.boundary_specs()

    def _ensure_bound(self, datasets: Mapping[str, str] | None = None) -> None:
        """Resolve the bind schema from the compiled plans and bind once; raises
        `ConfigError` if no plan was compiled yet. `datasets` is the reader's
        stream->dataset map (empty when bound without a reader).
        """
        if self.bound:
            return
        if not self.plans:
            raise ConfigError("bind before any compiled plan — call setup/compile_mode first")
        self._bind(resolve_bind_schema(self.plans.values(), datasets=datasets))

    def _bind(self, schema: ResolvedSchema) -> None:
        """Bind all modules to a resolved schema, exactly once; raises
        `ConfigError` on a second bind (would silently discard loaded values).
        """
        if self.bound:
            raise ConfigError(
                "SaltModule modules are already bound — bind happens exactly once, before any "
                "state-dict load"
            )
        bind_all(self._graph_modules, schema)
        apply_mup_shapes(self.net, self.mup_cfg)
        self.schema = schema
        self.bound = True

    # -- materialise (fresh fits only) --------------------------------------------

    def on_fit_start(self) -> None:
        """Materialise file-backed values before the first step of a FRESH fit.

        Runs after checkpoint restore: when a full checkpoint was loaded
        (resume or `load_from_checkpoint`) materialise is skipped entirely and
        the values come from the state_dict — `Normaliser.forward` raises if a
        checkpoint lacked them. On an ``--init_from`` warm start the load is
        PARTIAL, so materialise is SELECTIVE: exactly the config modules that
        received no checkpoint weights are materialised (a newly-added
        `Normaliser` reads its norm_dict; retained modules keep loaded stats).
        Re-arms the first-batch guard first, so a resumed fit is guarded too.
        """
        self._arm_guard()
        if self.materialised or self.loaded_from_checkpoint:
            return
        targets = self._graph_modules
        if self._init_warm_started:
            targets = {n: m for n, m in targets.items() if n not in self._init_loaded_modules}
        self._run_preflights(targets)
        materialise_all(targets)
        self.materialised = True

    def train(self, mode: bool = True) -> SaltModule:
        """Set training mode, then re-assert ``eval()`` on the schedule's frozen
        modules. Lightning calls ``model.train()`` at every train-epoch start,
        which would otherwise un-eval a frozen module (re-enabling dropout /
        running-stat updates); this override keeps frozen modules in eval across
        epoch boundaries. No-op when nothing is frozen.
        """
        super().train(mode)
        for name in self.training_controller.frozen_module_names if mode else ():
            self.net[name].eval()
        return self

    def on_after_backward(self) -> None:
        """Reducer-safe mode only: clear the frozen modules' gradients each step,
        after the DDP reducer has finished all-reducing them. Frozen params keep
        ``requires_grad=True`` (to stay in the reducer across freeze flips), so
        they accumulate a gradient every backward that is never stepped; clearing
        it here stops a frozen stage's gradient from surviving to the first
        optimizer step after the module is unfrozen. No-op off reducer-safe mode
        (frozen params have ``requires_grad=False`` there and never get a grad).
        """
        controller = self.training_controller
        if controller.reducer_safe_freeze and controller.frozen_module_names:
            clear_frozen_grads(self.net, controller.frozen_module_names)

    # -- steps ---------------------------------------------------------------------

    def forward(self, batch: Mapping[str, Any] | Bundle, mode: Mode = Mode.TEST) -> Bundle:
        """Run the compiled plan for `mode` over a batch: adopts a dict batch into
        a `Bundle` (or reuses one), and returns the bundle with the mode's
        produces merged in. Raises `ConfigError` if `mode`'s plan wasn't compiled.

        The run is GUARDED (executor ``debug=True``: undeclared reads, in-place
        mutation, `NonFiniteError`) when `debug` is set, on every sanity-check
        batch, and on the mode's first batch since the last fit/validation/test
        start (or construction). A guard failure (`UndeclaredAccessError`,
        `MutationError`, `NonFiniteError`) goes through `_localise_non_finite`:
        the batch is saved and a `RuntimeError` raised.
        """
        executor = self._executors.get(mode)
        if executor is None:
            raise ConfigError(
                f"no compiled plan for mode {mode.name} — run under trainer.fit/test or call "
                "compile_mode() first"
            )
        bundle = batch if isinstance(batch, Bundle) else Bundle(dict(batch))
        guard = (
            self.debug
            or self._guard_pending.pop(mode, False)
            or bool(getattr(getattr(self, "_trainer", None), "sanity_checking", False))
        )
        if not guard:
            return executor.run(bundle)
        try:
            with self._guard_context():
                return executor.run(bundle, debug=True)
        except _GUARD_ERRORS as err:
            self._localise_non_finite(batch, mode, err)
            raise  # unreachable: the handler always raises

    def on_validation_start(self) -> None:
        """Re-arm the first-batch guard (see `forward`)."""
        self._arm_guard()

    def on_test_start(self) -> None:
        """Re-arm the first-batch guard (see `forward`)."""
        self._arm_guard()

    def _arm_guard(self) -> None:
        """Guard the next FIT, VAL and TEST batch."""
        self._guard_pending = dict.fromkeys(_GUARDED_MODES, True)

    def _guard_context(self) -> AbstractContextManager[Any]:
        """Run a guarded batch eagerly under ``--compile``: the read-tracking view never
        reaches dynamo, so the compiled code is neither invalidated nor recompiled.
        """
        return torch.compiler.set_stance("force_eager") if self._compiled else nullcontext()

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> dict[str, Any]:
        """One FIT step: run the plan, log losses, return ``{"loss": total,
        "bundle": Bundle}``; a non-finite total goes through `_localise_non_finite`.
        """
        del batch_idx
        self._snapshot_rng()
        bundle = self(batch, Mode.FIT)
        total = bundle.get("loss.total")
        if not torch.isfinite(total):
            self._localise_non_finite(batch, Mode.FIT, f"loss.total = {total.item()}")
        self._log_losses(bundle, stage="train")
        return {"loss": total, "bundle": bundle}

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> dict[str, Any]:
        """One VAL step — mirrors `training_step` with the VAL plan."""
        del batch_idx
        self._snapshot_rng()
        bundle = self(batch, Mode.VAL)
        total = bundle.get("loss.total")
        if not torch.isfinite(total):
            self._localise_non_finite(batch, Mode.VAL, f"loss.total = {total.item()}")
        self._log_losses(bundle, stage="val")
        return {"loss": total, "bundle": bundle}

    def test_step(self, batch: dict[str, Any], batch_idx: int) -> Bundle:
        """One TEST step: runs the TEST plan, returning the executed bundle
        (``preds.*`` + ``meta.rows`` for writers).
        """
        del batch_idx
        self._snapshot_rng()
        return self(batch, Mode.TEST)

    # -- non-finite / contract failure handling ------------------------------------

    def _snapshot_rng(self) -> None:
        """Record the pre-forward RNG state (CPU, plus CUDA once initialised) for a replay."""
        cuda = None
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            cuda = torch.cuda.get_rng_state_all()
        self._pre_forward_rng = {"cpu": torch.get_rng_state(), "cuda": cuda}

    def _localise_non_finite(
        self, batch: Mapping[str, Any] | Bundle, mode: Mode, reason: str | GraphError
    ) -> NoReturn:
        """The ONE failure handler: save the batch, then raise `RuntimeError`.

        `reason` is a `GraphError` from a guarded run (re-raised with the save
        note) or a non-finite ``loss.total`` description. A non-finite loss is
        replayed once with ``debug=True`` under ``no_grad``, from the
        pre-forward RNG state, inside the trainer precision plugin's
        ``forward_context`` and with the module training flags as they are, so
        `NonFiniteError` names the first module that produced NaN/Inf; a finite
        replay reports that the failure was not reproduced, and any state the
        replay could not restore is listed. A failed save or replay never masks
        the original failure. No ``torch.distributed`` collective runs here: a
        rank-local failure must not hang its peers, which abort through the
        process group's error handling once this rank raises.
        """
        saved = self._save_failing_batch(batch, mode)
        guard_error = reason if isinstance(reason, GraphError) else None
        if guard_error is not None:  # already localised by the guarded run itself
            raise RuntimeError(f"{guard_error}; {saved}") from guard_error
        missing: list[str] = []
        rng = self._pre_forward_rng
        if rng is None:
            missing.append("no pre-forward RNG snapshot")
        else:
            torch.set_rng_state(rng["cpu"])
            if rng["cuda"] is not None:
                torch.cuda.set_rng_state_all(rng["cuda"])
        plugin = getattr(getattr(self, "_trainer", None), "precision_plugin", None)
        if plugin is None:
            missing.append("no trainer precision context")
        precision = nullcontext() if plugin is None else plugin.forward_context()
        unreproduced = f"; state not reproduced: {', '.join(missing)}" if missing else ""
        replay = batch.data if isinstance(batch, Bundle) else batch
        try:
            with torch.no_grad(), self._guard_context(), precision:
                self._executors[mode].run(Bundle(dict(replay)), debug=True)
        except NonFiniteError as err:
            raise RuntimeError(f"{err}{unreproduced}; {saved}") from err
        except Exception as err:
            raise RuntimeError(
                f"[mode={mode.name}] {reason}; the diagnostic re-run raised "
                f"{type(err).__name__}: {err}{unreproduced}; {saved}"
            ) from err
        raise RuntimeError(
            f"[mode={mode.name}] loss.total is non-finite but a diagnostic forward re-run was "
            "finite; the failure was not reproduced and its origin is unresolved. Stochastic "
            "execution, mutable state, precision context, or earlier optimizer updates may "
            f"contribute ({reason}{unreproduced}); {saved}"
        )

    def _save_failing_batch(self, batch: Mapping[str, Any] | Bundle, mode: Mode) -> str:
        """``torch.save`` the batch (+ RNG state, step, mode) as
        ``non_finite_batch_<mode>_step<N>_rank<R>.pt`` under the trainer's
        ``default_root_dir`` (the run dir; ``log_dir`` is avoided because it
        broadcasts) or the cwd; returns the message tail — the path, or the save
        failure.
        """
        trainer = getattr(self, "_trainer", None)
        step = int(getattr(trainer, "global_step", 0) or 0)
        rank = int(getattr(trainer, "global_rank", 0) or 0)
        root = Path(getattr(trainer, "default_root_dir", None) or Path.cwd())
        path = root / f"non_finite_batch_{mode.name.lower()}_step{step}_rank{rank}.pt"
        payload = {
            "batch": batch.data if isinstance(batch, Bundle) else dict(batch),
            "rng": self._pre_forward_rng,
            "global_step": step,
            "mode": mode.name,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
        except Exception as err:  # noqa: BLE001 - a save failure must not mask the real one
            return f"saving the batch to {path} failed ({type(err).__name__}: {err})"
        return f"batch saved to {path}"

    def on_train_epoch_end(self) -> None:
        """Call ``epoch_end`` on every loss module that has one (DWA rederives its weights)."""
        for loss in self._loss_sums:
            if callable(epoch_end := getattr(loss, "epoch_end", None)):
                epoch_end()

    def _log_losses(self, bundle: Bundle, stage: str) -> None:
        """Log ``{stage}/loss``, ``{stage}/{task}_loss`` and every ``diag.<name>`` as
        ``{stage}/<name>``.

        ``prog_bar=True``: without it a fit with the default
        ``logger: false`` shows no loss feedback at all — an added aux task
        would train invisibly.
        """
        sync_dist = self._trainer is not None and len(self.trainer.device_ids) > 1
        self.log(f"{stage}/loss", bundle.get("loss.total"), sync_dist=sync_dist, prog_bar=True)
        for task, value in bundle.subtree("losses").items():
            self.log(f"{stage}/{task}_loss", value, sync_dist=sync_dist, prog_bar=True)
        for key in bundle.keys():  # noqa: SIM118 - Bundle is not a Mapping
            if key.startswith("diag."):
                self.log(
                    f"{stage}/{key.removeprefix('diag.')}", bundle.get(key), sync_dist=sync_dist
                )

    # -- optimizer -----------------------------------------------------------------

    def configure_optimizers(self) -> tuple[list[Optimizer], list[dict]]:
        """Build the active stage's optimizer (over TRAINABLE params only — frozen
        modules are excluded entirely) + its LR scheduler. Re-invoked by the
        `TrainingScheduleCallback` at each stage boundary via
        ``trainer.strategy.setup_optimizers``. The scheduler is the default
        step-interval OneCycleLR over the stage's step allocation, unless the stage
        declares an `lr_scheduler` — then that class is instantiated over
        the freshly-built optimizer instead.
        """
        controller = self.training_controller
        lrs, optimizer_name = controller.active_optim_config()
        optimizer_class = resolve_optimizer_class(optimizer_name, self.mup_cfg)
        # Optimizer owns only the active stage's TRAINABLE params: those with
        # requires_grad NOT under a frozen module's prefix. Keying off the frozen
        # SET (not just requires_grad) also excludes a reducer-safe frozen module,
        # whose params keep requires_grad=True — so weight decay never touches a
        # frozen param either. In the default freeze mode this selects the exact
        # same set as the old requires_grad filter (bitwise parity).
        named_trainable = trainable_named_params(
            self.named_parameters(), controller.frozen_module_names
        )
        opt = build_optimizer(optimizer_class, named_trainable, lrs, self.optimizer_kwargs)
        stage = controller.schedule.stages[controller.current_stage_index]
        if stage.lr_scheduler is not None:
            return [opt], [build_stage_lr_scheduler(opt, stage.lr_scheduler)]
        total_steps = int(controller.stage_total_steps(self.trainer))
        return [opt], [
            build_onecycle_scheduler(opt, lrs, total_steps, step_stage=stage.is_sample_stage)
        ]

    # -- checkpoints: schema + plan hashes, never Plan objects --------------------

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Serialise the resolved schema + per-mode plan hashes + the active
        training-schedule stage under `CKPT_KEY` (Plans aren't picklable; the
        hash is the integrity check). ``schedule.stage_index`` is the stage
        whose optimizer state this checkpoint carries; on resume it is restored
        BEFORE the optimizer rebuild so the state_dict shapes match. Epoch-
        boundary granular: a mid-epoch checkpoint restores the same stage's
        optimizer, with any pending transition re-evaluated at next epoch start.
        """
        if self.schema is None:
            warnings.warn(
                "saving a SaltModule checkpoint before bind — no schema/plan hashes recorded",
                stacklevel=2,
            )
            return
        checkpoint[CKPT_KEY] = {
            # schema.datasets is intentionally NOT serialised — materialise is
            # skipped on checkpoint load, so the stream->dataset map is never
            # needed again once the buffers are restored from the state_dict
            "schema": {
                "widths": dict(self.schema.widths),
                "fields": {key: list(val) for key, val in self.schema.fields.items()},
            },
            "plan_hashes": {mode.name: plan.plan_hash for mode, plan in self.plans.items()},
            "schedule": self.training_controller.checkpoint_state(),
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Runs before the state-dict load on both restore paths: verifies plan
        hashes (fatal on FIT mismatch via `_verify_ckpt_hash`), binds from the
        checkpoint's stored schema if not yet bound, strips a ``--compile``-added
        ``_orig_mod.`` state_dict prefix, rejects the v1 (``ModelWrapper``)
        state-dict layout with `ConfigError` (via
        `salt.model.checkpoint.reject_v1_and_strip_orig_mod`), and (on a fit resume
        of a multi-stage schedule) restores the saved stage index + freeze mask
        BEFORE the optimizer is rebuilt (see
        `TrainingController.restore_schedule_stage`). Marks the instance
        checkpoint-loaded (disables `materialise`). Under ``trainer.validate``
        (``salt validate``) it also restores the checkpoint's fit-loop progress
        (`_restore_fit_progress_for_validate`).
        """
        state_dict = checkpoint.get("state_dict")
        cleaned = reject_v1_and_strip_orig_mod(state_dict)
        if cleaned is not state_dict:
            checkpoint["state_dict"] = cleaned

        self.loaded_from_checkpoint = True
        trainer = getattr(self, "_trainer", None)  # None on a bare instance (no __init__ ran)
        if getattr(getattr(trainer, "state", None), "fn", None) == TrainerFn.VALIDATING:
            self._restore_fit_progress_for_validate(checkpoint)
        payload = checkpoint.get(CKPT_KEY)
        if payload is None:
            warnings.warn(
                "checkpoint has no 'salt_core' payload (not written by SaltModule?) — "
                "schema/plan-hash verification skipped",
                stacklevel=2,
            )
            return
        self._ckpt_plan_hashes = dict(payload.get("plan_hashes", {}))
        for mode, plan in self.plans.items():
            self._verify_ckpt_hash(mode, plan)
        if not self.bound:
            stored = payload["schema"]
            widths = dict(stored["widths"])
            fields = {key: tuple(val) for key, val in stored.get("fields", {}).items()}
            self._bind(ResolvedSchema(widths=widths, fields=fields))
        # Re-establish the saved stage + freeze mask while the model is bound but
        # the optimizer is NOT yet built (Lightning restore order: setup("fit") ->
        # on_load_checkpoint -> configure_optimizers -> restore_optimizers), so
        # configure_optimizers builds a stage-k optimizer whose state_dict shape
        # matches the saved stage-k state.
        self.training_controller.restore_schedule_stage(payload.get("schedule"), self._trainer)

    def _restore_fit_progress_for_validate(self, checkpoint: dict[str, Any]) -> None:
        """`salt validate`: load the checkpoint's fit-loop progress so ``trainer.current_epoch``
        / ``trainer.global_step`` equal its ``epoch`` / ``global_step`` (Lightning's
        ``restore_loops`` restores only the validate loop off-fit). Hook order in
        ``Trainer._run``: ``_call_setup_hook`` -> ``_restore_modules_and_callbacks`` (THIS hook,
        before the state-dict load) -> ``restore_training_state`` (validate loop only) ->
        ``_evaluation_loop.run`` -> ``setup_data`` -> `SaltDataModule.get_dataloader` reads
        ``trainer.current_epoch`` (the streaming epoch seed) and the plotters stamp
        ``step<global_step>``. Raises `ConfigError` when the checkpoint lacks ``epoch`` /
        ``global_step`` / ``loops.fit_loop`` or the restored counters disagree with them.
        """
        meta = {key: checkpoint.get(key) for key in ("epoch", "global_step")}
        loops = checkpoint.get("loops") or {}
        if any(not isinstance(v, int) for v in meta.values()) or "fit_loop" not in loops:
            raise ConfigError(
                "salt validate needs a Lightning fit checkpoint with integer epoch/global_step "
                f"and loops.fit_loop progress (got epoch={meta['epoch']!r}, "
                f"global_step={meta['global_step']!r}, loops={sorted(loops)}) — cannot "
                "restore the validation epoch/step"
            )
        trainer = self._trainer
        trainer.fit_loop.load_state_dict(loops["fit_loop"])
        got = (int(trainer.current_epoch), int(trainer.global_step))
        want = (meta["epoch"], meta["global_step"])
        if got != want:
            raise ConfigError(
                f"salt validate restored (epoch, global_step)={got} but the checkpoint records "
                f"{want} — unsupported loop layout / optimisation mode"
            )
        _LOG.info(
            f"salt validate: restored checkpoint progress epoch={got[0]} global_step={got[1]}"
        )

    def _verify_ckpt_hash(self, mode: Mode, plan: Plan) -> None:
        """Compare a compiled plan's hash with the checkpoint's stored hash;
        raises `ConfigError` on a FIT mismatch, other modes warn and continue.
        """
        stored = self._ckpt_plan_hashes.get(mode.name)
        if stored is None or stored == plan.plan_hash:
            return
        msg = (
            f"plan-hash mismatch for mode {mode.name}: checkpoint has {stored[:16]}…, the "
            f"current config compiles {plan.plan_hash[:16]}… — the module graph or dataset "
            "boundary changed since the checkpoint was written"
        )
        if mode is Mode.FIT:
            raise ConfigError(msg)
        warnings.warn(f"{msg} — continuing (non-FIT modes warn only)", stacklevel=2)
