"""LossSum, LossGLS and LossDWA loss-combination GraphModules."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import torch
import torch.distributed as dist
from torch import Tensor

from salt.graph.bundle import Bundle
from salt.graph.errors import ConfigError
from salt.graph.spec import (
    IO,
    GraphModule,
    Mode,
    TensorSpec,
    flatten_spec,
    unflatten_spec,
)
from salt.model.base import SaltModelModule


class LossSum(SaltModelModule):
    """Weighted sum of per-task losses -> ``loss.total``.

    Per-task weights are applied INSIDE the tasks, so the default here is a
    plain sum; `weights` is an extra per-loss-key multiplier.

    The ``losses.**`` auto-collection is a framework wildcard: since the
    kernel rejects wildcard *requires*, narrowing happens framework-side —
    `collect_loss_keys` scans sibling modules' declared produces and `narrow`
    fixes the concrete key list before plan compilation. An explicit
    ``losses:`` config list skips collection entirely.
    """

    def __init__(
        self,
        losses: Sequence[str] | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        """Capture config; ``losses=None`` defers to framework narrowing.

        Parameters
        ----------
        losses : Sequence[str] | None, optional
            Explicit loss keys (``"losses.<task>"`` or bare task names), by
            default None (auto-collected via `collect_loss_keys`/`narrow`).
        weights : Mapping[str, float] | None, optional
            Per-loss multipliers keyed like `losses`, default 1.0 each.
        """
        super().__init__()
        self._loss_keys: tuple[str, ...] | None = None
        self.weights = {_loss_key(k): float(v) for k, v in (weights or {}).items()}
        self._active: tuple[str, ...] | None = None
        if losses is not None:
            self._set_loss_keys(tuple(_loss_key(k) for k in losses))

    def resolve_active(self, skip: Iterable[str]) -> tuple[str, ...]:
        """The narrowed keys minus `skip` (bare or dotted); ConfigError on an unknown key or
        when nothing is left.
        """
        assert self._loss_keys is not None
        drop = {_loss_key(k) for k in skip}
        if unknown := sorted(drop - set(self._loss_keys)):
            raise ConfigError(
                f"LossSum {self.name!r}: skip_losses names unknown loss key(s) {unknown} — "
                f"the summed keys are {list(self._loss_keys)}"
            )
        if not (keep := tuple(k for k in self._loss_keys if k not in drop)):
            raise ConfigError(
                f"LossSum {self.name!r}: skip_losses removes every summed loss — a stage must "
                "train at least one"
            )
        return keep

    def set_active(self, keys: tuple[str, ...] | None) -> None:
        """Restrict `declare_io`/`forward` to `keys`; ``None`` = every narrowed key."""
        self._active = keys

    def _set_loss_keys(self, keys: tuple[str, ...]) -> None:
        """Fix the summed loss keys; reject weight entries that name none of them."""
        if unknown := sorted(set(self.weights) - set(keys)):
            raise ConfigError(
                f"LossSum: weights for unknown loss keys {unknown} — summed keys are {list(keys)}"
            )
        self._loss_keys = keys

    @property
    def narrowed(self) -> bool:
        """Whether the loss-key list is fixed (explicit config or `narrow`)."""
        return self._loss_keys is not None

    @staticmethod
    def collect_loss_keys(
        modules: Mapping[str, GraphModule], mode: Mode = Mode.FIT
    ) -> tuple[str, ...]:
        """Scan sibling modules (LossSum instances skipped) for declared ``losses.*`` produces.

        Returns all declared loss keys, in module-dict declaration order.
        """
        return tuple(
            key
            for module in modules.values()
            if not isinstance(module, LossSum)
            for key, spec in flatten_spec(module.declare_io(mode).produces).items()
            if key.startswith("losses.") and spec.active_in(mode)
        )

    def narrow(self, loss_keys: Iterable[str]) -> None:
        """Fix the concrete loss-key list (framework-side ``losses.**`` narrowing).

        Raises
        ------
        ConfigError
            If explicit ``losses:`` config already fixed the keys, the list
            is empty, or a configured weight names no key.
        """
        if self._loss_keys is not None:
            raise ConfigError(
                f"LossSum {self.name!r}: loss keys already fixed to {list(self._loss_keys)}"
            )
        keys = tuple(_loss_key(k) for k in loss_keys)
        if not keys:
            raise ConfigError(
                f"LossSum {self.name!r}: narrowed to an empty loss-key list — no module "
                "declares a losses.* produce"
            )
        self._set_loss_keys(keys)

    def declare_io(self, mode: Mode) -> IO:
        """Declare the narrowed loss keys -> ``loss.total`` (TRAINING only); raises if unfixed."""
        if not (mode & Mode.TRAINING):
            return IO(requires={}, produces={})
        if self._loss_keys is None:
            raise ConfigError(
                f"LossSum {self.name!r}: loss keys not fixed — pass losses: in config or let "
                "the framework narrow via collect_loss_keys()/narrow() before compile "
                "(losses.** is a framework wildcard)"
            )
        loss_spec = TensorSpec(shape=(), kind="loss", modes=Mode.TRAINING)
        return IO(
            requires=unflatten_spec(dict.fromkeys(self._active or self._loss_keys, loss_spec)),
            produces=unflatten_spec({"loss.total": loss_spec}),
        )

    def forward(self, b: Bundle, mode: Mode) -> dict[str, Tensor]:
        """Sum the (optionally weighted) loss leaves -> ``{"loss.total": scalar}``."""
        del mode
        assert self._loss_keys is not None, "forward before declare_io narrowing"
        # list, not generator: dynamo refuses to reconstruct a generator whose
        # closure mutates and drops the frame to eager. Summation order is
        # unchanged, so this stays bit-for-bit identical.
        keys = self._active or self._loss_keys
        total = sum([self.weights.get(key, 1.0) * b.get(key) for key in keys])  # noqa: C419
        return {"loss.total": total}


class LossGLS(LossSum):
    """Geometric-mean (GLS) combination of per-task losses -> ``loss.total``.

    Subclasses `LossSum` to share the ``losses.**`` framework wildcard,
    `declare_io`, and the `collect_loss_keys`/`narrow` integration. The
    combination rule (`forward`) is the n-task geometric mean
    ``(∏ losses)^(1/n)``, written as a sum with detached per-task weights
    ``w_i = L/(n*L_i)``, which gives the same value and gradient. The weights
    are published as ``diag.<task>_gls_weight`` for logging.

    GLS does NOT utilise loss weights — the geometric mean of per-task losses
    is only meaningful when no task is pre-scaled (a weighted task loss
    ``w*L`` would contribute ``w^(1/n)`` to the product, an arbitrary rescale
    of the mean). Two weight surfaces are both guarded to 1.0: this module's
    per-loss ``weights`` (rejected in ``__init__``), and the task-side
    ``weight`` applied inside each task head (checked via
    `check_task_weights`, called by `SaltModule.__init__` before any plan
    compiles, since this module can't see sibling task state at construction).
    """

    def __init__(
        self,
        losses: Sequence[str] | None = None,
        weights: Mapping[str, float] | None = None,
        gls_weight_floor: float = 0.0,
    ) -> None:
        """Capture config; reject any per-loss weight (GLS ignores weights).

        Parameters
        ----------
        losses : Sequence[str] | None, optional
            Explicit loss keys (``"losses.<task>"`` or bare task names), by
            default None (auto-collected, as for `LossSum`).
        weights : Mapping[str, float] | None, optional
            Accepted only for parity with the `LossSum` signature: any entry
            != 1.0 is rejected.
        gls_weight_floor : float, optional
            Lower bound on each task weight, as a fraction of the uniform weight
            ``1/n``. With a floor the total is no longer the geometric mean. By
            default 0.0, plain GLS.

        Raises
        ------
        ConfigError
            If any configured weight is not 1.0 (GLS ignores weights — set
            them to 1, or use `LossSum` for a weighted sum), or if
            `gls_weight_floor` is negative.
        """
        super().__init__(losses=losses, weights=weights)
        if gls_weight_floor < 0.0:
            raise ConfigError(f"LossGLS: gls_weight_floor must be >= 0, got {gls_weight_floor}")
        self.gls_weight_floor = float(gls_weight_floor)
        # exact == 1.0 is the faithful semantic; weights are config literals,
        # never computed values
        if bad := {k: v for k, v in self.weights.items() if v != 1.0}:
            raise ConfigError(
                f"LossGLS: per-loss weights are not utilised by the geometric mean — got "
                f"{bad}; set all weights to 1.0, or use LossSum for a weighted sum "
                "(v1 modelwrapper.py:139-142)"
            )

    @staticmethod
    def check_task_weights(modules: Mapping[str, GraphModule]) -> None:
        """Assert every loss-producing task carries ``weight == 1.0``.

        Called by `SaltModule.__init__` when a `LossGLS` is present, BEFORE
        any `declare_io`/compile, so a weighted task under GLS fails loudly at
        assembly rather than silently rescaling the geometric mean. Modules
        without a numeric ``weight`` attribute are ignored. Raises
        `ConfigError` naming each offending task.
        """
        _reject_task_weights(modules, "LossGLS: GLS")

    def declare_io(self, mode: Mode) -> IO:
        """As `LossSum`, plus one ``diag.<task>_gls_weight`` per summed loss (TRAINING only)."""
        io = super().declare_io(mode)
        if not (mode & Mode.TRAINING):
            return io
        assert self._loss_keys is not None
        weight = TensorSpec(shape=(), kind="meta", modes=Mode.TRAINING)
        diag = {_diag_key(key, "gls"): weight for key in self._active or self._loss_keys}
        return IO(
            requires=io.requires, produces=unflatten_spec({**flatten_spec(io.produces), **diag})
        )

    def forward(self, b: Bundle, mode: Mode) -> dict[str, Tensor]:
        """Combine the loss leaves by their geometric mean, via detached per-task weights."""
        assert self._loss_keys is not None, "forward before declare_io narrowing"
        keys = self._active or self._loss_keys
        losses = torch.stack([b.get(key) for key in keys])
        with torch.no_grad():
            # at least fp32 under mixed precision
            mean_losses = losses.to(torch.promote_types(losses.dtype, torch.float32))
            # the same training weights on every rank; FIT only, as streamed validation can
            # give the ranks different batch counts
            distributed = dist.is_available() and dist.is_initialized()
            if mode is Mode.FIT and distributed and dist.get_world_size() > 1:
                mean_losses = mean_losses.clone()
                dist.all_reduce(mean_losses)
                mean_losses /= dist.get_world_size()
            # log space: a running product under- or overflows as the losses shrink
            geo_mean = torch.exp(torch.log(mean_losses).mean())
            weights = geo_mean / (len(keys) * mean_losses)
            if self.gls_weight_floor > 0.0:
                weights = weights.clamp_min(self.gls_weight_floor / len(keys))
            # a zero task loss keeps the geometric mean's total of 0, with zero gradients
            weights = torch.where(geo_mean == 0, 0.0, weights)
        out = {_diag_key(key, "gls"): w for key, w in zip(keys, weights, strict=True)}
        out["loss.total"] = (weights * losses).sum()
        return out


class LossDWA(LossSum):
    """Dynamic weight averaging (DWA) of per-task losses -> ``loss.total``.

    Each task's weight follows how its loss changed over the last two training
    epochs (Liu et al., https://arxiv.org/abs/1803.10704):
    ``w_i = n * softmax(r_i / T)`` with ``r_i = L_i(t-1) / L_i(t-2)``, so a task
    whose loss falls slowly, or rises, gets more weight. The weights sum to ``n``
    and are fixed within an epoch; the first two epochs, and the first two of
    every stage that changes the active losses, use uniform weights. As in the
    paper the ratios are unbounded, so a loss that jumps by orders of magnitude
    can take most of the weight. The epoch means are averaged over all ranks.

    The loss history lives in buffers, so a checkpoint saves and restores it.
    The weights are published as ``diag.<task>_dwa_weight`` for logging. Like
    `LossGLS`, per-loss and per-task weights must be 1.0.
    """

    def __init__(
        self,
        losses: Sequence[str] | None = None,
        weights: Mapping[str, float] | None = None,
        dwa_temperature: float = 2.0,
    ) -> None:
        """Capture config; reject any per-loss weight (DWA sets its own).

        Parameters
        ----------
        losses : Sequence[str] | None, optional
            Explicit loss keys (``"losses.<task>"`` or bare task names), by
            default None (auto-collected, as for `LossSum`).
        weights : Mapping[str, float] | None, optional
            Accepted only for parity with the `LossSum` signature: any entry
            != 1.0 is rejected.
        dwa_temperature : float, optional
            Softmax temperature ``T``; larger values keep the weights closer to
            uniform. By default 2.0, as in the paper.

        Raises
        ------
        ConfigError
            If any configured weight is not 1.0, or `dwa_temperature` is not positive.
        """
        super().__init__(losses=losses, weights=weights)
        if dwa_temperature <= 0.0:
            raise ConfigError(f"LossDWA: dwa_temperature must be > 0, got {dwa_temperature}")
        self.dwa_temperature = float(dwa_temperature)
        if bad := {k: v for k, v in self.weights.items() if v != 1.0}:
            raise ConfigError(
                f"LossDWA: per-loss weights are not utilised by DWA — got {bad}; set all "
                "weights to 1.0, or use LossSum for a weighted sum"
            )

    @staticmethod
    def check_task_weights(modules: Mapping[str, GraphModule]) -> None:
        """Raise `ConfigError` unless every loss-producing task has ``weight == 1.0``."""
        _reject_task_weights(modules, "LossDWA: DWA")

    def _set_loss_keys(self, keys: tuple[str, ...]) -> None:
        """Fix the loss keys and size the history buffers to them."""
        super()._set_loss_keys(keys)
        n = len(keys)
        # the epoch means of the last two epochs (NaN = none yet), the weights derived
        # from them, and the active losses they were derived for
        self.register_buffer("prev", torch.full((n,), float("nan")))
        self.register_buffer("prev2", torch.full((n,), float("nan")))
        self.register_buffer("dwa_weights", torch.ones(n))
        self.register_buffer("history_active", torch.zeros(n, dtype=torch.bool))
        # this epoch's running loss sums; a resumed epoch starts them again
        self.register_buffer("active", torch.ones(n, dtype=torch.bool), persistent=False)
        self.register_buffer("epoch_sums", torch.zeros(n), persistent=False)
        self.register_buffer("epoch_steps", torch.zeros(()), persistent=False)

    def set_active(self, keys: tuple[str, ...] | None) -> None:
        """As `LossSum`; a changed active set also restarts this epoch's sums."""
        super().set_active(keys)
        assert self._loss_keys is not None
        active = torch.tensor([key in (keys or self._loss_keys) for key in self._loss_keys])
        if not torch.equal(active, self.active.cpu()):
            self.active.copy_(active)
            self.epoch_sums.zero_()
            self.epoch_steps.zero_()

    def declare_io(self, mode: Mode) -> IO:
        """As `LossSum`, plus one ``diag.<task>_dwa_weight`` per summed loss (TRAINING only)."""
        io = super().declare_io(mode)
        if not (mode & Mode.TRAINING):
            return io
        assert self._loss_keys is not None
        weight = TensorSpec(shape=(), kind="meta", modes=Mode.TRAINING)
        diag = {_diag_key(key, "dwa"): weight for key in self._active or self._loss_keys}
        return IO(
            requires=io.requires, produces=unflatten_spec({**flatten_spec(io.produces), **diag})
        )

    def forward(self, b: Bundle, mode: Mode) -> dict[str, Tensor]:
        """Weight the loss leaves by this epoch's DWA weights; FIT also accumulates them."""
        assert self._loss_keys is not None, "forward before declare_io narrowing"
        keys = self._active or self._loss_keys
        index = torch.tensor(
            [self._loss_keys.index(key) for key in keys], device=self.active.device
        )
        losses = torch.stack([b.get(key) for key in keys])
        # weights derived for another set of active losses do not apply: uniform until rederived
        current = (self.history_active == self.active).all()
        weights = torch.where(current, self.dwa_weights[index], 1.0)
        if mode is Mode.FIT:
            with torch.no_grad():
                self.epoch_sums.index_add_(0, index, losses.detach().to(self.epoch_sums.dtype))
                self.epoch_steps += 1
        out = {_diag_key(key, "dwa"): w for key, w in zip(keys, weights, strict=True)}
        out["loss.total"] = (weights * losses).sum()
        return out

    def epoch_end(self) -> None:
        """Roll the history forward with this epoch's mean losses and rederive the weights.

        Raises
        ------
        RuntimeError
            If a previous epoch's mean loss is not positive, so no ratio exists.
        """
        if not self.epoch_steps:
            return
        with torch.no_grad():
            totals = torch.cat([self.epoch_sums, self.epoch_steps.reshape(1)])
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(totals)
            means = totals[:-1] / totals[-1]
            self.epoch_sums.zero_()
            self.epoch_steps.zero_()
            if not torch.equal(self.history_active, self.active):
                # a stage changed the active losses: their history starts over
                self.prev.fill_(float("nan"))
                self.history_active.copy_(self.active)
            self.prev2.copy_(self.prev)
            self.prev.copy_(means.where(self.active, float("nan")))
            active = self.active
            if self.prev2[active].isnan().any():
                self.dwa_weights.fill_(1.0)
                return
            if (self.prev2[active] <= 0).any():
                raise RuntimeError(
                    f"LossDWA {self.name!r}: DWA needs positive task losses to form the loss "
                    f"ratio, got epoch means {self.prev2[active].tolist()}"
                )
            ratios = self.prev[active] / self.prev2[active]
            weights = int(active.sum()) * torch.softmax(ratios / self.dwa_temperature, dim=0)
            self.dwa_weights.fill_(1.0)
            self.dwa_weights[active] = weights


def _reject_task_weights(modules: Mapping[str, GraphModule], owner: str) -> None:
    """Raise `ConfigError` naming every loss-producing task whose ``weight`` is not 1.0."""
    offenders = {
        name: float(module.weight)
        for name, module in modules.items()
        if not isinstance(module, LossSum)
        # duck-typed numeric check: LossSum carries `weights` (a dict), not
        # `weight`, and is excluded above regardless
        and isinstance(getattr(module, "weight", None), (int, float))
        and float(module.weight) != 1.0
    }
    if offenders:
        raise ConfigError(
            f"{owner} does not utilise task weights — set all task weights to 1.0, "
            f"got {offenders} (v1 modelwrapper.py:139-142)"
        )


def _diag_key(loss_key: str, kind: str) -> str:
    """The ``diag.`` key of a loss key's `kind` (``gls``/``dwa``) weight."""
    return f"diag.{loss_key.removeprefix('losses.')}_{kind}_weight"


def _loss_key(key: str) -> str:
    """Normalise a configured loss reference to a dotted ``losses.`` key."""
    return key if key.startswith("losses.") else f"losses.{key}"
