"""Build the optimizer and LR scheduler from ``class_path`` / ``init_args`` config blocks."""

from __future__ import annotations

import importlib
import inspect
import math
from collections.abc import Callable
from typing import Any

from torch import nn
from torch.optim import AdamW, Optimizer

from salt.optim.hybrid_muon_adamw import HybridMuonAdamW

_LIGHTNING_KEYS = ("interval", "frequency", "monitor", "strict", "name")
_EXAMPLE = """model:
  optimizer_config:
    class_path: torch.optim.AdamW
    init_args: {lr: 1.0e-7, weight_decay: 1.0e-5}
  lrs_config:
    class_path: torch.optim.lr_scheduler.OneCycleLR
    init_args: {max_lr: 5.0e-4, pct_start: 0.1, div_factor: 5000.0, final_div_factor: 1.0}
    interval: step"""


def _parse(cfg: Any, name: str) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Split a config block into its class, ``init_args`` and Lightning keys.

    Parameters
    ----------
    cfg : Any
        The ``class_path`` / ``init_args`` block.
    name : str
        Name of the block, used in the error message.

    Returns
    -------
    tuple[Any, dict[str, Any], dict[str, Any]]
        The class, its constructor arguments and the Lightning scheduler keys.

    Raises
    ------
    ValueError
        If ``cfg`` is not a dict with a ``class_path``.
    """
    if not isinstance(cfg, dict) or "class_path" not in cfg:
        raise ValueError(
            f"model.{name} must be a dict with a class_path, e.g.\n{_EXAMPLE}\n"
            "See 'Optimiser & Learning Rate Schedule' in docs/configuration.md."
        )
    cfg = dict(cfg)
    module, _, attr = cfg.pop("class_path").rpartition(".")
    init_args = dict(cfg.pop("init_args", None) or {})
    extra = {k: cfg.pop(k) for k in _LIGHTNING_KEYS if k in cfg}
    # jsonargparse puts `--model.<block>.init_args.<key>=v` overrides at the top level
    init_args.update(cfg)
    return getattr(importlib.import_module(module), attr), init_args, extra


def build_optimizer(
    module: nn.Module, optimizer_config: dict[str, Any] | None, mup: Any = None
) -> Optimizer:
    """Build the optimizer described by ``optimizer_config`` for ``module``.

    Parameters
    ----------
    module : nn.Module
        Module whose parameters are optimized.
    optimizer_config : dict[str, Any] | None
        The ``model.optimizer_config`` block.
    mup : Any, optional
        The model's muP configuration; if set, ``torch.optim.AdamW`` becomes ``mup.MuAdamW``.

    Returns
    -------
    Optimizer
        The optimizer.
    """
    cls, init_args, _ = _parse(optimizer_config, "optimizer_config")
    params = module.named_parameters() if issubclass(cls, HybridMuonAdamW) else module.parameters()
    factory: Callable[..., Optimizer] = cls
    if mup and cls is AdamW:
        try:
            from mup import MuAdamW  # noqa: PLC0415
        except ImportError:
            pass
        else:
            factory = MuAdamW
    return factory(params, **init_args)


def build_scheduler(
    optimizer: Optimizer, lrs_config: dict[str, Any], trainer: Any
) -> dict[str, Any]:
    """Build the Lightning scheduler dict described by ``lrs_config``.

    Parameters
    ----------
    optimizer : Optimizer
        Optimizer to schedule.
    lrs_config : dict[str, Any]
        The ``model.lrs_config`` block.
    trainer : Any
        Lightning trainer, used to fill ``total_steps`` / ``T_max`` when unset.

    Returns
    -------
    dict[str, Any]
        ``{"scheduler": ..., "interval": ...}`` plus any other Lightning keys given.

    Raises
    ------
    ValueError
        If ``total_steps`` / ``T_max`` must be set but cannot be inferred.
    """
    cls, init_args, extra = _parse(lrs_config, "lrs_config")
    interval = extra.setdefault("interval", "step")
    accepted = inspect.signature(cls).parameters
    keys = [k for k in ("total_steps", "T_max") if k in accepted and k not in init_args]
    if "epochs" in init_args and "steps_per_epoch" in init_args and "total_steps" in keys:
        keys.remove("total_steps")
    if keys:
        horizon = trainer.estimated_stepping_batches if interval == "step" else trainer.max_epochs
        frequency = extra.get("frequency", 1)
        finite = isinstance(horizon, int | float) and math.isfinite(horizon) and horizon > 0
        if frequency != 1 or not finite:
            raise ValueError(
                f"Set {keys} in model.lrs_config.init_args: salt only infers it for frequency 1 "
                f"and a finite training length (frequency={frequency}, trainer horizon={horizon})."
            )
        init_args.update(dict.fromkeys(keys, int(horizon)))
    no_momentum = not {"momentum", "betas"} & set(optimizer.defaults)
    if "cycle_momentum" in accepted and "cycle_momentum" not in init_args and no_momentum:
        init_args["cycle_momentum"] = False
    return {"scheduler": cls(optimizer, **init_args), **extra}
