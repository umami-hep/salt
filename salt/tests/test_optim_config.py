"""Tests for the class_path / init_args optimizer and LR-scheduler configuration."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml
from jsonargparse import ArgumentParser
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR

from salt.modelwrapper import ModelWrapper
from salt.optim import HybridMuonAdamW, build_optimizer, build_scheduler

BASE_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "base.yaml"
N_STEPS = 200
ADAMW: dict[str, Any] = {
    "class_path": "torch.optim.AdamW",
    "init_args": {"lr": 1e-3, "weight_decay": 1e-5},
}
ONECYCLE: dict[str, Any] = {
    "class_path": "torch.optim.lr_scheduler.OneCycleLR",
    "init_args": {"max_lr": 1e-2, "pct_start": 0.1},
}
HYBRID: dict[str, Any] = {"class_path": "salt.optim.HybridMuonAdamW", "init_args": {"lr": 1e-3}}
COSINE = "torch.optim.lr_scheduler.CosineAnnealingLR"
OLD_LRS: dict[str, Any] = {
    "initial": 1e-7,
    "max": 5e-4,
    "end": 1e-5,
    "pct_start": 0.01,
    "weight_decay": 1e-5,
}


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 3)
        self.norm = nn.LayerNorm(3)
        self.head = nn.Linear(3, 2, bias=False)


def stub_trainer(steps: Any = N_STEPS, epochs: Any = 10) -> SimpleNamespace:
    return SimpleNamespace(estimated_stepping_batches=steps, max_epochs=epochs)


def trajectory(optimizer, scheduler, n: int = N_STEPS) -> list[float]:
    lrs = []
    for i in range(n):
        lrs.append(optimizer.param_groups[0]["lr"])
        if i < n - 1:
            optimizer.step()
            scheduler.step()
    return lrs


def base_model_block() -> dict[str, Any]:
    return yaml.safe_load(BASE_CONFIG.read_text())["model"]


def onecycle_reference(max_lr: float, div_factor: float, final_div_factor: float) -> list[float]:
    optimizer = torch.optim.AdamW(TinyModel().parameters(), lr=1e-7, weight_decay=1e-5)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=max_lr,
        total_steps=N_STEPS,
        div_factor=div_factor,
        final_div_factor=final_div_factor,
        pct_start=0.1,
    )
    return trajectory(optimizer, scheduler)


def test_base_yaml_reproduces_old_schedule() -> None:
    block = base_model_block()
    optimizer = build_optimizer(TinyModel(), block["optimizer_config"])
    sched = build_scheduler(optimizer, block["lrs_config"], stub_trainer())
    assert type(optimizer) is torch.optim.AdamW
    assert isinstance(sched["scheduler"], OneCycleLR)
    assert sched["scheduler"].total_steps == N_STEPS
    assert sched["interval"] == "step"
    reference = onecycle_reference(5e-4, 5e-4 / 1e-7, 1e-7 / 1e-7)
    assert trajectory(optimizer, sched["scheduler"]) == reference


def test_custom_schedulers() -> None:
    cosine: dict[str, Any] = {"class_path": COSINE, "interval": "epoch"}
    sched = build_scheduler(build_optimizer(TinyModel(), ADAMW), cosine, stub_trainer(epochs=12))
    assert isinstance(sched["scheduler"], CosineAnnealingLR)
    assert sched["scheduler"].T_max == 12
    cosine["init_args"] = {"T_max": 7}
    optimizer = build_optimizer(TinyModel(), ADAMW)
    assert build_scheduler(optimizer, cosine, stub_trainer())["scheduler"].T_max == 7

    step: dict[str, Any] = {
        "class_path": "torch.optim.lr_scheduler.StepLR",
        "init_args": {"step_size": 2},
    }
    optimizer = build_optimizer(TinyModel(), ADAMW)
    assert build_scheduler(optimizer, step, stub_trainer())["scheduler"].step_size == 2

    plateau: dict[str, Any] = {
        "class_path": "torch.optim.lr_scheduler.ReduceLROnPlateau",
        "interval": "epoch",
        "frequency": 3,
        "monitor": "val/loss",
    }
    optimizer = build_optimizer(TinyModel(), ADAMW)
    sched = build_scheduler(optimizer, plateau, stub_trainer())
    assert {k: v for k, v in sched.items() if k != "scheduler"} == {
        "interval": "epoch",
        "frequency": 3,
        "monitor": "val/loss",
    }


def test_hybrid_muon_adamw() -> None:
    optimizer = build_optimizer(TinyModel(), HYBRID)
    assert isinstance(optimizer, HybridMuonAdamW)
    assert optimizer.muon_param_names == ["linear.weight"]
    assert build_scheduler(optimizer, ONECYCLE, stub_trainer())["scheduler"].cycle_momentum is False
    optimizer = build_optimizer(TinyModel(), ADAMW)
    assert build_scheduler(optimizer, ONECYCLE, stub_trainer())["scheduler"].cycle_momentum is True


class _ModelArgs:
    def __init__(
        self, lrs_config: dict[str, Any], optimizer_config: dict[str, Any] | None = None
    ) -> None:
        self.lrs_config = lrs_config
        self.optimizer_config = optimizer_config


def test_cli_override_scheduler_init_arg_keeps_others(tmp_path) -> None:
    block = base_model_block()
    base_path = tmp_path / "base_model.yaml"
    blocks = {k: block[k] for k in ("optimizer_config", "lrs_config")}
    base_path.write_text(yaml.safe_dump({"model": blocks}))
    parser = ArgumentParser(exit_on_error=False, default_config_files=[str(base_path)])
    parser.add_argument("--config", action="config")
    parser.add_class_arguments(_ModelArgs, "model")
    cfg = parser.parse_args(["--model.lrs_config.init_args.max_lr=0.001"])

    optimizer = build_optimizer(TinyModel(), cfg.model.optimizer_config)
    sched = build_scheduler(optimizer, cfg.model.lrs_config, stub_trainer())
    assert optimizer.param_groups[0]["max_lr"] == 0.001
    reference = onecycle_reference(0.001, 5000.0, 1.0)
    assert trajectory(optimizer, sched["scheduler"]) == reference


def test_mup_swaps_adamw_for_muadamw(monkeypatch) -> None:
    mup = pytest.importorskip("mup")
    calls = []

    def spy(params, **kwargs):
        calls.append(kwargs)
        return torch.optim.AdamW(params, **kwargs)

    monkeypatch.setattr(mup, "MuAdamW", spy)
    optimizer = build_optimizer(TinyModel(), ADAMW, mup={"shape_path": "shapes"})
    assert calls == [ADAMW["init_args"]]
    assert isinstance(optimizer, torch.optim.AdamW)

    # no mup config, or a different optimizer: no swap
    build_optimizer(TinyModel(), ADAMW, mup={})
    sgd: dict[str, Any] = {"class_path": "torch.optim.SGD", "init_args": {"lr": 0.1}}
    assert type(build_optimizer(TinyModel(), sgd, mup={"a": 1})) is torch.optim.SGD
    assert isinstance(build_optimizer(TinyModel(), HYBRID, mup={"a": 1}), HybridMuonAdamW)
    assert len(calls) == 1


@pytest.mark.parametrize("case", ["old_lrs_config", "no_optimizer_config"])
def test_old_format_raises(case) -> None:
    with pytest.raises(ValueError, match="class_path"):
        if case == "old_lrs_config":
            build_scheduler(build_optimizer(TinyModel(), ADAMW), OLD_LRS, stub_trainer())
        else:
            build_optimizer(TinyModel(), None)


@pytest.mark.parametrize(("optimizer", "optimizer_kwargs"), [("AdamW", None), (None, {})])
def test_removed_optimizer_argument_raises(optimizer, optimizer_kwargs) -> None:
    stub = SimpleNamespace(optimizer=optimizer, optimizer_kwargs=optimizer_kwargs)
    with pytest.raises(ValueError, match="optimizer_config"):
        ModelWrapper.configure_optimizers(stub)  # type: ignore[arg-type]


def test_onecycle_epochs_and_steps_per_epoch() -> None:
    optimizer = build_optimizer(TinyModel(), ADAMW)
    cfg: dict[str, Any] = {**ONECYCLE, "init_args": {"max_lr": 1e-2, "epochs": 3}}
    cfg["init_args"]["steps_per_epoch"] = 10
    assert build_scheduler(optimizer, cfg, stub_trainer(steps=999))["scheduler"].total_steps == 30


def test_frequency_other_than_one_needs_explicit_horizon() -> None:
    optimizer = build_optimizer(TinyModel(), ADAMW)
    cfg: dict[str, Any] = {**ONECYCLE, "frequency": 2}
    with pytest.raises(ValueError, match="frequency"):
        build_scheduler(optimizer, cfg, stub_trainer())
    cfg["init_args"] = {**ONECYCLE["init_args"], "total_steps": 40}
    sched = build_scheduler(optimizer, cfg, stub_trainer())
    assert sched["scheduler"].total_steps == 40
    assert sched["frequency"] == 2


@pytest.mark.parametrize(
    ("interval", "trainer"),
    [
        ("step", stub_trainer(steps=float("inf"))),
        ("step", stub_trainer(steps=0)),
        ("epoch", stub_trainer(epochs=-1)),
        ("epoch", stub_trainer(epochs=None)),
    ],
)
def test_unbounded_horizon_raises(interval, trainer) -> None:
    optimizer = build_optimizer(TinyModel(), ADAMW)
    with pytest.raises(ValueError, match="frequency"):
        build_scheduler(optimizer, {"class_path": COSINE, "interval": interval}, trainer)
