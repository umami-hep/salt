"""Unit tests for LossSum and LossGLS (mirror of salt/model/modules/losses.py)."""

from __future__ import annotations

import math

import pytest
import torch

from salt.graph.bundle import Bundle
from salt.graph.errors import ConfigError
from salt.graph.planner import compile_plan
from salt.graph.spec import IO, Mode, TensorSpec, flatten_spec, unflatten_spec
from salt.model.modules import (
    LossGLS,
    LossSum,
)
from salt.model.modules import losses as losses_mod
from salt.model.modules.tasks import (
    ClassificationTaskModule,
    RegressionTaskModule,
)


class TestLossSum:
    def test_unnarrowed_declare_raises(self):
        loss = LossSum()
        loss.name = "loss"
        with pytest.raises(ConfigError, match="framework"):
            loss.declare_io(Mode.FIT)

    def test_explicit_losses_config(self):
        loss = LossSum(losses=["jets_classification", "losses.track_origin"])
        loss.name = "loss"
        io = loss.declare_io(Mode.FIT)
        assert set(flatten_spec(io.requires)) == {
            "losses.jets_classification",
            "losses.track_origin",
        }
        assert set(flatten_spec(io.produces)) == {"loss.total"}

    def test_inactive_outside_training(self):
        loss = LossSum(losses=["a"])
        loss.name = "loss"
        io = loss.declare_io(Mode.TEST)
        assert not flatten_spec(io.requires) and not flatten_spec(io.produces)

    def test_unknown_weight_key_rejected(self):
        with pytest.raises(ConfigError, match="unknown loss keys"):
            LossSum(losses=["a"], weights={"b": 2.0})

    def test_weighted_sum(self):
        loss = LossSum(losses=["a", "b"], weights={"b": 2.0})
        loss.name = "loss"
        b = Bundle()
        b.set("losses.a", torch.tensor(1.0))
        b.set("losses.b", torch.tensor(3.0))
        out = loss(b, Mode.FIT)
        assert out["loss.total"].item() == pytest.approx(7.0)

    @pytest.mark.parametrize("n", [1, 3, 5])
    def test_weighted_sum_bitwise_equals_generator_sum(self, n):
        """Summing a list must equal summing a generator bit-for-bit (the compile fix)."""
        keys = [f"k{i}" for i in range(n)]
        weights = {key: 0.5 + i for i, key in enumerate(keys)}
        loss = LossSum(losses=keys, weights=weights)
        loss.name = "loss"
        generator = torch.Generator().manual_seed(99)
        values = {key: torch.rand((), generator=generator) for key in keys}
        b = Bundle()
        for key, value in values.items():
            b.set(f"losses.{key}", value)
        reference = sum(weights[key] * values[key] for key in keys)
        assert torch.equal(loss(b, Mode.FIT)["loss.total"], reference)

    def test_collect_loss_keys(self, gn2v2):
        modules, _, _ = gn2v2
        assert LossSum.collect_loss_keys(modules) == (
            "losses.jets_classification",
            "losses.track_origin",
            "losses.track_vertexing",
        )

    def test_double_narrow_rejected(self, gn2v2):
        modules, _, _ = gn2v2
        with pytest.raises(ConfigError, match="already fixed"):
            modules["loss"].narrow(["losses.x"])


class TestLossGLS:
    """`LossGLS` — geometric-mean combination + the all-weights==1.0 guard."""

    def test_is_a_losssum_subclass(self):
        # the SaltModule narrow loop keys off isinstance(_, LossSum), so a
        # LossGLS must be picked up for free (collect_loss_keys/narrow/declare_io)
        assert issubclass(LossGLS, LossSum)
        assert isinstance(LossGLS(losses=["a"]), LossSum)

    def test_geometric_mean_forward(self):
        loss = LossGLS(losses=["a", "b", "c"])
        loss.name = "loss"
        b = Bundle()
        b.set("losses.a", torch.tensor(2.0))
        b.set("losses.b", torch.tensor(8.0))
        b.set("losses.c", torch.tensor(4.0))
        out = loss(b, Mode.FIT)
        # geometric mean of 2, 8, 4 is the cube root of 64, which is 4.0
        assert out["loss.total"].item() == pytest.approx(4.0)

    def test_two_task_geometric_mean_not_sum(self):
        # the smallest genuinely-combined case (the GN3 journey): >= 2 losses
        loss = LossGLS(losses=["a", "b"])
        loss.name = "loss"
        b = Bundle()
        b.set("losses.a", torch.tensor(2.0))
        b.set("losses.b", torch.tensor(8.0))
        total = loss(b, Mode.FIT)["loss.total"]
        assert total.item() == pytest.approx(4.0)  # sqrt(16), NOT the sum 10
        assert total.item() != pytest.approx(10.0)

    @pytest.mark.parametrize("n", [1, 2, 3, 5])
    def test_matches_math_prod(self, n):
        """Value and gradient equal the plain ``pow(prod, 1/n)`` reference."""
        keys = [f"k{i}" for i in range(n)]
        generator = torch.Generator().manual_seed(4242)
        values = [torch.rand((), generator=generator).double() * 9 + 0.5 for _ in keys]
        ref_in = [v.clone().requires_grad_() for v in values]
        new_in = [v.clone().requires_grad_() for v in values]
        reference = torch.pow(math.prod(ref_in), 1.0 / n)
        total = _gls_forward(LossGLS(losses=keys), dict(zip(keys, new_in, strict=True)))
        torch.testing.assert_close(total, reference, rtol=0, atol=1e-12)
        reference.backward()
        total.backward()
        for ref, got in zip(ref_in, new_in, strict=True):
            torch.testing.assert_close(got.grad, ref.grad, rtol=0, atol=1e-12)

    def test_inherits_losssum_skeleton(self):
        # declare_io is the LossSum skeleton: losses.* -> loss.total (TRAINING),
        # empty outside TRAINING
        loss = LossGLS(losses=["a", "b"])
        loss.name = "loss"
        io = loss.declare_io(Mode.FIT)
        assert set(flatten_spec(io.requires)) == {"losses.a", "losses.b"}
        assert set(flatten_spec(io.produces)) == {
            "loss.total",
            "diag.a_gls_weight",
            "diag.b_gls_weight",
        }
        assert not flatten_spec(loss.declare_io(Mode.TEST).requires)
        assert not flatten_spec(loss.declare_io(Mode.TEST).produces)

    def test_module_weight_not_one_rejected(self):
        # GLS does not utilise weights — the per-loss weights surface is guarded
        with pytest.raises(ConfigError, match="not utilised by the geometric mean"):
            LossGLS(losses=["a", "b"], weights={"b": 2.0})

    def test_module_weight_one_accepted(self):
        # an explicit weight of exactly 1.0 is a no-op, not an error
        loss = LossGLS(losses=["a", "b"], weights={"a": 1.0, "b": 1.0})
        loss.name = "loss"
        b = Bundle()
        b.set("losses.a", torch.tensor(4.0))
        b.set("losses.b", torch.tensor(9.0))
        assert loss(b, Mode.FIT)["loss.total"].item() == pytest.approx(6.0)  # sqrt(36)

    def test_check_task_weights_rejects_weighted_task(self):
        # the task-side weight: float surface — the v2 home of v1's ctor assert
        # (modelwrapper.py:139-142). check_task_weights inspects sibling tasks.
        weighted = ClassificationTaskModule(
            stream="jets", label="flav", class_names=["u", "b"], weight=2.0
        )
        weighted.name = "jets_classification"
        unit = RegressionTaskModule(stream="jets", targets="pt", input="pooled.global", weight=1.0)
        unit.name = "reg"
        gls = LossGLS()
        gls.name = "loss"
        modules = {"jets_classification": weighted, "reg": unit, "loss": gls}
        with pytest.raises(ConfigError, match="does not utilise task weights"):
            LossGLS.check_task_weights(modules)

    def test_check_task_weights_accepts_unit_weights(self):
        # all task weights 1.0 (the GLS validity domain) passes cleanly; the
        # loss module itself (a LossSum subclass) is skipped, not flagged
        t1 = ClassificationTaskModule(
            stream="jets", label="flav", class_names=["u", "b"], weight=1.0
        )
        t1.name = "jets_classification"
        t2 = RegressionTaskModule(stream="jets", targets="pt", input="pooled.global", weight=1.0)
        t2.name = "reg"
        gls = LossGLS()
        gls.name = "loss"
        LossGLS.check_task_weights({"jets_classification": t1, "reg": t2, "loss": gls})

    def test_check_task_weights_catches_int_weight(self):
        # hardening: the guard is duck-typed numeric (int OR float), so a future
        # task module storing an un-coerced int weight is still caught — int 2
        # raises, int 1 passes, a non-numeric weight is ignored (no numeric
        # weight to guard). The shipped task base float-coerces (tasks.py:88), so
        # this is forward-robustness, not a config-reachable path today.
        class _IntWeightTask:
            def __init__(self, w):
                self.weight = w

        with pytest.raises(ConfigError, match="does not utilise task weights"):
            LossGLS.check_task_weights({"t": _IntWeightTask(2)})  # int, not float
        # int 1 (== 1.0) and a non-numeric weight both pass cleanly
        LossGLS.check_task_weights({"t": _IntWeightTask(1)})
        LossGLS.check_task_weights({"t": _IntWeightTask("not-a-number")})


# per-task losses from a real diverged GN3 training (epoch 6), as in main's !451 tests
REAL_LOSSES = {
    "jets_classification": 1.9171,
    "track_origin": 0.6487,
    "track_vertexing": 0.3833,
    "track_type": 0.5895,
    "jet_pt_regression": 0.1034,
    "jets_bccharge": 0.6790,
}


def _gls_forward(loss: LossGLS, values: dict[str, torch.Tensor]) -> torch.Tensor:
    """Run `loss` on `values` keyed by bare task name, returning ``loss.total``."""
    loss.name = "loss"
    return _gls_outputs(loss, values)["loss.total"]


def _gls_outputs(loss: LossGLS, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    b = Bundle()
    for key, value in values.items():
        b.set(f"losses.{key}", value)
    return loss(b, Mode.FIT)


def _tensors(vals: dict[str, float], requires_grad: bool = False) -> dict[str, torch.Tensor]:
    return {
        k: torch.tensor(v, dtype=torch.float64, requires_grad=requires_grad)
        for k, v in vals.items()
    }


def _gls_weights(out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        k.removeprefix("diag.").removesuffix("_gls_weight"): v
        for k, v in out.items()
        if k.startswith("diag.")
    }


class TestLossGLSWeights:
    """The published GLS weights, the floor and the edge cases (main !451)."""

    def test_weights_are_inverse_in_loss(self):
        out = _gls_outputs(LossGLS(losses=list(REAL_LOSSES)), _tensors(REAL_LOSSES))
        weights = _gls_weights(out)
        assert set(weights) == set(REAL_LOSSES)
        n = len(REAL_LOSSES)
        for k, v in REAL_LOSSES.items():
            torch.testing.assert_close(
                weights[k], out["loss.total"] / (n * v), rtol=0, atol=1e-12
            )
        # the worst task carries the smallest weight
        assert min(weights, key=lambda k: weights[k].item()) == "jets_classification"

    def test_weights_are_detached(self):
        out = _gls_outputs(
            LossGLS(losses=list(REAL_LOSSES)), _tensors(REAL_LOSSES, requires_grad=True)
        )
        assert out["loss.total"].requires_grad
        assert not any(w.requires_grad for w in _gls_weights(out).values())

    def test_floor_lifts_only_the_starved_task(self):
        plain = _gls_weights(_gls_outputs(LossGLS(losses=list(REAL_LOSSES)), _tensors(REAL_LOSSES)))
        floored = _gls_weights(
            _gls_outputs(
                LossGLS(losses=list(REAL_LOSSES), gls_weight_floor=0.5), _tensors(REAL_LOSSES)
            )
        )
        n = len(REAL_LOSSES)
        for k in REAL_LOSSES:
            assert floored[k].item() >= 0.5 / n - 1e-12
            if k == "jets_classification":
                assert floored[k].item() > plain[k].item()
            else:
                assert floored[k].item() == pytest.approx(plain[k].item())

    def test_floor_zero_is_plain_gls(self):
        a = _gls_forward(LossGLS(losses=list(REAL_LOSSES)), _tensors(REAL_LOSSES))
        b = _gls_forward(
            LossGLS(losses=list(REAL_LOSSES), gls_weight_floor=0.0), _tensors(REAL_LOSSES)
        )
        assert torch.equal(a, b)

    def test_negative_floor_rejected(self):
        with pytest.raises(ConfigError, match="gls_weight_floor"):
            LossGLS(gls_weight_floor=-0.1)

    def test_finite_where_the_product_underflows(self):
        # a running product of these underflows to zero; log space must not
        out = _gls_outputs(
            LossGLS(losses=list(REAL_LOSSES)), _tensors(dict.fromkeys(REAL_LOSSES, 1e-40))
        )
        assert torch.isfinite(out["loss.total"]) and out["loss.total"] > 0
        assert all(torch.isfinite(w) for w in _gls_weights(out).values())

    def test_a_zero_loss_gives_zero_total_and_gradients(self):
        # unlike main (NaN): v2 skips such batches on purpose, see SkipBatchesWithoutLabels
        values = _tensors(dict(REAL_LOSSES, jet_pt_regression=0.0), requires_grad=True)
        total = _gls_forward(LossGLS(losses=list(REAL_LOSSES), gls_weight_floor=0.5), values)
        assert total.item() == 0.0
        total.backward()
        assert all(v.grad.item() == 0.0 for v in values.values())

    def test_a_nan_loss_still_gives_nan(self):
        values = _tensors(dict(REAL_LOSSES, jet_pt_regression=float("nan")))
        assert _gls_forward(LossGLS(losses=list(REAL_LOSSES)), values).isnan()

    def test_bf16_losses_get_fp32_weights(self):
        values = {k: v.to(torch.bfloat16) for k, v in _tensors(REAL_LOSSES).items()}
        out = _gls_outputs(LossGLS(losses=list(REAL_LOSSES)), values)
        assert all(w.dtype == torch.float32 for w in _gls_weights(out).values())

    def test_weights_are_shared_across_ranks(self, monkeypatch):
        # a second rank whose jet classification loss is much lower than on this one
        other = dict(REAL_LOSSES, jets_classification=0.9)
        other_t = torch.stack(list(_tensors(other).values()))
        monkeypatch.setattr(losses_mod.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(losses_mod.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(losses_mod.dist, "all_reduce", lambda t: t.add_(other_t))
        local = _tensors(REAL_LOSSES, requires_grad=True)
        out = _gls_outputs(LossGLS(losses=list(REAL_LOSSES)), local)
        out["loss.total"].backward()
        monkeypatch.undo()

        averaged = {k: (REAL_LOSSES[k] + other[k]) / 2 for k in REAL_LOSSES}
        ref = _gls_weights(_gls_outputs(LossGLS(losses=list(REAL_LOSSES)), _tensors(averaged)))
        for k, weight in _gls_weights(out).items():
            torch.testing.assert_close(weight, ref[k], rtol=0, atol=1e-12)
            torch.testing.assert_close(local[k].grad, ref[k], rtol=0, atol=1e-12)

    def test_validation_weights_stay_local(self, monkeypatch):
        # streamed validation can give the ranks different batch counts: no collective there
        def _fail(_):
            raise AssertionError("all_reduce in VAL")

        monkeypatch.setattr(losses_mod.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(losses_mod.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(losses_mod.dist, "all_reduce", _fail)
        loss = LossGLS(losses=list(REAL_LOSSES))
        b = Bundle()
        for key, value in _tensors(REAL_LOSSES).items():
            b.set(f"losses.{key}", value)
        total = loss(b, Mode.VAL)["loss.total"]
        monkeypatch.undo()
        assert torch.isfinite(total)

    def test_only_active_losses_are_weighted(self):
        loss = LossGLS(losses=["a", "b", "c"])
        loss.name = "loss"
        loss.set_active(("losses.a", "losses.c"))
        produced = set(flatten_spec(loss.declare_io(Mode.FIT).produces))
        assert produced == {"loss.total", "diag.a_gls_weight", "diag.c_gls_weight"}
        out = _gls_outputs(loss, _tensors({"a": 2.0, "b": 5.0, "c": 8.0}))
        assert out["loss.total"].item() == pytest.approx(4.0)
        assert set(out) == produced


class _Toy:
    """Static-IO toy graph module."""

    def __init__(self, name, requires, produces):
        self.name, self._io = name, IO(unflatten_spec(requires), unflatten_spec(produces))

    def declare_io(self, mode):
        return self._io


def _toy_graph():
    """`head_a` reads `shared`; `head_b` reads `only_b`; LossSum sums both."""
    t, ls = TensorSpec(), TensorSpec(shape=(), kind="loss", modes=Mode.TRAINING)
    loss = LossSum(losses=["a", "b"])
    loss.name = "loss"
    mods = {
        "shared": _Toy("shared", {"inputs.x": t}, {"embed.x": t}),
        "only_b": _Toy("only_b", {"embed.x": t}, {"embed.y": t}),
        "head_a": _Toy("head_a", {"embed.x": t}, {"losses.a": ls}),
        "head_b": _Toy("head_b", {"embed.y": t}, {"losses.b": ls}),
        "loss": loss,
    }
    return mods, loss


class TestActiveLosses:
    def test_active_set_prunes_demand(self):
        """Skipping `b` drops the modules that fed only it; `None` restores the full plan."""
        mods, loss = _toy_graph()
        src = unflatten_spec({"inputs.x": TensorSpec()})
        full = compile_plan(mods, Mode.FIT, src, sinks=["loss.total"])
        loss.set_active(loss.resolve_active(["b"]))
        pruned = compile_plan(mods, Mode.FIT, src, sinks=["loss.total"])
        assert set(pruned.module_names) == {"shared", "head_a", "loss"}
        loss.set_active(None)
        assert compile_plan(mods, Mode.FIT, src, sinks=["loss.total"]).plan_hash == full.plan_hash
        with pytest.raises(ConfigError, match="unknown"):
            loss.resolve_active(["c"])
        with pytest.raises(ConfigError, match="every"):
            loss.resolve_active(["a", "losses.b"])

    def test_forward_uses_only_active_losses(self):
        """Weighted sum and GLS combine only the active losses (GLS exponent = active count)."""
        loss = LossSum(losses=["a", "b", "c"], weights={"b": 2.0})
        gls = LossGLS(losses=["a", "b", "c"])
        for module, (va, vb), expected in ((loss, (1.0, 3.0), 7.0), (gls, (4.0, 9.0), 6.0)):
            module.name = "loss"
            module.set_active(module.resolve_active(["c"]))
            b = Bundle()  # the skipped `losses.c` is absent
            b.set("losses.a", torch.tensor(va))
            b.set("losses.b", torch.tensor(vb))
            assert module(b, Mode.FIT)["loss.total"].item() == pytest.approx(expected)
