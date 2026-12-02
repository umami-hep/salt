"""Tests for `salt.data.SignFlip` and the ``batch_transforms`` hook (main !479)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from salt.data import Features, H5StructuredReader, Labels, SaltDataModule, SaltDataset, SignFlip
from salt.graph.errors import ConfigError
from salt.graph.spec import Mode
from salt.schema import dump_schema, save_schema
from salt.tests._fixtures.dummy_h5 import dummy_h5

VARIABLES = {"jets": ["pt_btagJes", "eta_btagJes"], "tracks": ["d0", "dphi"]}
SINKS = ["inputs.jets", "inputs.tracks", "masks.tracks", "labels.jets.flavour_label"]
ROWS = np.s_[0:200]


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("sign_flip")
    h5, _, _ = dummy_h5(base)
    schema = base / "schema.yaml"
    save_schema(dump_schema(h5), schema)
    return {"h5": h5, "schema": schema}


def _modules(data: dict[str, Path]) -> dict:
    return {
        "reader": H5StructuredReader(
            groups={"jets": {}, "tracks": {}}, schema=data["schema"], filename=data["h5"]
        ),
        "features": Features(variables=VARIABLES),
        "labels": Labels(),
    }


def _batch(data, flip: SignFlip | None = None, mode: Mode = Mode.FIT, seed: int = 42) -> dict:
    transforms = [flip] if flip is not None else None
    ds = SaltDataset(_modules(data), mode, sinks=SINKS, seed=seed, batch_transforms=transforms)
    ds._maybe_bind()
    return ds[ROWS]


def _flip(prob: float = 1.0, **kwargs) -> SignFlip:
    kwargs.setdefault("variables", {"jets": ["eta_btagJes"], "tracks": ["dphi"]})
    kwargs.setdefault("labels", {"flavour_label": {0: 1}})
    return SignFlip(prob, stream="jets", **kwargs)


def test_flips_fields_and_swaps_labels(data):
    base, out = _batch(data), _batch(data, _flip())
    torch.testing.assert_close(out["inputs"]["jets"][:, 0], base["inputs"]["jets"][:, 0])
    torch.testing.assert_close(out["inputs"]["jets"][:, 1], -base["inputs"]["jets"][:, 1])
    torch.testing.assert_close(out["inputs"]["tracks"][..., 0], base["inputs"]["tracks"][..., 0])
    torch.testing.assert_close(
        out["inputs"]["tracks"][..., 1], -base["inputs"]["tracks"][..., 1], equal_nan=True
    )
    old, new = base["labels"]["jets"]["flavour_label"], out["labels"]["jets"]["flavour_label"]
    assert (old == 0).any() and (old == 1).any()
    assert (new[old == 0] == 1).all()
    assert (new[old == 1] == 0).all()
    assert (new[old > 1] == old[old > 1]).all()


def test_prob_zero_is_noop(data):
    base, out = _batch(data), _batch(data, _flip(prob=0.0))
    torch.testing.assert_close(out["inputs"]["tracks"], base["inputs"]["tracks"], equal_nan=True)
    assert torch.equal(out["labels"]["jets"]["flavour_label"], base["labels"]["jets"]["flavour_label"])


@pytest.mark.parametrize("mode", [Mode.VAL, Mode.TEST])
def test_training_split_only(data, mode):
    base, out = _batch(data, mode=mode), _batch(data, _flip(), mode=mode)
    torch.testing.assert_close(out["inputs"]["jets"], base["inputs"]["jets"])


def test_a_jet_and_its_constituents_flip_together(data):
    base, out = _batch(data), _batch(data, _flip(prob=0.5))
    eta, base_eta = out["inputs"]["jets"][:, 1], base["inputs"]["jets"][:, 1]
    dphi, base_dphi = out["inputs"]["tracks"][..., 1], base["inputs"]["tracks"][..., 1]
    jet_flipped = eta != base_eta
    track_flipped = ((dphi != base_dphi) & ~dphi.isnan()).any(dim=1)
    has_tracks = ((base_dphi != 0) & ~base_dphi.isnan()).any(dim=1)
    assert 0 < jet_flipped.sum() < len(eta)
    assert torch.equal(jet_flipped[has_tracks], track_flipped[has_tracks])
    old, new = base["labels"]["jets"]["flavour_label"], out["labels"]["jets"]["flavour_label"]
    swappable = (old <= 1) & (base_eta != 0)
    assert torch.equal((new != old)[swappable], jet_flipped[swappable])


def test_flips_are_seeded(data):
    def flipped(seed):
        return _batch(data, _flip(prob=0.5), seed=seed)["inputs"]["jets"][:, 1]

    assert torch.equal(flipped(1), flipped(1))
    assert not torch.equal(flipped(1), flipped(2))


@pytest.mark.parametrize("iterable", [False, True])
def test_datamodule_applies_it_to_the_training_split_only(data, tmp_path, iterable):
    flip = _flip()
    streaming = {"manifest": {s: str(tmp_path / f"{s}.json") for s in ("train", "val")}}
    dm = SaltDataModule(
        _modules(data),
        train_file=data["h5"],
        val_file=data["h5"],
        batch_size=100,
        sinks={Mode.FIT: SINKS, Mode.VAL: SINKS},
        batch_transforms=[flip],
        iterable=iterable,
        **(streaming if iterable else {}),
    )
    dm.setup("fit")
    assert dm.train_dset._batch_transforms == [flip]
    assert dm.val_dset._batch_transforms == []


def test_reader_buffer_is_not_modified():
    raw = {"raw.jets": np.ones(4, dtype=[("eta", "f4"), ("label", "i4")])}
    out = SignFlip(1.0, {"jets": ["eta"]}, {"label": {1: 2}}, stream="jets")(
        raw, np.random.default_rng(0)
    )
    assert (out["raw.jets"]["eta"] == -1).all()
    assert (out["raw.jets"]["label"] == 2).all()
    assert (raw["raw.jets"]["eta"] == 1).all()
    assert (raw["raw.jets"]["label"] == 1).all()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"prob": 1.5, "variables": {"jets": ["eta"]}}, "prob"),
        ({"prob": 0.5, "variables": {}}, "variables"),
    ],
)
def test_bad_config_rejected(kwargs, match):
    with pytest.raises(ConfigError, match=match):
        SignFlip(**kwargs, stream="jets")


@pytest.mark.parametrize(
    ("flip", "match"),
    [
        (SignFlip(1.0, {"track": ["dphi"]}, stream="jets"), "unknown stream 'track'"),
        (SignFlip(1.0, {"tracks": ["dphi"]}, stream="jet"), "unknown stream 'jet'"),
        (SignFlip(1.0, {"tracks": ["z0SinTheta"]}, stream="jets"), "'z0SinTheta' is not read"),
        (
            SignFlip(1.0, {"jets": ["eta_btagJes"]}, {"pt": {4: 5}}, stream="jets"),
            "'pt' is not read",
        ),
    ],
)
def test_unknown_streams_and_fields_fail_loudly(data, flip, match):
    with pytest.raises(ConfigError, match=match):
        _batch(data, flip)


def test_streams_must_share_the_jet_rows():
    raw = {
        "raw.event": np.zeros(2, dtype=[("phi", "f4")]),
        "raw.jets": np.zeros(5, dtype=[("phi", "f4")]),
    }
    with pytest.raises(ConfigError, match="one row per jet"):
        SignFlip(1.0, {"jets": ["phi"]}, stream="event")(raw, np.random.default_rng(0))
