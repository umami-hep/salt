"""Unit tests for the edge-feature helpers and modules (mirror of salt/model/modules/edge_embed.py)."""

from __future__ import annotations

import math

import pytest
import torch

from salt.graph.bundle import Bundle
from salt.graph.errors import ConfigError
from salt.graph.spec import Mode
from salt.model.bind import ResolvedSchema
from salt.model.modules.edge_embed import (
    EdgeEmbed,
    EdgeFeatures,
    calculate_edge_features,
    check_edge_config,
)

VARIABLES = ("pt", "eta", "phi")


def test_check_edge_config_missing_variable():
    with pytest.raises(ValueError, match="required for edge features"):
        check_edge_config(["kt"], ["eta", "phi"])


def test_check_edge_config_missing_angular():
    with pytest.raises(ValueError, match="require either"):
        check_edge_config(["dR"], ["pt"])
    check_edge_config(["dR"], ["deta", "dphi"])


def test_edge_features_relative_angular_matches_absolute():
    """Jet-relative deta/dphi give the same dR/kt as absolute eta/phi."""
    torch.manual_seed(0)
    batch_size, seq_len = 2, 6
    feats = ["dR", "kt", "z", "isSelfLoop"]

    pt = torch.rand(batch_size, seq_len) + 0.5
    eta = torch.randn(batch_size, seq_len)
    phi = torch.randn(batch_size, seq_len)
    jet_eta, jet_phi = 0.3, -0.7
    deta, dphi = eta - jet_eta, phi - jet_phi

    check_edge_config(feats, ["pt", "eta", "phi"])
    e_abs = calculate_edge_features(
        torch.stack([pt, eta, phi], dim=-1), {"pt": 0, "eta": 1, "phi": 2}, feats
    )
    check_edge_config(feats, ["pt", "deta", "dphi"])
    e_rel = calculate_edge_features(
        torch.stack([pt, deta, dphi], dim=-1), {"pt": 0, "deta": 1, "dphi": 2}, feats
    )

    assert e_abs.shape == (batch_size, seq_len, seq_len, len(feats))
    assert torch.allclose(e_abs, e_rel, atol=1e-6)
    assert not torch.isnan(e_rel).any()


def test_edge_features_dphi_wrap_symmetric() -> None:
    """dR and absdphi are symmetric and use the wrapped dphi for pairs across phi = +-pi."""
    x = torch.tensor([[[0.0, 3.0], [0.0, -3.0], [1.0, 0.5]]])
    e = calculate_edge_features(x, {"eta": 0, "phi": 1}, ["dR", "absdphi"])
    torch.testing.assert_close(e, e.transpose(1, 2))
    wrapped = 2 * math.pi - 6.0
    torch.testing.assert_close(e[0, 0, 1, 1], torch.tensor(wrapped))
    torch.testing.assert_close(e[0, 0, 1, 0], torch.log(torch.tensor(wrapped)))


def _edges(features: list[str], **kwargs) -> torch.Tensor:
    module = EdgeFeatures("tracks", features, **kwargs)
    module.bind(ResolvedSchema(widths={}, fields={"inputs.tracks": VARIABLES}))
    torch.manual_seed(0)
    b = Bundle({
        "inputs": {"tracks": torch.rand(2, 4, len(VARIABLES))},
        "masks": {"tracks": torch.zeros(2, 4, dtype=torch.bool)},
    })
    return module(b, Mode.FIT)["edges.tracks"]


def test_edge_features_edge_norm() -> None:
    """edge_norm standardises each edge feature and needs an entry for every feature."""
    norm = {"dR": {"mean": 0.5, "std": 2.0}, "z": {"mean": -1.0, "std": 0.5}}
    expected = (_edges(["dR", "z"]) - torch.tensor([0.5, -1.0])) / torch.tensor([2.0, 0.5])
    torch.testing.assert_close(_edges(["dR", "z"], edge_norm=norm), expected)
    with pytest.raises(ConfigError, match="missing edge_norm"):
        EdgeFeatures("tracks", ["dR", "z", "kt"], edge_norm=norm)
    with pytest.raises(ConfigError, match="non-finite or zero"):
        EdgeFeatures("tracks", ["dR"], edge_norm={"dR": {"mean": 0.0, "std": 0.0}})
    with pytest.raises(ConfigError, match="non-finite or zero"):
        EdgeFeatures("tracks", ["dR"], edge_norm={"dR": {"mean": float("nan"), "std": 1.0}})


@pytest.mark.parametrize("remove_self_pairs", [False, True])
def test_edge_embed_remove_self_pairs(remove_self_pairs: bool) -> None:
    """remove_self_pairs zeros the embedded self pairs and keeps the other pairs."""
    module = EdgeEmbed("tracks", out_dim=4, remove_self_pairs=remove_self_pairs)
    module.bind(ResolvedSchema(widths={"edges.tracks": 2}))
    edges = _edges(["dR", "z"])
    out = module(Bundle({"edges": {"tracks": edges}}), Mode.FIT)["edges.tracks_emb"]
    diag = torch.diagonal(out, dim1=1, dim2=2)
    assert torch.all(diag == 0) == remove_self_pairs
    assert torch.any(out[:, 0, 1] != 0)
