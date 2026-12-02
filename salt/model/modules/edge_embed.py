"""EdgeFeatures and EdgeEmbed GraphModules (edge-stream embedding).

Also holds the edge-feature computation helpers (`check_edge_config`,
`calculate_edge_features`) consumed only by `EdgeFeatures`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from salt.graph.bundle import Bundle
from salt.graph.errors import ConfigError
from salt.graph.spec import (
    IO,
    Mode,
    TensorSpec,
    sym_dim,
    unflatten_spec,
)
from salt.model.base import SaltModelModule
from salt.model.bind import ResolvedSchema
from salt.model.modules.norm import _checked_streams
from salt.model.modules.stream_embed import _stream_len
from salt.model.nn.dense import Dense, _reject_width_keys

_EDGE_FEATURES: dict[str, tuple[str, ...]] = {
    "dR": (),
    "z": ("pt",),
    "kt": ("pt",),
    "absdphi": (),
    "subjetIndex": ("subjetIndex",),
    "isSelfLoop": (),
    "mass": ("pt", "eta", "phi", "energy"),
}
"""Recognised edge-feature names -> the input variables each needs (besides the angular
pair of `_ANGULAR_FEATURES`). EdgeFeatures rejects anything outside this set at config time."""

_ANGULAR_FEATURES = frozenset({"dR", "kt", "absdphi"})
"""Features built from pairwise eta/phi differences: from ``eta``/``phi``, or from the
jet-relative ``deta``/``dphi`` when those are absent (the jet-axis offset cancels)."""


def check_edge_config(
    edge_features: list[str],
    available_vars: list[str],
) -> None:
    """Check the requested edge features are recognized and have the required input variables."""
    for variable in edge_features:
        if variable not in _EDGE_FEATURES:
            raise ValueError(f"Edge feature {variable} not recognized")
    available = set(available_vars)
    missing = {v for f in edge_features for v in _EDGE_FEATURES[f]} - available
    if missing:
        raise ValueError(
            f"Indices of {missing} required for edge features calculation were not specified."
        )
    angular = not _ANGULAR_FEATURES.isdisjoint(edge_features)
    if angular and not ({"eta", "phi"} <= available or {"deta", "dphi"} <= available):
        raise ValueError(
            "Edge features 'dR'/'kt'/'absdphi' require either 'eta'+'phi' or 'deta'+'dphi'."
        )


def calculate_edge_features(
    batch: Tensor,
    indices_map: dict[str, int],
    variables: list[str],
) -> Tensor:
    """Compute the pairwise edge features named in `variables` -> ``[B, N, N, F]``."""
    ebatch = torch.zeros(
        (batch.shape[0], batch.shape[1], batch.shape[1], len(variables)),
        dtype=batch.dtype,
        device=batch.device,
    )

    def var(name: str) -> Tensor:
        return batch[:, :, indices_map[name]]

    def row(v: Tensor) -> Tensor:  # [B, N] -> [B, N, N], v[b, j] at [b, i, j]
        return v.unsqueeze(1).expand(-1, batch.shape[1], -1)

    def col(v: Tensor) -> Tensor:  # [B, N] -> [B, N, N], v[b, i] at [b, i, j]
        return v.unsqueeze(2).expand(-1, -1, batch.shape[1])

    # intermediate quantities
    if not _ANGULAR_FEATURES.isdisjoint(variables):
        # pairwise differences are reference-invariant: jet-relative deta/dphi give the same result
        eta_key = "eta" if "eta" in indices_map else "deta"
        phi_key = "phi" if "phi" in indices_map else "dphi"
        dphi = row(var(phi_key)) - col(var(phi_key))
        dphi = torch.atan2(torch.sin(dphi), torch.cos(dphi))
        deta = row(var(eta_key)) - col(var(eta_key))
    if "kt" in variables or "z" in variables:
        pt_min = torch.minimum(row(var("pt")), col(var("pt")))
    if "mass" in variables:
        pt, eta, phi, energy = (var(v) for v in ("pt", "eta", "phi", "energy"))
        px = pt * torch.cos(phi)
        py = pt * torch.sin(phi)
        pz = pt * (torch.exp(eta) - torch.exp(-eta)) / 2

    # fill edge features
    for i, variable in enumerate(variables):
        if variable == "dR":
            ebatch[:, :, :, i] = torch.log(torch.sqrt(torch.square(deta) + torch.square(dphi)))
        elif variable == "kt":
            ebatch[:, :, :, i] = torch.log(
                pt_min * torch.sqrt(torch.square(deta) + torch.square(dphi))
            )
        elif variable == "z":
            ebatch[:, :, :, i] = torch.log(pt_min / (row(var("pt")) + col(var("pt"))))
        elif variable == "absdphi":
            ebatch[:, :, :, i] = dphi.abs()
        elif variable == "isSelfLoop":
            ebatch[:, :, :, i] = (
                torch.eye(batch.shape[1], dtype=ebatch.dtype, device=batch.device)
                .unsqueeze(0)
                .expand(batch.shape[0], -1, -1)
            )
        elif variable == "subjetIndex":
            sji1, sji2 = row(var("subjetIndex")), col(var("subjetIndex"))
            ebatch[:, :, :, i] = torch.logical_and(torch.eq(sji1, sji2), sji1 >= 0)
        elif variable == "mass":
            e1, e2, px1, px2, py1, py2, pz1, pz2 = (
                f(v) for v in (energy, px, py, pz) for f in (row, col)
            )
            e_sum, px_sum, py_sum, pz_sum = e1 + e2, px1 + px2, py1 + py2, pz1 + pz2
            mass2 = e_sum**2 - px_sum**2 - py_sum**2 - pz_sum**2
            ebatch[:, :, :, i] = 0.5 * torch.log(torch.clamp_min(mass2, 1e-8))

    return torch.nan_to_num(ebatch, nan=0.0, posinf=0.0, neginf=0.0)


class EdgeFeatures(SaltModelModule):
    """Config-constructed pairwise edge-feature builder.

    Requires the RAW (un-normalised) ``inputs.<stream>`` ``[B, T, F]`` plus
    ``masks.<stream>``, and produces ``edges.<stream>`` ``[B, T, T, E]`` where
    ``E = len(features)``. Produces a NEW key; never mutates ``inputs.*``.

    The ``indices_map`` (variable name -> column index) is resolved at `bind`
    from the resolved schema's declared fields — column lookups resolve by
    NAME, never by YAML list position.

    ONNX: the produced tensor carries the SAME ``T:<stream>`` symbol on both
    token axes, so both trace as dynamic; the math is all
    unsqueeze/expand/elementwise ops driven by the dynamic token count.
    """

    def __init__(
        self,
        stream: str,
        features: Sequence[str],
        out: str | None = None,
        input: str | None = None,  # noqa: A002 - YAML surface name
        edge_norm: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        """Capture config only (no schema/data access here).

        Parameters
        ----------
        stream : str
            The stream whose pairwise edges are built (``inputs.<stream>``).
        features : Sequence[str]
            Edge feature names, in produced column order — any of
            ``{"dR", "z", "kt", "absdphi", "subjetIndex", "isSelfLoop", "mass"}``.
            Required input variables are checked at `bind` against the
            resolved fields; ``dR``/``kt``/``absdphi`` use ``eta``/``phi``, or
            the jet-relative ``deta``/``dphi`` when those are absent.
        out : str | None, optional
            Produced edge key, by default ``edges.<stream>``.
        input : str | None, optional
            Raw input key override, by default ``inputs.<stream>``.
        edge_norm : Mapping[str, Mapping[str, float]] | None, optional
            Per-feature ``mean`` and ``std`` that standardise each edge
            feature, one entry per feature, by default None.

        Raises
        ------
        ConfigError
            If `features` names an unrecognised edge feature (empty or
            duplicated `features` are rejected the same way), or `edge_norm`
            misses a feature or has a non-finite or zero ``mean``/``std``.
        """
        super().__init__()
        self.features = _checked_streams(features, "EdgeFeatures", "features")
        if unknown := [f for f in features if f not in _EDGE_FEATURES]:
            raise ConfigError(
                f"EdgeFeatures: unrecognised edge feature(s) {unknown} — choose from "
                f"{sorted(_EDGE_FEATURES)}"
            )
        self.stream = stream
        self.out_key = out if out is not None else f"edges.{stream}"
        self.input_key = input if input is not None else f"inputs.{stream}"
        self.indices_map: dict[str, int] | None = None
        self.edge_norm = edge_norm is not None
        if edge_norm is not None:
            if missing := set(self.features) - set(edge_norm):
                raise ConfigError(f"EdgeFeatures: missing edge_norm entries for {missing}")
            means = [edge_norm[f]["mean"] for f in self.features]
            stds = [edge_norm[f]["std"] for f in self.features]
            if not torch.isfinite(torch.tensor(means + stds)).all() or 0 in stds:
                raise ConfigError(
                    f"EdgeFeatures: non-finite or zero edge_norm values in {edge_norm}"
                )
            self.register_buffer("e_means", torch.tensor(means))
            self.register_buffer("e_stds", torch.tensor(stds))

    def declare_io(self, mode: Mode) -> IO:
        """Declare raw ``inputs``/``masks.<stream>`` -> ``edges.<stream>`` ``[B,T,T,E]``."""
        del mode
        tlen = _stream_len(self.stream)
        return IO(
            requires=unflatten_spec({
                self.input_key: TensorSpec(
                    shape=("B", tlen, sym_dim("F", self.name)), dtype="float32"
                ),
                f"masks.{self.stream}": TensorSpec(
                    shape=("B", tlen), dtype="bool", kind="pad_mask"
                ),
            }),
            produces=unflatten_spec({
                self.out_key: TensorSpec(
                    shape=("B", tlen, tlen, len(self.features)), dtype="float32"
                ),
            }),
        )

    def bind(self, schema: ResolvedSchema) -> None:
        """Resolve the variable-name -> column-index map and validate the requested features."""
        fields = schema.fields_of(self.input_key)
        check_edge_config(list(self.features), list(fields))
        self.indices_map = {name: i for i, name in enumerate(fields)}

    def forward(self, b: Bundle, mode: Mode) -> dict[str, Tensor]:
        """Compute the pairwise edge features on the RAW input; returns a FRESH tensor."""
        del mode
        assert self.indices_map is not None, "forward before bind()"
        x = b.get(self.input_key)
        edges = calculate_edge_features(x, self.indices_map, list(self.features))
        if self.edge_norm:
            edges = (edges - self.get_buffer("e_means")) / self.get_buffer("e_stds")
        return {self.out_key: edges}


class EdgeEmbed(SaltModelModule):
    """Config-constructed edge-feature embedding.

    An edge-typed `StreamEmbed`: maps ``edges.<stream>`` ``[B, T, T, E]`` ->
    ``edges.<stream>_emb`` ``[B, T, T, D_e]`` with an internal `Dense` (an
    ``nn.Linear`` stack over the last dim, so it embeds each pairwise edge
    independently). No context, no muP, no per-stream rank inference — edges
    are always the rank-4 pairwise matrix.

    ONNX: both ``T:<stream>`` token axes flow through unchanged (dynamic).

    Carries no FiLM/positional-encoding — those live on `StreamEmbed` for the
    constituent streams and on `TransformerEncoder` for the encoder/global FiLM.
    """

    def __init__(
        self,
        stream: str,
        out_dim: int,
        dense: dict[str, Any] | None = None,
        input: str | None = None,  # noqa: A002 - YAML surface name
        out: str | None = None,
        remove_self_pairs: bool = False,
    ) -> None:
        """Capture config only.

        Parameters
        ----------
        stream : str
            The stream whose edge tensor is embedded.
        out_dim : int
            Output edge-embedding width ``D_e`` (concrete, config-fixed).
        dense : dict[str, Any] | None, optional
            Extra kwargs for the internal `Dense`; must not contain width keys.
        input : str | None, optional
            Edge input key override, by default ``edges.<stream>``.
        out : str | None, optional
            Produced embedded edge key, by default ``edges.<stream>_emb``.
        remove_self_pairs : bool, optional
            Set the embedded self pairs (i, i) to zero, as ``remove_self_pair``
            in ParT, by default False.

        Raises
        ------
        ConfigError
            If `dense` configures widths (inferred at bind) or `out_dim` is not positive.
        """
        super().__init__()
        if out_dim < 1:
            raise ConfigError(f"EdgeEmbed: out_dim must be >= 1, got {out_dim}")
        _reject_width_keys("EdgeEmbed", dense, ("input_size", "output_size", "context_size"))
        self.stream = stream
        self.out_dim = out_dim
        self.dense_cfg = dict(dense or {})
        self.input_key = input if input is not None else f"edges.{stream}"
        self.out_key = out if out is not None else f"edges.{stream}_emb"
        self.remove_self_pairs = remove_self_pairs
        self.net: nn.Module | None = None

    def declare_io(self, mode: Mode) -> IO:
        """Declare ``edges.<stream>`` -> ``edges.<stream>_emb`` (``[B,T,T,E] -> [B,T,T,D_e]``)."""
        del mode
        tlen = _stream_len(self.stream)
        return IO(
            requires=unflatten_spec({
                self.input_key: TensorSpec(
                    shape=("B", tlen, tlen, sym_dim("E", self.name)), dtype="float32"
                ),
            }),
            produces=unflatten_spec({
                self.out_key: TensorSpec(shape=("B", tlen, tlen, self.out_dim), dtype="float32"),
            }),
        )

    def bind(self, schema: ResolvedSchema) -> None:
        """Build the internal `Dense` with ``input_size = width(edges.<stream>) = E``."""
        self.net = Dense(
            input_size=schema.width(self.input_key), output_size=self.out_dim, **self.dense_cfg
        )

    def forward(self, b: Bundle, mode: Mode) -> dict[str, Tensor]:
        """Project the edge tensor through the internal `Dense` ([B,T,T,E] -> [B,T,T,D_e])."""
        del mode
        assert self.net is not None, "forward before bind()"
        edge_x = self.net(b.get(self.input_key))
        if self.remove_self_pairs:
            eye = torch.eye(edge_x.shape[1], dtype=edge_x.dtype, device=edge_x.device)
            edge_x = edge_x * (1 - eye)[None, :, :, None]
        return {self.out_key: edge_x}
