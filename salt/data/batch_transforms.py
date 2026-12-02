"""Batch transforms: training-time augmentations that see every stream of a read batch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from salt.graph.errors import ConfigError

__all__ = ["SignFlip"]


class SignFlip:
    """Mirror whole jets: negate the listed fields and swap the listed label values.

    Each row of `stream` is flipped with probability `prob`. A flipped row has the
    `variables` of every listed stream negated, constituents included, and the
    `labels` values of `stream` swapped ``a <-> b``. Every stream in `variables`
    must have one row per row of `stream`.

    Parameters
    ----------
    prob : float
        Probability to flip a row, in ``[0, 1]``.
    variables : Mapping[str, Sequence[str]]
        Fields to negate, by stream.
    labels : Mapping[str, Mapping[int, int]] | None, optional
        Label values of `stream` to swap, ``{label: {a: b}}``, by default None.
    stream : str
        The jet stream: one flip is drawn per row, and its labels are swapped.

    Raises
    ------
    ConfigError
        If `prob` is outside ``[0, 1]`` or `variables` is empty.
    """

    def __init__(
        self,
        prob: float,
        variables: Mapping[str, Sequence[str]],
        labels: Mapping[str, Mapping[int, int]] | None = None,
        *,
        stream: str,
    ) -> None:
        if not 0.0 <= prob <= 1.0:
            raise ConfigError(f"SignFlip: prob must be in [0, 1], got {prob}")
        if not variables:
            raise ConfigError("SignFlip: variables must name at least one field to negate")
        self.prob = prob
        self.variables = {s: list(fields) for s, fields in variables.items()}
        self.labels = {
            label: {int(a): int(b) for a, b in pairs.items()}
            for label, pairs in (labels or {}).items()
        }
        self.stream = stream

    def __call__(
        self, raw: dict[str, np.ndarray], rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        """Return `raw` with a random subset of the rows of `stream` mirrored."""
        num_rows = len(self._get(raw, self.stream))
        flip = rng.random(num_rows) < self.prob
        out = dict(raw)
        for stream, fields in self.variables.items():
            # a copy: on the map-style path raw.* can be the reader's reusable buffer
            array = self._get(raw, stream).copy()
            if len(array) != num_rows:
                raise ConfigError(
                    f"SignFlip: stream {stream!r} has {len(array)} rows, but {self.stream!r} "
                    f"has {num_rows} — every flipped stream needs one row per jet"
                )
            for field in fields:
                self._check_field(array, stream, field)
                array[field][flip] *= -1
            out[f"raw.{stream}"] = array
        if self.labels:
            key = f"raw.{self.stream}"
            array = out[key] if self.stream in self.variables else out[key].copy()
            for label, pairs in self.labels.items():
                self._check_field(array, self.stream, label)
                orig = array[label].copy()
                for a, b in pairs.items():
                    array[label][flip & (orig == a)] = b
                    array[label][flip & (orig == b)] = a
            out[key] = array
        return out

    @staticmethod
    def _get(raw: dict[str, np.ndarray], stream: str) -> np.ndarray:
        if (array := raw.get(f"raw.{stream}")) is None:
            streams = sorted(k.removeprefix("raw.") for k in raw if k.startswith("raw."))
            raise ConfigError(f"SignFlip: unknown stream {stream!r}, the reader has {streams}")
        return array

    @staticmethod
    def _check_field(array: np.ndarray, stream: str, field: str) -> None:
        if field not in (array.dtype.names or ()):
            raise ConfigError(
                f"SignFlip: field {field!r} is not read from stream {stream!r} — "
                "only fields the training uses can be flipped"
            )
