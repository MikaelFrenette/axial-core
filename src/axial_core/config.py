"""Serializable, dataset-independent model configuration."""

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AxialConfig:
    """Describe tensor axes after batch, in their actual storage order.

    ``attention_axes`` controls attention order; by default it follows ``axes``.
    Identity embeddings are optional and indexed by caller-owned, stable IDs.
    Without them non-time axes are permutation equivariant in cell mode.
    Row mode folds the last (feature) axis into a fixed-width token, preserving
    the original model's geometry. Cell mode attends to individual scalar cells.
    """

    axes: tuple[str, ...] = ("time", "feature")
    attention_axes: tuple[str, ...] | None = None
    time_axis: str = "time"
    d_model: int = 64
    n_heads: int = 4
    depth: int = 2
    ff_dim: int = 128
    dropout: float = 0.1
    causal: bool = False
    schedule: str = "interleaved"
    tokenization: str = "cell"
    num_features: int | None = None
    vocab_sizes: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "axes", tuple(self.axes))
        object.__setattr__(self, "vocab_sizes", dict(self.vocab_sizes))
        if not self.axes or len(set(self.axes)) != len(self.axes):
            raise ValueError("axes must be nonempty and unique")
        if any(not a.isidentifier() for a in self.axes):
            raise ValueError("axis names must be identifiers")
        if self.time_axis not in self.axes:
            raise ValueError("time_axis must occur in axes")
        if self.tokenization not in {"cell", "row"}:
            raise ValueError("tokenization must be 'cell' or 'row'")
        if self.tokenization == "row":
            if self.axes[-1] != "feature" or self.time_axis == "feature":
                raise ValueError("row mode requires a final feature axis, distinct from time")
            if (
                not isinstance(self.num_features, int)
                or isinstance(self.num_features, bool)
                or self.num_features < 1
            ):
                raise ValueError("row mode requires positive num_features")
        elif self.num_features is not None:
            raise ValueError("num_features is only needed in row mode")
        token_axes = self.axes if self.tokenization == "cell" else self.axes[:-1]
        order = token_axes if self.attention_axes is None else tuple(self.attention_axes)
        if len(order) != len(token_axes) or set(order) != set(token_axes):
            raise ValueError("attention_axes must be a permutation of token axes")
        object.__setattr__(self, "attention_axes", order)
        for name in ("d_model", "n_heads", "depth", "ff_dim"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not isinstance(self.causal, bool):
            raise TypeError("causal must be boolean")
        if self.schedule not in {"stacked", "interleaved"}:
            raise ValueError("schedule must be 'stacked' or 'interleaved'")
        for axis, size in self.vocab_sizes.items():
            if axis not in self.axes or axis == self.time_axis:
                raise ValueError("vocab_sizes must name non-time axes")
            if not isinstance(size, int) or isinstance(size, bool) or size < 1:
                raise ValueError("vocabulary sizes must be positive integers")
