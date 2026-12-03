"""Masked scalar reconstruction over named axes."""

import math
from dataclasses import asdict

import torch
from torch import nn

from .attention import AxisAttention
from .config import AxialConfig


def boolean_mask(mask, values, name, *, default):
    if mask is None:
        return default
    if mask.shape != values.shape or mask.dtype != torch.bool or mask.device != values.device:
        raise ValueError(f"{name} must be boolean, same shape and device as values")
    return mask


def prepare_input(values, observed_mask=None, valid_mask=None, hide_mask=None):
    """Return sanitized values, visibility and validity without exposing targets."""
    if not values.is_floating_point():
        raise TypeError("values must be a floating-point tensor")
    valid = boolean_mask(
        valid_mask, values, "valid_mask", default=torch.ones_like(values, dtype=torch.bool)
    )
    observed = boolean_mask(
        observed_mask, values, "observed_mask", default=torch.isfinite(values) & valid
    )
    hidden = boolean_mask(hide_mask, values, "hide_mask", default=torch.zeros_like(valid))
    if (observed & ~valid).any() or (hidden & ~valid).any():
        raise ValueError("observed and hidden cells must be valid")
    visible = observed & ~hidden
    if not torch.isfinite(values[visible]).all():
        raise ValueError("visible values must be finite")
    return torch.where(visible, values, 0.0), visible, valid


def sinusoidal_positions(positions, width):
    """Continuous positions, including odd hidden widths and irregular time."""
    frequencies = torch.exp(
        torch.arange(0, width, 2, device=positions.device, dtype=positions.dtype)
        * (-math.log(10000.0) / width)
    )
    phase = positions[..., None] * frequencies
    result = positions.new_zeros(*positions.shape, width)
    result[..., 0::2] = phase.sin()
    result[..., 1::2] = phase[..., : width // 2].cos()
    return result


class AxialReconstructor(nn.Module):
    """Predict one scalar per input cell; outputs always match the input shape.

    Invalid cells output zero and do not influence valid cells. Natural missing
    values and artificially hidden targets have identical input representations.
    Causality follows the order of the time axis (including same-time covariates).
    ``positions`` must be increasing, shaped (time,) or (batch, time).
    Identity IDs can be (axis_length,) or (batch, axis_length).
    ``causal=None`` uses the saved config; a boolean explicitly overrides the
    temporal policy for this call (e.g. bidirectional historical training gaps).
    """

    def __init__(self, config: AxialConfig | None = None):
        super().__init__()
        # Own the config dictionaries so caller mutations cannot change a built model.
        self.config = AxialConfig(**asdict(config or AxialConfig()))
        c = self.config
        self.input_projection = nn.Linear(4, c.d_model)
        # ModuleList permits axis names that overlap with nn.Module attributes.
        self.embedding_index = {axis: i for i, axis in enumerate(c.vocab_sizes)}
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size, c.d_model) for size in c.vocab_sizes.values()]
        )
        self.token_axes = c.axes if c.tokenization == "cell" else c.axes[:-1]
        self.row_projection = (
            nn.Linear(c.num_features * c.d_model, c.d_model) if c.tokenization == "row" else None
        )
        order = c.attention_axes
        self.layer_axes = (
            tuple(axis for axis in order for _ in range(c.depth))
            if c.schedule == "stacked"
            else order * c.depth
        )
        # Construct each layer independently; no cloned identical initialization.
        self.layers = nn.ModuleList(
            [AxisAttention(c.d_model, c.n_heads, c.ff_dim, c.dropout) for _ in self.layer_axes]
        )
        self.dropout = nn.Dropout(c.dropout)
        self.norm = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.num_features if c.tokenization == "row" else 1)

    def _identity(self, axis, values, axis_ids):
        index = self.config.axes.index(axis) + 1
        length, batch = values.shape[index], values.shape[0]
        ids = axis_ids.get(axis)
        if ids is None:
            ids = torch.arange(length, device=values.device)
        if ids.dtype != torch.long or ids.device != values.device:
            raise ValueError(f"{axis} IDs must be int64 on the values device")
        if ids.shape == (length,):
            ids = ids[None].expand(batch, -1)
        if ids.shape != (batch, length):
            raise ValueError(f"{axis} IDs must have shape ({length},) or ({batch}, {length})")
        if (ids < 0).any() or (ids >= self.config.vocab_sizes[axis]).any():
            raise ValueError(f"{axis} IDs outside configured vocabulary")
        embedding = self.embeddings[self.embedding_index[axis]](ids)
        shape = [batch] + [1] * len(self.config.axes) + [self.config.d_model]
        shape[index] = length
        return embedding.reshape(shape)

    def forward(
        self,
        values,
        *,
        observed_mask=None,
        valid_mask=None,
        hide_mask=None,
        positions=None,
        axis_ids=None,
        causal: bool | None = None,
    ):
        c = self.config
        if causal is not None and not isinstance(causal, bool):
            raise TypeError("causal override must be boolean or None")
        causal_temporal = c.causal if causal is None else causal
        if values.ndim != len(c.axes) + 1 or any(n < 1 for n in values.shape):
            raise ValueError(f"values must have nonempty shape (batch, {', '.join(c.axes)})")
        if c.tokenization == "row" and values.shape[-1] != c.num_features:
            raise ValueError("row mode requires the configured fixed feature count and order")
        clean, visible, valid = prepare_input(values, observed_mask, valid_mask, hide_mask)
        axis_ids = {} if axis_ids is None else axis_ids
        if set(axis_ids) - set(c.vocab_sizes):
            raise ValueError("axis_ids supplied for axes without identity embeddings")
        dtype = self.input_projection.weight.dtype
        channels = torch.stack((clean, visible, valid & ~visible, valid), dim=-1).to(dtype)
        h = self.input_projection(channels)
        if c.tokenization == "cell":
            for axis in c.vocab_sizes:
                h = h + self._identity(axis, values, axis_ids)
            token_valid = valid
        else:
            if "feature" in c.vocab_sizes:
                h = h + self._identity("feature", values, axis_ids)
            h = torch.where(valid[..., None], h, 0.0)
            h = self.row_projection(h.flatten(-2))
            for axis in c.vocab_sizes:
                if axis != "feature":
                    h = h + self._identity(axis, values, axis_ids).squeeze(-2)
            token_valid = valid.any(-1)
        time_dim = c.axes.index(c.time_axis) + 1
        batch, length = values.shape[0], values.shape[time_dim]
        if positions is None:
            positions = torch.arange(length, device=values.device, dtype=dtype)
        if positions.device != values.device:
            raise ValueError("positions must be on the values device")
        if positions.shape == (length,):
            positions = positions[None].expand(batch, -1)
        if positions.shape != (batch, length):
            raise ValueError("positions must have shape (time,) or (batch, time)")
        if not torch.isfinite(positions).all() or (positions[:, 1:] <= positions[:, :-1]).any():
            raise ValueError("positions must be finite and strictly increasing")
        shape = [batch] + [1] * len(self.token_axes) + [c.d_model]
        shape[time_dim] = length
        h = self.dropout(h + sinusoidal_positions(positions.to(dtype), c.d_model).reshape(shape))
        h = torch.where(token_valid[..., None], h, 0.0)
        for axis, layer in zip(self.layer_axes, self.layers):
            h = layer(
                h,
                token_valid,
                axis=self.token_axes.index(axis),
                causal=causal_temporal and axis == c.time_axis,
            )
        output = self.head(self.norm(h))
        if c.tokenization == "cell":
            output = output.squeeze(-1)
        return torch.where(valid, output, 0.0)
