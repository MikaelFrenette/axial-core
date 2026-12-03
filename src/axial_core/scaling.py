"""Explicit fit/transform scaling; no inference-time refitting or global fallback."""

import torch


class FeatureStandardizer:
    """Per-feature statistics over all leading dimensions, fit on visible data.

    Fit on the training split with holdouts excluded. No observations for a
    feature is an error; constant features use scale 1. State is plain tensors.
    The caller owns feature identity/order and must reuse it when transforming.
    """

    def __init__(self, epsilon: float = 1e-6):
        if not 0 < epsilon < float("inf"):
            raise ValueError("epsilon must be finite and positive")
        self.epsilon = epsilon
        self.mean = None
        self.scale = None
        self.count = None

    def fit(self, values, observed_mask):
        if values.ndim < 2 or not values.is_floating_point():
            raise ValueError("values must be a floating tensor with a final feature axis")
        if observed_mask.shape != values.shape or observed_mask.dtype != torch.bool:
            raise ValueError("observed_mask must be boolean and match values")
        if not torch.isfinite(values[observed_mask]).all():
            raise ValueError("selected fit values must be finite")
        # Float64 moments avoid overflow and reduce cancellation for large offsets.
        x = values.detach().double().reshape(-1, values.shape[-1])
        mask = observed_mask.reshape_as(x)
        count = mask.sum(0)
        if (count == 0).any():
            raise ValueError("every feature needs at least one visible training observation")
        clean = torch.where(mask, x, 0.0)
        mean = clean.sum(0) / count
        variance = torch.where(mask, x - mean, 0.0).square().sum(0) / count
        scale = variance.sqrt()
        scale = torch.where(scale > self.epsilon, scale, 1.0)
        self.mean, self.scale, self.count = mean.cpu(), scale.cpu(), count.cpu()
        return self

    def _parameters(self, values):
        if self.mean is None:
            raise RuntimeError("fit the standardizer before transforming")
        if not values.is_floating_point() or values.shape[-1] != self.mean.numel():
            raise ValueError("floating values must match fitted feature count and order")
        return self.mean.to(values), self.scale.to(values)

    def transform(self, values):
        mean, scale = self._parameters(values)
        return (values - mean) / scale

    def inverse_transform(self, values):
        mean, scale = self._parameters(values)
        return values * scale + mean

    def state_dict(self):
        if self.mean is None:
            raise RuntimeError("standardizer is not fitted")
        return {
            "mean": self.mean.clone(),
            "scale": self.scale.clone(),
            "count": self.count.clone(),
            "epsilon": self.epsilon,
        }

    @classmethod
    def from_state_dict(cls, state):
        obj = cls(state["epsilon"])
        mean, scale, count = (
            state[key].detach().cpu().clone() for key in ("mean", "scale", "count")
        )
        if mean.ndim != 1 or scale.shape != mean.shape or count.shape != mean.shape:
            raise ValueError("invalid standardizer state shapes")
        if (
            not torch.isfinite(mean).all()
            or not torch.isfinite(scale).all()
            or (scale <= 0).any()
            or (count < 1).any()
        ):
            raise ValueError("invalid standardizer state values")
        obj.mean, obj.scale, obj.count = mean, scale, count
        return obj
