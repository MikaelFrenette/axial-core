"""Fully specified stationary Gaussian state-space processes and holdouts."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Process:
    name: str
    transition: np.ndarray
    innovation: np.ndarray
    loading: np.ndarray
    measurement: np.ndarray
    entities: int
    features: int

    def stationary_covariance(self):
        covariance = np.zeros_like(self.innovation)
        for _ in range(10000):
            updated = self.transition @ covariance @ self.transition.T + self.innovation
            if np.max(np.abs(updated - covariance)) < 1e-13:
                return updated
            covariance = updated
        raise RuntimeError("stationary covariance did not converge")

    def sample(self, length, seed):
        """z_t=A z_(t-1)+eta_t; x_t=H z_t+epsilon_t; output (E,T,F)."""
        if length < 1:
            raise ValueError("length must be positive")
        rng = np.random.default_rng(seed)
        state = rng.multivariate_normal(
            np.zeros(len(self.transition)), self.stationary_covariance()
        )
        output = []
        for _ in range(length):
            output.append(
                self.loading @ state
                + rng.multivariate_normal(np.zeros(len(self.loading)), self.measurement)
            )
            state = self.transition @ state + rng.multivariate_normal(
                np.zeros(len(state)), self.innovation
            )
        return np.asarray(output).reshape(length, self.entities, self.features).transpose(1, 0, 2)

    def observation_covariance(self, length):
        """Dense covariance in (time, entity, feature) order for oracle conditioning."""
        sigma = self.stationary_covariance()
        lag = [
            self.loading @ np.linalg.matrix_power(self.transition, k) @ sigma @ self.loading.T
            for k in range(length)
        ]
        return np.block(
            [
                [
                    lag[t - s] + (self.measurement if t == s else 0) if t >= s else lag[s - t].T
                    for s in range(length)
                ]
                for t in range(length)
            ]
        )

    def specification(self):
        return {
            "name": self.name,
            "entities": self.entities,
            "features": self.features,
            **{
                key: getattr(self, key).tolist()
                for key in ("transition", "innovation", "loading", "measurement")
            },
        }


def defined_processes():
    phi = np.array([0.85, 0.60, -0.50, 0.0])
    independent = Process(
        "independent_ar", np.diag(phi), np.diag(1 - phi**2), np.eye(4), np.zeros((4, 4)), 1, 4
    )
    coupled = Process(
        "coupled_var",
        0.55 * np.eye(4) + 0.25 * np.roll(np.eye(4), 1, axis=1),
        0.2 * np.eye(4),
        np.eye(4),
        np.zeros((4, 4)),
        1,
        4,
    )
    angles = np.linspace(0.2, 2.6, 12)
    loading = np.column_stack((np.cos(angles), np.sin(angles)))
    factor = Process(
        "factor_panel",
        np.diag([0.92, 0.65]),
        np.diag(1 - np.array([0.92, 0.65]) ** 2),
        loading,
        0.12**2 * np.eye(12),
        3,
        4,
    )
    noise = Process("white_noise", np.zeros((4, 4)), np.eye(4), np.eye(4), np.zeros((4, 4)), 1, 4)
    return {p.name: p for p in (independent, coupled, factor, noise)}


def holdouts(shape, seed):
    """Fixed evaluation masks, made independently of values."""
    entities, length, features = shape
    if length < 16:
        raise ValueError("evaluation segments require at least 16 time points")
    rng = np.random.default_rng(seed)
    random = rng.random(shape) < 0.2
    if not random.any():
        random[0, 0, 0] = True
    blocks = np.zeros(shape, dtype=bool)
    selected = rng.choice(entities * features, size=max(1, entities * features // 2), replace=False)
    for index in selected:
        entity, feature = divmod(int(index), features)
        start = int(rng.integers(0, length - 8 + 1))
        blocks[entity, start : start + 8, feature] = True
    trajectory = np.zeros(shape, dtype=bool)
    entity, feature = divmod(int(rng.integers(entities * features)), features)
    trajectory[entity, :, feature] = True
    return {"random_cells": random, "blocks": blocks, "trajectory": trajectory}


def linear_fill(values, hidden, mean):
    """Within-trajectory interpolation; boundary nearest-value and train-mean fallback."""
    result = values.copy()
    times = np.arange(values.shape[1])
    for entity in range(values.shape[0]):
        for feature in range(values.shape[2]):
            visible = ~hidden[entity, :, feature]
            result[entity, :, feature] = (
                np.interp(times, times[visible], values[entity, visible, feature])
                if visible.any()
                else mean[entity, 0, feature]
            )
    return result


def gaussian_conditional(values, hidden, covariance):
    """Exact known-process conditional mean given ONLY visible segment observations.

    Privileged knowledge of A,Q,H,R, but never hidden truth. Not a fitted competitor.
    """
    length = values.shape[1]
    flat = values.transpose(1, 0, 2).reshape(-1)
    target = hidden.transpose(1, 0, 2).reshape(-1)
    seen = ~target
    prediction = np.zeros_like(flat)
    if seen.any():
        prediction[target] = covariance[np.ix_(target, seen)] @ np.linalg.solve(
            covariance[np.ix_(seen, seen)], flat[seen]
        )
    prediction[seen] = flat[seen]
    return prediction.reshape(length, values.shape[0], values.shape[2]).transpose(1, 0, 2)
