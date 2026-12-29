"""Quantile normalization for state and action tensors."""

import numpy as np

from .geometry import ROTATION_DIMS, UNIFY_INDICES


def quantiles(block):
    lo, hi = (np.array(block[k], dtype=np.float32) for k in ("q01", "q99"))
    if lo.shape != (58,) or hi.shape != (58,) or not np.isfinite([lo, hi]).all() or (hi < lo).any():
        raise ValueError("Expected finite ordered compact58 quantiles")
    lo[ROTATION_DIMS], hi[ROTATION_DIMS] = -1, 1
    return lo, np.maximum(hi - lo, 1e-6)


def normalize(values, stats, bound):
    values = np.asarray(values, dtype=np.float32)
    if values.shape[-1] != 58 or not np.isfinite(values).all():
        raise ValueError("Expected finite compact58 input")
    lo, width = stats
    output = np.clip(((values - lo) / width) * 2.0 - 1.0, -bound, bound).astype(np.float32)
    output[..., ROTATION_DIMS] = values[..., ROTATION_DIMS]
    return output


XYZ = np.r_[0:3, 29:32]


class HandsOnNormalizer:
    def __init__(self, stats):
        self.bound = stats["quantile_clip"]
        self.state_stats = quantiles(stats["eef_state"])
        self.stats = quantiles(stats["eef"])
        self.scale = np.asarray(stats["xyz_scale_m"], dtype=np.float32)
        if self.scale.shape != (32, 6) or not np.isfinite(self.scale).all() or np.any(self.scale < 0.001):
            raise ValueError("Expected 32 x 6 XYZ scales of at least 1 mm")
        lo, width = self.stats
        self.factor = 2.0 / width
        self.center = lo + width / 2.0

    def normalize(self, values):
        return normalize(values, self.state_stats, self.bound)

    def normalize_actions(self, values):
        values = np.asarray(values, dtype=np.float32)
        if values.shape != (32, 58):
            raise ValueError("Expected a [32, 58] command chunk")
        result = normalize(values, self.stats, self.bound)
        result[:, XYZ] = np.clip(values[:, XYZ] / self.scale, -self.bound, self.bound)
        return result

    def unnormalize(self, values):
        values = np.asarray(values, dtype=np.float32)
        if values.shape[-2:] != (32, 58):
            raise ValueError("Expected an action chunk ending in [32,58]")
        output = values / self.factor + self.center
        output[..., ROTATION_DIMS] = values[..., ROTATION_DIMS]
        output[..., XYZ] = values[..., XYZ] * self.scale
        return output


class UnifiedNormalizer:
    def __init__(self, inner):
        self.inner = inner

    def normalize(self, values):
        compact = self.inner.normalize(values)
        state = np.zeros((*compact.shape[:-1], 120), dtype=np.float32)
        state[..., UNIFY_INDICES] = compact
        return state

    def unnormalize(self, values):
        if values.shape[-1] != 120:
            raise ValueError("Expected 120 action slots")
        return self.inner.unnormalize(values[..., UNIFY_INDICES])
