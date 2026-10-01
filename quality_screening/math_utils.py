from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def finite_difference(values: np.ndarray, fps: float, order: int = 1) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64)
    for _ in range(order):
        if len(out) < 2:
            return np.zeros_like(values, dtype=np.float64)
        out = np.gradient(out, axis=0) * fps
    return out


def rotation_step(rotvec: np.ndarray) -> np.ndarray:
    """Return geodesic step angles with shape (T, J), first frame zero."""
    values = np.asarray(rotvec, dtype=np.float64)
    t, joints, _ = values.shape
    matrices = Rotation.from_rotvec(values.reshape(-1, 3)).as_matrix().reshape(t, joints, 3, 3)
    relative = matrices[1:] @ np.swapaxes(matrices[:-1], -1, -2)
    trace = np.trace(relative, axis1=-2, axis2=-1)
    angles = np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    return np.concatenate([np.zeros((1, joints)), angles], axis=0)


def rotation_matrix_step(matrices: np.ndarray) -> np.ndarray:
    relative = matrices[1:] @ np.swapaxes(matrices[:-1], -1, -2)
    trace = np.trace(relative, axis1=-2, axis2=-1)
    angles = np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    return np.concatenate([np.zeros_like(angles[:1]), angles], axis=0)


def vector_norm(values: np.ndarray) -> np.ndarray:
    return np.linalg.norm(values, axis=-1)


def contiguous_ranges(mask: np.ndarray, min_length: int = 1, merge_gap: int = 0) -> list[tuple[int, int]]:
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    ranges: list[tuple[int, int]] = []
    start = previous = int(indices[0])
    for index in indices[1:]:
        index = int(index)
        if index - previous > merge_gap + 1:
            if previous - start + 1 >= min_length:
                ranges.append((start, previous))
            start = index
        previous = index
    if previous - start + 1 >= min_length:
        ranges.append((start, previous))
    return ranges


def smooth_moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values.astype(np.float64, copy=True)
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(values, [(pad, pad)] + [(0, 0)] * (values.ndim - 1), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / window
    return np.apply_along_axis(lambda x: np.convolve(x, kernel, mode="valid"), 0, padded)


def merge_dict(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_dict(out[key], value)
        else:
            out[key] = value
    return out
