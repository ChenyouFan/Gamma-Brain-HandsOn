"""EEF52 state and action coordinate transforms."""

import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = ("front", "wrist_left", "wrist_right")
VIEW_IDS = (0, 1, 2)
UNIFY_MAP = ["0-8", "10-29", "34-42", "44-63"]
UNIFY_INDICES = np.r_[0:9, 10:30, 34:43, 44:64]
ROTATION_DIMS = np.r_[3:9, 32:38]
SLOT_MASK = np.zeros(120, dtype=bool)
SLOT_MASK[UNIFY_INDICES] = True


def _values(value, dim):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim < 1 or value.shape[-1] != dim or not np.isfinite(value).all():
        raise ValueError(f"Expected finite HandsOn values with last dimension {dim}")
    return value


def _matrix(rotvec):
    return Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(*rotvec.shape[:-1], 3, 3)


def _six(matrix):
    return np.concatenate((matrix[..., :, 0], matrix[..., :, 1]), axis=-1)


def _rotation(six):
    # Fail explicitly on degenerate network predictions.
    first, second = six[..., :3], six[..., 3:]
    norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Degenerate HandsOn rot6d first column")
    first = first / norm
    second = second - (first * second).sum(axis=-1, keepdims=True) * first
    norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Degenerate HandsOn rot6d collinear columns")
    second = second / norm
    return np.stack((first, second, np.cross(first, second)), axis=-1)


PROFILE = "eef_local_rot6d"
# Columns are the standard tool axes in each native ROKAE/Wuji palm: +Z, +Y, -X.
PALM_FROM_TOOL = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
GEOMETRY = {
    "state_representation": "eef_world_rot6d",
    "action_representation": PROFILE,
    "reference_frame": "simulation_world_forward_left_up",
    "palm_from_tool": PALM_FROM_TOOL.tolist(),
    "relative_anchor": "own_measured_tool_at_chunk_start",
    "relative_translation": "S_anchor.T @ (p_target - p_anchor)",
    "relative_rotation": "S_anchor.T @ S_target",
    "finger_targets": "absolute_command_rad",
}


def encode_state(raw):
    """Absolute XYZ in the simulator world, canonical tool columns, actual joint angles."""
    raw = _values(raw, 52)
    parts = []
    for start in (26, 0):  # wire right,left -> compact left,right
        tool = _matrix(raw[..., start + 3 : start + 6]) @ PALM_FROM_TOOL
        parts.extend((raw[..., start : start + 3], _six(tool), raw[..., start + 6 : start + 26]))
    return np.concatenate(parts, axis=-1).astype(np.float32)


def relative_actions(targets, anchor):
    """Both inputs are canonical compact58. The same measured anchor serves the whole chunk."""
    result = targets.copy()
    for start in (0, 29):
        xyz, rot = slice(start, start + 3), slice(start + 3, start + 9)
        x, y = anchor[..., start + 3 : start + 6], anchor[..., start + 6 : start + 9]
        inverse = np.stack((x, y, np.cross(x, y)), axis=-2)
        result[..., xyz] = (inverse @ (targets[..., xyz] - anchor[..., xyz])[..., None])[..., 0]
        columns = np.stack(
            (targets[..., start + 3 : start + 6], targets[..., start + 6 : start + 9]), axis=-1
        )
        result[..., rot] = _six(inverse @ columns)
    return result


def decode_actions(actions, anchor):
    """Return absolute right26,left26 commands in HandsOn's native palm convention."""
    actions, anchor = _values(actions, 58), _values(anchor, 52)
    result = np.empty((*actions.shape[:-1], 52), dtype=np.float32)
    for compact, raw in ((0, 26), (29, 0)):
        tool = _matrix(anchor[..., raw + 3 : raw + 6]) @ PALM_FROM_TOOL
        delta = actions[..., compact : compact + 3]
        result[..., raw : raw + 3] = anchor[..., raw : raw + 3] + (tool @ delta[..., None])[..., 0]
        palm = tool @ _rotation(actions[..., compact + 3 : compact + 9]) @ PALM_FROM_TOOL.T
        result[..., raw + 3 : raw + 6] = (
            Rotation.from_matrix(palm.reshape(-1, 3, 3)).as_rotvec().reshape(delta.shape)
        )
        result[..., raw + 6 : raw + 26] = actions[..., compact + 9 : compact + 29]
    return result
