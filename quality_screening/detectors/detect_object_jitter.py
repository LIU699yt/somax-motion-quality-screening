'''检测物体抖动。

思路：
- 对手持物体分析物体相对手部的运动，排除人体行走带来的正常共同幅摆。
- 检查平移加速度、jerk 和旋转高频角加速度。
- 额外检查连续旋转方向反转和单帧极端翻转；规律单向开盖不算抖动。

输出：quality.json 中的 checks.object_jitter。
参数：见本文件 PARAMETERS。
'''

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation

from ..math_utils import finite_difference, rotation_matrix_step, smooth_moving_average
from ..model import SequenceContext, result
from .common import mask_events


PARAMETERS = {
    "min_duration_frames": 3,
    "smoothing_frames": 7,
    "carried_hand_distance_m": 0.35,
    "relative_acceleration_mps2": 35.0,
    "relative_jerk_mps3": 700.0,
    "relative_angular_acceleration_radps2": 120.0,
    "min_relative_displacement_m": 0.0,
    "abrupt_rotation_baseline_floor_rad": 0.03,
    "reversal_rotation_step_rad": 0.10,
    "reversal_direction_cosine": -0.35,
    "severe_rotation_step_rad": 1.5,
}


def detect(context: SequenceContext, backend) -> dict:
    objects = context.data.objects
    if objects is None:
        return result("unavailable", reason="object motion is missing")
    cfg = context.parameters["object_jitter"]
    translation = objects.translation.astype(np.float64)
    smooth = smooth_moving_average(translation, int(cfg["smoothing_frames"]))
    compensated_track = smooth.copy()
    motion_acc = np.linalg.norm(finite_difference(smooth, context.data.fps, 2), axis=-1)
    motion_jerk = np.linalg.norm(finite_difference(smooth, context.data.fps, 3), axis=-1)

    carried = np.zeros(translation.shape[1], dtype=bool)
    if context.data.joints is not None:
        names = [name.lower() for name in context.data.joint_names]
        hands = [index for index, name in enumerate(names) if name in {"lefthand", "righthand"}]
        if hands:
            hand_points = context.data.joints[:, hands]
            distance = np.linalg.norm(translation[:, :, None] - hand_points[:, None], axis=-1)
            median_by_hand = np.median(distance, axis=0)
            nearest_hand = median_by_hand.argmin(axis=1)
            median_distance = median_by_hand[np.arange(len(nearest_hand)), nearest_hand]
            carried = median_distance <= float(cfg["carried_hand_distance_m"])
            for object_index in np.flatnonzero(carried):
                hand = hand_points[:, nearest_hand[object_index]]
                relative = smooth[:, object_index] - smooth_moving_average(hand, int(cfg["smoothing_frames"]))
                compensated_track[:, object_index] = relative
                motion_acc[:, object_index] = np.linalg.norm(finite_difference(relative, context.data.fps, 2), axis=-1)
                motion_jerk[:, object_index] = np.linalg.norm(finite_difference(relative, context.data.fps, 3), axis=-1)
    acc = motion_acc.max(axis=1)
    jerk = motion_jerk.max(axis=1)
    angular_step = rotation_matrix_step(objects.rotation)
    angular_high = angular_step - smooth_moving_average(angular_step, int(cfg["smoothing_frames"]))
    angular_acc = np.abs(finite_difference(angular_high, context.data.fps, 1)).max(axis=1)
    score = np.maximum.reduce([
        acc / cfg["relative_acceleration_mps2"],
        jerk / cfg["relative_jerk_mps3"],
        angular_acc / cfg["relative_angular_acceleration_radps2"],
    ])
    events = mask_events(score > 1.0, score, int(cfg["min_duration_frames"]), 1, "normalized_object_jitter")
    filtered = []
    for item in events:
        start, end = item["start_frame"], item["end_frame"]
        window = compensated_track[start : end + 1]
        relative_displacement = float(np.linalg.norm(window - window[:1], axis=-1).max())
        if relative_displacement < float(cfg["min_relative_displacement_m"]):
            continue
        item["metrics"]["event_relative_excursion_m"] = relative_displacement
        filtered.append(item)
    events = filtered
    # Preserve rapid rotational failures before smoothing.  A large step alone
    # is not jitter: doors and laptop lids rotate quickly but monotonically.
    # Require either an extreme one-frame jump or a prompt direction reversal.
    local_rotation = median_filter(angular_step, size=(7, 1), mode="nearest")
    flip_ratio = angular_step / np.maximum(local_rotation, float(cfg["abrupt_rotation_baseline_floor_rad"]))
    relative_rotation = objects.rotation[1:] @ np.swapaxes(objects.rotation[:-1], -1, -2)
    rotation_vector = np.zeros((*angular_step.shape, 3), dtype=np.float64)
    rotation_vector[1:] = Rotation.from_matrix(relative_rotation.reshape(-1, 3, 3)).as_rotvec().reshape(
        relative_rotation.shape[:2] + (3,)
    )
    previous_vector = np.roll(rotation_vector, 1, axis=0)
    direction_cosine = np.sum(rotation_vector * previous_vector, axis=-1) / np.maximum(
        angular_step * np.roll(angular_step, 1, axis=0), 1e-8
    )
    reversal = (
        (angular_step >= float(cfg["reversal_rotation_step_rad"]))
        & (np.roll(angular_step, 1, axis=0) >= float(cfg["reversal_rotation_step_rad"]))
        & (direction_cosine <= float(cfg["reversal_direction_cosine"]))
    )
    reversal[0] = False
    extreme = angular_step >= float(cfg["severe_rotation_step_rad"])
    flip_mask = reversal | extreme
    flip_score = np.maximum(
        np.where(reversal, -direction_cosine / -float(cfg["reversal_direction_cosine"]), 0.0),
        angular_step / float(cfg["severe_rotation_step_rad"]),
    )
    per_frame_flip = flip_mask.any(axis=1)
    per_frame_score = np.where(per_frame_flip, flip_score.max(axis=1), 0.0)
    flip_events = mask_events(per_frame_flip, per_frame_score, 1, 1, "normalized_abrupt_rotation")
    for item in flip_events:
        peak = item["peak_frame"]
        object_index = int(np.argmax(flip_score[peak]))
        item["confidence"] = "high"
        item["metrics"].update({
            "object_pose_index": object_index,
            "rotation_step_rad": float(angular_step[peak, object_index]),
            "local_rotation_baseline_rad": float(local_rotation[peak, object_index]),
            "rotation_baseline_ratio": float(flip_ratio[peak, object_index]),
            "rotation_direction_cosine": float(direction_cosine[peak, object_index]),
            "trigger_type": "rotation_reversal" if reversal[peak, object_index] else "extreme_rotation_jump",
        })
    occupied = {(item["start_frame"], item["end_frame"]) for item in events}
    events.extend(item for item in flip_events if (item["start_frame"], item["end_frame"]) not in occupied)
    events.sort(key=lambda item: item["start_frame"])
    for item in events:
        item["metrics"]["carried_objects_compensated"] = int(carried.sum())
    return result("abnormal" if events else "normal", events, metrics={
        "method": "high_frequency_object_motion_relative_to_near_hand_when_carried",
        "carried_objects_compensated": int(carried.sum()),
    })
