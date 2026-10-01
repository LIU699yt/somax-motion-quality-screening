from __future__ import annotations

from .math_utils import finite_difference, rotation_step
from .model import SequenceContext, SequenceData


def build_context(data: SequenceData, config: dict, thresholds: dict, mode: str) -> SequenceContext:
    velocity = finite_difference(data.root_translation, data.fps, 1)
    acceleration = finite_difference(data.root_translation, data.fps, 2)
    jerk = finite_difference(data.root_translation, data.fps, 3)
    return SequenceContext(
        data=data,
        config=config,
        thresholds=thresholds,
        mode=mode,
        pose_rotation_step=rotation_step(data.poses),
        root_velocity=velocity,
        root_acceleration=acceleration,
        root_jerk=jerk,
    )
