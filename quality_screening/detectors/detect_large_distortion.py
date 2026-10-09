'''检测大型异常扭曲。

思路：
- 全帧计算除骨盆外主要关节的姿态能量。
- 计算主要关节的 SO(3) 帧间旋转跳变。
- 骨盆不参与静态姿态能量，只使用更宽松的时间跳变阈值，避免误报蹲坐动作。

输出：quality.json 中的 checks.large_distortion。
- candidate：存在需要渲染复核的高风险姿态或跳变。
- normal：没有命中当前指标。

参数：见本文件 PARAMETERS，修改后同时影响单项测试和批量运行。
'''

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..events import representative_frames
from ..model import SequenceContext, result
from .common import mask_events


PARAMETERS = {
    "pose_energy_warning": 35.0,
    "frame_rotation_jump_rad": 1.0,
    "pelvis_rotation_jump_rad": 1.35,
    "min_duration_frames": 1,
}


def detect(context: SequenceContext, backend) -> dict:
    cfg = context.parameters["large_distortion"]
    names = [name.lower() for name in context.data.joint_names]
    body_words = ("hip", "spine", "chest", "neck", "head", "shoulder", "arm", "forearm", "leg", "shin", "foot")
    body = [
        index for index, name in enumerate(names)
        if any(word in name for word in body_words) and "hand" not in name
    ]
    if not body:
        return result("unavailable", reason="large-body joint mapping is unavailable")
    # Pelvis/root orientation naturally becomes large in squats, sitting and
    # floor motions.  It is excluded from static whole-body pose energy and is
    # handled only as a separately relaxed temporal jump signal.
    energy_body = [index for index in body if names[index] != "hips"]
    body_pose = context.data.poses[:, energy_body]
    pose_angle = Rotation.from_rotvec(body_pose.reshape(-1, 3)).magnitude().reshape(
        len(body_pose), len(energy_body)
    )
    pose_energy = np.square(pose_angle).sum(axis=1)
    non_pelvis_jump = context.pose_rotation_step[:, energy_body]
    pelvis_ids = [index for index in body if names[index] == "hips"]
    pelvis_jump = context.pose_rotation_step[:, pelvis_ids[0]] if pelvis_ids else np.zeros(len(body_pose))
    jump = non_pelvis_jump.max(axis=1)
    jump_joint = non_pelvis_jump.argmax(axis=1)
    pose_joint = pose_angle.argmax(axis=1)
    score = np.maximum.reduce([
        pose_energy / cfg["pose_energy_warning"],
        jump / cfg["frame_rotation_jump_rad"],
        pelvis_jump / cfg["pelvis_rotation_jump_rad"],
    ])
    mask = score > 1.0
    events = mask_events(mask, score, int(cfg["min_duration_frames"]), 1, "normalized_pose_risk")
    for item in events:
        peak = item["peak_frame"]
        components = (pose_energy[peak] / cfg["pose_energy_warning"],
                      jump[peak] / cfg["frame_rotation_jump_rad"],
                      pelvis_jump[peak] / cfg["pelvis_rotation_jump_rad"])
        trigger_type = int(np.argmax(components))
        trigger_index = (energy_body[int(pose_joint[peak])] if trigger_type == 0 else
                         energy_body[int(jump_joint[peak])] if trigger_type == 1 else pelvis_ids[0])
        item["metrics"].update({
            "pose_energy": float(pose_energy[peak]),
            "max_body_rotation_step_rad": float(jump[peak]),
            "trigger_type": "pose_energy" if trigger_type == 0 else "rotation_jump",
            "trigger_joint_name": context.data.joint_names[trigger_index],
            "comparison_frame": int(max(0, peak - 1)) if trigger_type != 0 else int(peak),
            "pelvis_rotation_step_rad": float(pelvis_jump[peak]),
        })
    candidates = representative_frames(
        score, 1.0, context.data.num_frames, context.parameters["candidate"], context.mode
    )
    status = "candidate" if events else "normal"
    return result(status, events, metrics={
        "mesh_candidate_frames": candidates,
        "candidate_count": len(candidates),
        "max_pose_energy": float(pose_energy.max(initial=0.0)),
        "max_body_rotation_step_rad": float(jump.max(initial=0.0)),
    })
