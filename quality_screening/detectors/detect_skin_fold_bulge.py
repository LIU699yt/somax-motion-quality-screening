'''检测糖纸效应、局部折痕和鼓包。

思路：关节大弯曲先生成事件；候选帧必须重建 人体几何模型 局部 mesh，并和同一
identity 的零姿态参考 mesh 比较三角形面积及边长。局部 mesh 未确认的高弯曲
仍以低置信度保留，避免关节中心裁剪范围漏掉真实折叠。

输出：quality.json 中的 checks.skin_fold_bulge。
参数：见本文件 PARAMETERS。
'''

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..model import SequenceContext, result
from .common import mask_events


PARAMETERS = {
    "bend_candidate_rad": 2.8,
    "local_radius_m": 0.16,
    "area_ratio_min": 0.18,
    "area_ratio_max": 5.0,
    "edge_ratio_min": 0.40,
    "edge_ratio_max": 2.50,
    "bad_face_fraction": 0.05,
    "severe_face_count": 2,
    "severe_area_ratio_min": 0.12,
    "severe_area_ratio_max": 6.0,
    "severe_edge_ratio_min": 0.22,
    "severe_edge_ratio_max": 4.0,
    "min_local_faces": 20,
}


def _triangle_metrics(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    triangles = vertices[faces]
    edges = np.stack([
        np.linalg.norm(triangles[:, 1] - triangles[:, 0], axis=1),
        np.linalg.norm(triangles[:, 2] - triangles[:, 1], axis=1),
        np.linalg.norm(triangles[:, 0] - triangles[:, 2], axis=1),
    ], axis=1)
    area = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    )
    return area, edges


def detect(context: SequenceContext, backend) -> dict:
    target_names = {
        "leftforearm", "rightforearm", "leftshin", "rightshin", "lefthand", "righthand",
        "left_elbow", "right_elbow", "left_knee", "right_knee", "left_wrist", "right_wrist",
    }
    ids = [
        index for index, name in enumerate(context.data.joint_names)
        if name.lower() in target_names
    ]
    if not ids:
        return result("unavailable", reason="elbow/knee/wrist joint mapping is unavailable")
    poses = context.data.poses[:, ids]
    angle = Rotation.from_rotvec(poses.reshape(-1, 3)).magnitude().reshape(
        len(poses), len(ids)
    ).max(axis=1)
    threshold = float(context.parameters["skin_fold_bulge"]["bend_candidate_rad"])
    risk = angle / threshold
    bend_events = mask_events(angle > threshold, risk, 1, 1, "local_bend_risk")
    # One strongest frame per bend event is sufficient for the expensive mesh
    # pass.  Periodic normal-audit frames belong to dataset QA, not fold events.
    frames = sorted(
        (item["peak_frame"] for item in bend_events),
        key=lambda frame: float(risk[frame]),
        reverse=True,
    )
    frames.sort()
    if not bend_events:
        return result("normal", metrics={"mesh_candidate_frames": frames})
    if backend is None or not getattr(backend, "available", False):
        return result("unavailable", reason="人体几何模型 mesh backend is required for local surface verification")

    cfg = context.parameters["skin_fold_bulge"]
    try:
        faces = backend.faces(context.data)
        reference_vertices, reference_joints = backend.reference_geometry(context.data)
        posed_vertices = backend.vertices(context.data, frames)
    except Exception as error:
        return result("unavailable", reason=f"local 人体几何模型 mesh reconstruction failed: {error}")

    reference_area, reference_edges = _triangle_metrics(reference_vertices, faces)
    face_centres = reference_vertices[faces].mean(axis=1)
    verified = []
    for frame_index, frame in enumerate(frames):
        local_index = int(np.argmax(Rotation.from_rotvec(context.data.poses[frame, ids]).magnitude()))
        joint_index = ids[local_index]
        local_faces = np.linalg.norm(face_centres - reference_joints[joint_index], axis=1) <= float(cfg["local_radius_m"])
        if int(local_faces.sum()) < int(cfg["min_local_faces"]):
            continue
        selected = faces[local_faces]
        posed_area, posed_edges = _triangle_metrics(posed_vertices[frame_index], selected)
        base_area = np.maximum(reference_area[local_faces], 1e-12)
        base_edges = np.maximum(reference_edges[local_faces], 1e-12)
        area_ratio = posed_area / base_area
        edge_ratio = posed_edges / base_edges
        bad = (
            (area_ratio < float(cfg["area_ratio_min"]))
            | (area_ratio > float(cfg["area_ratio_max"]))
            | (edge_ratio.min(axis=1) < float(cfg["edge_ratio_min"]))
            | (edge_ratio.max(axis=1) > float(cfg["edge_ratio_max"]))
        )
        bad_fraction = float(bad.mean())
        severe = (
            (area_ratio < float(cfg["severe_area_ratio_min"]))
            | (area_ratio > float(cfg["severe_area_ratio_max"]))
            | (edge_ratio.min(axis=1) < float(cfg["severe_edge_ratio_min"]))
            | (edge_ratio.max(axis=1) > float(cfg["severe_edge_ratio_max"]))
        )
        severe_count = int(severe.sum())
        fraction_triggered = bad_fraction >= float(cfg["bad_face_fraction"])
        severe_triggered = severe_count >= int(cfg["severe_face_count"])
        if not fraction_triggered and not severe_triggered:
            continue
        verified.append({
            "start_frame": int(frame),
            "end_frame": int(frame),
            "peak_frame": int(frame),
            "severity": "warning",
            "confidence": "medium",
            "metrics": {
                "joint_name": context.data.joint_names[joint_index],
                "bend_angle_rad": float(angle[frame]),
                "local_face_count": int(local_faces.sum()),
                "bad_face_fraction": bad_fraction,
                "severe_face_count": severe_count,
                "geometry_trigger": "bad_face_fraction" if fraction_triggered else "severe_local_faces",
                "minimum_area_ratio": float(area_ratio.min()),
                "maximum_area_ratio": float(area_ratio.max()),
                "minimum_edge_ratio": float(edge_ratio.min()),
                "maximum_edge_ratio": float(edge_ratio.max()),
                "mesh_method": "identity_zero_pose_local_triangle_area_and_edge_ratio",
            },
        })
    if not verified:
        # A local triangle test is deliberately not a veto.  Visual review on
        # ParaHome/LINGO/CIRCLE found large folds whose affected surface lies
        # partly outside the joint-centred reference patch.  Preserve one low-
        # confidence event per high-bend episode; mesh evidence only promotes
        # and ranks candidates.
        fallback = []
        for item in bend_events:
            peak = item["peak_frame"]
            local_index = int(np.argmax(Rotation.from_rotvec(context.data.poses[peak, ids]).magnitude()))
            fallback.append({
                **item,
                "confidence": "low",
                "metrics": {
                    **item["metrics"],
                    "joint_name": context.data.joint_names[ids[local_index]],
                    "bend_angle_rad": float(angle[peak]),
                    "mesh_verified": False,
                    "review_reason": "high local bend retained because joint-centred mesh ratios are not a safe veto",
                },
            })
        return result("candidate", fallback, reason="high local bend requires visual review; local mesh did not confirm", metrics={
            "mesh_candidate_frames": frames,
            "bend_event_count": len(bend_events),
            "mesh_verified_count": 0,
        })
    verified_frames = {item["peak_frame"] for item in verified}
    fallback = []
    for item in bend_events:
        peak = item["peak_frame"]
        if peak in verified_frames:
            continue
        local_index = int(np.argmax(Rotation.from_rotvec(context.data.poses[peak, ids]).magnitude()))
        fallback.append({
            **item,
            "confidence": "low",
            "metrics": {
                **item["metrics"],
                "joint_name": context.data.joint_names[ids[local_index]],
                "bend_angle_rad": float(angle[peak]),
                "mesh_verified": False,
                "review_reason": "high local bend retained because joint-centred mesh ratios are not a safe veto",
            },
        })
    combined = sorted(verified + fallback, key=lambda item: item["start_frame"])
    return result("candidate", combined, reason="high local bend retained; local 人体几何模型 mesh evidence promotes confidence", metrics={
        "mesh_candidate_frames": frames,
        "bend_event_count": len(bend_events),
        "mesh_verified_count": len(verified),
    })
