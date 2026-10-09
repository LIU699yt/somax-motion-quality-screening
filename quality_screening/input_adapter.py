'''读取 人体几何模型 序列和物体数据。

思路：兼容常见 NPZ 字段名；有歧义时使用 config.yml 的 input.fields。
只负责读取和形状标准化，不在这里执行任何质量判断。
'''

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .model import ObjectMotion, SequenceData


ALIASES = {
    "poses": ("poses", "pose", "rotvec", "motion"),
    "root_translation": ("root_translation", "transl", "translation", "trans"),
    "identity_coeffs": ("identity_coeffs", "betas", "shape"),
    "joint_names": ("joint_names", "joints_name", "names"),
    "joints": ("joints", "joint_positions"),
    "vertices": ("vertices", "verts"),
}


def _field(npz: Any, name: str, configured: str | None) -> np.ndarray | None:
    if configured:
        if configured not in npz:
            raise ValueError(f"configured field {name}={configured!r} is missing")
        return np.asarray(npz[configured])
    for alias in ALIASES[name]:
        if alias in npz:
            return np.asarray(npz[alias])
    return None


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _normalize_poses(values: np.ndarray) -> np.ndarray:
    poses = np.asarray(values, dtype=np.float32)
    if poses.ndim == 2 and poses.shape[1] % 3 == 0:
        poses = poses.reshape(len(poses), -1, 3)
    if poses.ndim != 3 or poses.shape[-1] != 3:
        raise ValueError(f"poses must have shape (T,J,3) or (T,J*3), got {poses.shape}")
    return poses


def _normalize_translation(values: np.ndarray | None, frames: int) -> np.ndarray:
    if values is None:
        return np.zeros((frames, 3), dtype=np.float32)
    translation = np.asarray(values, dtype=np.float32)
    if translation.shape != (frames, 3):
        raise ValueError(f"root translation must have shape {(frames, 3)}, got {translation.shape}")
    return translation


def _object_mesh_path(sequence_path: Path, object_id: str, part_id: str) -> Path | None:
    """Resolve the unified dataset object layout without assuming sequence depth."""
    for parent in sequence_path.parents:
        candidate = parent / "objects" / object_id / "parts" / f"{part_id}.obj"
        if candidate.is_file():
            return candidate.resolve()
    return None


def _load_objects(sequence_path: Path, frames: int, metadata: dict) -> ObjectMotion | None:
    candidates = []
    configured = metadata.get("object_motion_file")
    if configured:
        candidates.append(sequence_path.parent / configured)
    candidates.append(sequence_path.parent / "objects.npz")
    object_path = next((path for path in candidates if path.exists() and path != sequence_path), None)
    if object_path is None:
        return None
    with np.load(object_path, allow_pickle=False) as npz:
        if "rotation" not in npz or "translation" not in npz:
            return None
        rotation = np.asarray(npz["rotation"], dtype=np.float32)
        translation = np.asarray(npz["translation"], dtype=np.float32)
    if rotation.ndim == 3 and rotation.shape[1:] == (3, 3):
        rotation = rotation[:, None]
    if translation.ndim == 2 and translation.shape[1:] == (3,):
        translation = translation[:, None]
    if rotation.ndim != 4 or rotation.shape[-2:] != (3, 3):
        raise ValueError(f"object rotation must have shape (T,O,3,3), got {rotation.shape}")
    if translation.ndim != 3 or translation.shape[-1] != 3:
        raise ValueError(f"object translation must have shape (T,O,3), got {translation.shape}")
    if len(rotation) != frames or len(translation) != frames:
        raise ValueError("object and human frame counts differ")
    if rotation.shape[1] != translation.shape[1]:
        raise ValueError("object rotation and translation counts differ")
    parts = []
    for source in metadata.get("object_parts", []):
        part = dict(source)
        mesh_path = _object_mesh_path(sequence_path, str(part.get("object_id")), str(part.get("part_id")))
        if mesh_path is not None:
            part["mesh_path"] = str(mesh_path)
        parts.append(part)
    return ObjectMotion(rotation, translation, parts)


def load_sequence(path: Path, root: Path, input_config: dict) -> SequenceData:
    fields = input_config.get("fields", {})
    metadata = _load_json(path.parent / "meta.json")
    warnings: list[str] = []
    with np.load(path, allow_pickle=True) as npz:
        raw_poses = _field(npz, "poses", fields.get("poses"))
        if raw_poses is None:
            raise ValueError("no 人体几何模型 pose field found")
        poses = _normalize_poses(raw_poses)
        translation = _normalize_translation(
            _field(npz, "root_translation", fields.get("root_translation")), len(poses)
        )
        identity = _field(npz, "identity_coeffs", fields.get("identity_coeffs"))
        names = _field(npz, "joint_names", fields.get("joint_names"))
        joints = _field(npz, "joints", fields.get("joints"))
        vertices = _field(npz, "vertices", fields.get("vertices"))

    if not np.isfinite(poses).all() or not np.isfinite(translation).all():
        raise ValueError("poses or root translation contain NaN/Inf")
    if not len(poses):
        raise ValueError("sequence has zero frames")
    if identity is None:
        warnings.append("identity coefficients are missing; geometry backend may be unavailable")
    fps = float(metadata.get("fps", input_config.get("fps", 30)))
    if fps <= 0:
        raise ValueError("fps must be positive")
    if names is None:
        joint_names = [f"joint_{i:03d}" for i in range(poses.shape[1])]
        warnings.append("joint names are missing; semantic joint detectors use index fallbacks")
    else:
        joint_names = [str(x) for x in names.tolist()]
    if joints is not None and np.asarray(joints).shape[:2] != poses.shape[:2]:
        warnings.append("precomputed joints shape does not match poses and was ignored")
        joints = None
    if vertices is not None and len(vertices) != len(poses):
        warnings.append("precomputed vertices frame count does not match poses and was ignored")
        vertices = None
    objects = _load_objects(path, len(poses), metadata)
    sequence_id = str(
        metadata.get("sequence_id", str(path.relative_to(root).with_suffix("")).replace("\\", "/"))
    )
    return SequenceData(
        sequence_id=sequence_id,
        source_path=path,
        poses=poses,
        root_translation=translation,
        identity_coeffs=None if identity is None else np.asarray(identity, dtype=np.float32).reshape(-1),
        fps=fps,
        joint_names=joint_names,
        joints=None if joints is None else np.asarray(joints, dtype=np.float32),
        vertices=None if vertices is None else np.asarray(vertices, dtype=np.float32),
        objects=objects,
        metadata=metadata,
        warnings=warnings,
    )


def discover_sequences(input_config: dict) -> list[Path]:
    root = Path(input_config["root"]).expanduser().resolve()
    excluded = set(input_config.get("exclude_names", []))
    return sorted(path for path in root.glob(input_config.get("pattern", "**/*.npz")) if path.name not in excluded)
