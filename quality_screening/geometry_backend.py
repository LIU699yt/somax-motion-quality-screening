'''按需调用已安装的人体几何模型。

思路：延迟导入人体几何模型，并缓存 identity layer、参考几何和候选帧顶点。
没有模型资产时，参数类检测仍能运行；几何类检测明确返回 unavailable。
'''

from __future__ import annotations

import sys
import importlib
from copy import copy
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .model import SequenceData


class GeometryBackend:
    def __init__(self, config: dict):
        self.config = config
        self._layers: OrderedDict[tuple, object] = OrderedDict()
        self._reference_data_id: int | None = None
        self._reference_geometry: tuple[np.ndarray, np.ndarray] | None = None
        self._vertex_data_id: int | None = None
        self._vertex_frames: dict[int, np.ndarray] = {}
        self.reason: str | None = None
        code_path = config.get("code_path")
        assets_path = config.get("assets_path")
        module_path = config.get("module_path")
        class_name = config.get("class_name")
        if not code_path or not assets_path or not module_path or not class_name:
            self.reason = "geometry_backend code, module, class and assets are not fully configured"
            self.GeometryLayer = None
            return
        sys.path.insert(0, str(Path(code_path).expanduser().resolve()))
        try:
            module = importlib.import_module(str(config["module_path"]))
            geometry_layer = getattr(module, str(config["class_name"]))
        except Exception as error:  # dependency errors must become report data
            self.reason = f"cannot import geometry layer: {error}"
            self.GeometryLayer = None
            return
        self.GeometryLayer = geometry_layer

    @property
    def available(self) -> bool:
        return self.GeometryLayer is not None

    def _layer(self, data: SequenceData):
        identity = data.identity_coeffs
        if identity is None:
            raise RuntimeError("identity coefficients are missing")
        gender = str(
            data.metadata.get("identity", {}).get(
                "identity_gender", self.config.get("gender", "neutral")
            )
        ).lower()
        key = (identity.tobytes(), gender, bool(self.config.get("low_lod", True)))
        if key not in self._layers:
            import torch

            model_path = self.config.get("model_path")
            if model_path:
                model_path = Path(str(model_path).format(gender=gender)).expanduser().resolve()
                if model_path.is_dir():
                    candidate = model_path / gender / "model.npz"
                    model_path = candidate if candidate.is_file() else model_path / "model.npz"
            kwargs = {"gender": gender, "num_betas": len(identity)}
            identity_model_type = self.config.get("identity_model_type")
            if model_path:
                kwargs["model_path"] = str(model_path)
            layer_kwargs = {
                "identity_model_kwargs": kwargs,
                "device": str(self.config.get("device", "cpu")),
                "mode": "warp",
                "low_lod": bool(self.config.get("low_lod", True)),
            }
            if identity_model_type:
                layer_kwargs["identity_model_type"] = identity_model_type
            layer = self.GeometryLayer(Path(self.config["assets_path"]), **layer_kwargs)
            layer.prepare_identity(
                torch.from_numpy(identity).to(str(self.config.get("device", "cpu"))).unsqueeze(0)
            )
            self._layers[key] = layer
            limit = max(1, int(self.config.get("max_cached_identities", 1)))
            while len(self._layers) > limit:
                self._layers.popitem(last=False)
        else:
            self._layers.move_to_end(key)
        return self._layers[key]

    def _pose(self, data: SequenceData, frames: list[int], *, vertices: bool) -> np.ndarray:
        if not frames:
            width = 0 if vertices else data.poses.shape[1]
            return np.empty((0, width, 3), dtype=np.float32)
        import torch

        layer = self._layer(data)
        batch = int(self.config.get("batch_size", 64))
        device = str(self.config.get("device", "cpu"))
        outputs = []
        for start in range(0, len(frames), batch):
            selected = np.asarray(frames[start : start + batch])
            with torch.inference_mode():
                result = layer.pose(
                    torch.from_numpy(data.poses[selected]).to(device),
                    transl=torch.from_numpy(data.root_translation[selected]).to(device),
                    pose2rot=True,
                    absolute_pose=False,
                    fk_only=not vertices,
                )
            key = "vertices" if vertices else "joints"
            outputs.append(result[key].detach().cpu().numpy().astype(np.float32))
        return np.concatenate(outputs, axis=0)

    def joints(self, data: SequenceData, frames: list[int]) -> np.ndarray:
        if data.joints is not None:
            return data.joints[frames]
        if not self.available:
            raise RuntimeError(self.reason or "geometry backend is unavailable")
        return self._pose(data, frames, vertices=False)

    def vertices(self, data: SequenceData, frames: list[int]) -> np.ndarray:
        if data.vertices is not None:
            return data.vertices[frames]
        if not self.available:
            raise RuntimeError(self.reason or "geometry backend is unavailable")
        if self._vertex_data_id != id(data):
            self._vertex_data_id = id(data)
            self._vertex_frames = {}
        missing = [frame for frame in frames if frame not in self._vertex_frames]
        if missing:
            values = self._pose(data, missing, vertices=True)
            self._vertex_frames.update({frame: value for frame, value in zip(missing, values)})
        return np.stack([self._vertex_frames[frame] for frame in frames])

    def faces(self, data: SequenceData) -> np.ndarray:
        if not self.available:
            raise RuntimeError(self.reason or "geometry backend is unavailable")
        faces = self._layer(data).faces
        if hasattr(faces, "detach"):
            faces = faces.detach().cpu().numpy()
        return np.asarray(faces, dtype=np.int32)

    def reference_geometry(self, data: SequenceData) -> tuple[np.ndarray, np.ndarray]:
        """返回同一 identity 的零姿态 mesh 和关节，用于衡量局部形变。"""
        if self._reference_data_id == id(data) and self._reference_geometry is not None:
            return self._reference_geometry
        reference = copy(data)
        reference.poses = np.zeros_like(data.poses[:1])
        reference.root_translation = np.zeros_like(data.root_translation[:1])
        reference.joints = None
        reference.vertices = None
        output = self.vertices(reference, [0])[0], self.joints(reference, [0])[0]
        self._reference_data_id = id(data)
        self._reference_geometry = output
        return output
