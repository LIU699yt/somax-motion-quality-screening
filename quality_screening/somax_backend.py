"""Optional adapter around the installed SOMA-X implementation.

The project deliberately imports SOMA-X lazily. Parameter-only detectors work
without the proprietary/model assets; geometry detectors report unavailable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .model import SequenceData


class SomaxBackend:
    def __init__(self, config: dict):
        self.config = config
        self._layers: dict[tuple, object] = {}
        self.reason: str | None = None
        code_path = config.get("code_path")
        assets_path = config.get("assets_path")
        if not code_path or not assets_path:
            self.reason = "somax.code_path and somax.assets_path are not configured"
            self.SOMALayer = None
            return
        sys.path.insert(0, str(Path(code_path).expanduser().resolve()))
        try:
            from soma.soma import SOMALayer  # type: ignore
        except Exception as error:  # dependency errors must become report data
            self.reason = f"cannot import SOMALayer: {error}"
            self.SOMALayer = None
            return
        self.SOMALayer = SOMALayer

    @property
    def available(self) -> bool:
        return self.SOMALayer is not None

    def _layer(self, data: SequenceData):
        identity = data.identity_coeffs
        if identity is None:
            raise RuntimeError("identity coefficients are missing")
        key = (identity.tobytes(), self.config.get("gender", "neutral"), bool(self.config.get("low_lod", True)))
        if key not in self._layers:
            kwargs = {"gender": self.config.get("gender", "neutral")}
            if self.config.get("model_path"):
                kwargs["model_path"] = self.config["model_path"]
            kwargs["num_betas"] = len(identity)
            self._layers[key] = self.SOMALayer(
                Path(self.config["assets_path"]),
                identity_model_type="smplx",
                identity_model_kwargs=kwargs,
                device=str(self.config.get("device", "cpu")),
                mode="warp",
                low_lod=bool(self.config.get("low_lod", True)),
            )
        return self._layers[key]

    def vertices(self, data: SequenceData, frames: list[int]) -> np.ndarray:
        if data.vertices is not None:
            return data.vertices[frames]
        if not self.available:
            raise RuntimeError(self.reason or "SOMA-X backend is unavailable")
        import torch
        from scipy.spatial.transform import Rotation

        layer = self._layer(data)
        rotations = Rotation.from_rotvec(data.poses[frames].reshape(-1, 3)).as_matrix()
        rotations = rotations.reshape(len(frames), data.poses.shape[1], 3, 3).astype(np.float32)
        batch = int(self.config.get("batch_size", 64))
        outputs = []
        for start in range(0, len(frames), batch):
            end = min(len(frames), start + batch)
            with torch.inference_mode():
                result = layer.pose(
                    torch.from_numpy(rotations[start:end]),
                    transl=torch.from_numpy(data.root_translation[np.asarray(frames[start:end])]),
                    pose2rot=False,
                    absolute_pose=True,
                )
            outputs.append(result["vertices"].detach().cpu().numpy().astype(np.float32))
        return np.concatenate(outputs, axis=0)
