from __future__ import annotations

import copy
import importlib

from ..events import CANDIDATE_PARAMETERS


DETECTORS = {
    "large_distortion": "detect_large_distortion",
    "self_penetration": "detect_self_penetration",
    "skin_fold_bulge": "detect_skin_fold_bulge",
    "body_jitter": "detect_body_jitter",
    "foot_slide": "detect_foot_slide",
    "float": "detect_float",
    "ground_penetration": "detect_ground_penetration",
    "human_object_penetration": "detect_human_object_penetration",
    "object_jitter": "detect_object_jitter",
    "object_trajectory": "detect_object_trajectory",
}


def detector_parameters(dataset: str = "default") -> dict:
    """读取各功能脚本内的参数，并应用脚本内的数据集专用参数。"""
    parameters = {"candidate": copy.deepcopy(CANDIDATE_PARAMETERS)}
    for name, module_name in DETECTORS.items():
        module = importlib.import_module(f"{__name__}.{module_name}")
        values = copy.deepcopy(module.PARAMETERS)
        values.update(copy.deepcopy(getattr(module, "DATASET_PARAMETERS", {}).get(dataset, {})))
        parameters[name] = values
    return parameters
