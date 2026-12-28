"""Canonical hand poses used by checks and as authoring presets.

Angles are degrees in the tables and converted to radians on ``Pose``.
These are kinematic shapes for simulation, not technique instruction.
"""

from __future__ import annotations

from typing import Dict

from hand_model.math3d import rad
from hand_model.model import DOF_NAMES, Pose

# Degrees. Missing keys stay at 0 (anatomical rest: fingers extended, palm flat).
_POSES_DEG: Dict[str, Dict[str, float]] = {
    "rest": {},
    "open": {
        "index_mcp_abduction": 12.0,
        "ring_mcp_abduction": 8.0,
        "little_mcp_abduction": 14.0,
        "thumb_cmc_abduction": 40.0,
        "thumb_cmc_flexion": 5.0,
    },
    "fist": {
        "index_mcp_flexion": 80.0,
        "index_pip_flexion": 100.0,
        "index_dip_flexion": 70.0,
        "middle_mcp_flexion": 82.0,
        "middle_pip_flexion": 105.0,
        "middle_dip_flexion": 72.0,
        "ring_cmc_flexion": 8.0,
        "ring_mcp_flexion": 84.0,
        "ring_pip_flexion": 105.0,
        "ring_dip_flexion": 72.0,
        "little_cmc_flexion": 12.0,
        "little_mcp_flexion": 85.0,
        "little_pip_flexion": 100.0,
        "little_dip_flexion": 70.0,
        "thumb_cmc_flexion": 40.0,
        "thumb_cmc_abduction": 25.0,
        "thumb_mcp_flexion": 35.0,
        "thumb_ip_flexion": 40.0,
        "wrist_flexion": 10.0,
    },
    "pinch": {
        "index_mcp_flexion": 55.0,
        "index_pip_flexion": 65.0,
        "index_dip_flexion": 30.0,
        "thumb_cmc_flexion": 45.0,
        "thumb_cmc_abduction": 35.0,
        "thumb_mcp_flexion": 10.0,
        "thumb_ip_flexion": 40.0,
        "middle_mcp_flexion": 20.0,
        "ring_mcp_flexion": 25.0,
        "little_mcp_flexion": 30.0,
    },
    "point": {
        "middle_mcp_flexion": 80.0,
        "middle_pip_flexion": 100.0,
        "middle_dip_flexion": 70.0,
        "ring_mcp_flexion": 82.0,
        "ring_pip_flexion": 102.0,
        "ring_dip_flexion": 70.0,
        "little_mcp_flexion": 84.0,
        "little_pip_flexion": 98.0,
        "little_dip_flexion": 68.0,
        "thumb_cmc_flexion": 30.0,
        "thumb_cmc_abduction": 20.0,
        "thumb_mcp_flexion": 25.0,
        "thumb_ip_flexion": 15.0,
    },
    "wrist_flex": {"wrist_flexion": 60.0},
    "spread": {
        "index_mcp_abduction": 20.0,
        "middle_mcp_abduction": 8.0,
        "ring_mcp_abduction": 12.0,
        "little_mcp_abduction": 22.0,
        "little_cmc_abduction": 10.0,
        "thumb_cmc_abduction": 60.0,
        "thumb_cmc_flexion": 0.0,
    },
}


def named_pose(name: str) -> Pose:
    if name not in _POSES_DEG:
        known = ", ".join(sorted(_POSES_DEG))
        raise KeyError(f"unknown pose {name!r}; expected one of: {known}")
    pose = Pose.zeros()
    for dof, degrees in _POSES_DEG[name].items():
        if dof not in DOF_NAMES:
            raise KeyError(dof)
        pose.set(dof, rad(degrees))
    return pose


def pose_names() -> tuple[str, ...]:
    return tuple(_POSES_DEG)
