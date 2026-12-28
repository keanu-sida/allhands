"""Serialize a ``HandSnapshot`` into the game-facing JSON shape."""

from __future__ import annotations

import json
from typing import Any, Dict

from hand_model.kinematics import CollisionVolume, HandSnapshot
from hand_model.math3d import flatten_mat4
from hand_model.model import DOF_NAMES, MEDIAPIPE_21


def snapshot_to_dict(snapshot: HandSnapshot) -> Dict[str, Any]:
    return {
        "schema": snapshot.schema,
        "units": {"length": "m", "angle": "rad"},
        "side": snapshot.side,
        "sex": snapshot.sex,
        "hand_length_m": snapshot.hand_length_m,
        "scale": snapshot.scale,
        "world_mirrored": snapshot.world_mirrored,
        "frame": {
            "origin": "radiocarpal_centre",
            "x": "radial_right_hand_local",
            "y": "distal_along_third_metacarpal",
            "z": "dorsal",
            "handedness": "right",
        },
        "dof_names": list(DOF_NAMES),
        "pose": {name: snapshot.pose.get(name) for name in DOF_NAMES},
        "pose_vector": list(snapshot.pose_vector),
        "joints": {
            name: {
                "parent": joint.parent,
                "kind": joint.kind,
                "finger": joint.finger,
                "position_m": list(joint.position_m),
                "transform_4x4_row_major": flatten_mat4(joint.transform),
            }
            for name, joint in snapshot.joints.items()
        },
        "bones": {
            name: {
                "proximal_m": list(bone.proximal_m),
                "distal_m": list(bone.distal_m),
                "length_m": bone.length_m,
                "finger": bone.finger,
            }
            for name, bone in snapshot.bones.items()
        },
        "collision": [_volume_dict(v) for v in snapshot.collision],
        "landmarks_21": {
            "order": list(MEDIAPIPE_21),
            "points_m": {name: list(snapshot.landmarks_21[name]) for name in MEDIAPIPE_21},
        },
        "landmarks_extended": {
            name: list(point) for name, point in snapshot.landmarks_extended.items()
        },
    }


def snapshot_to_json(snapshot: HandSnapshot, indent: int = 2) -> str:
    return json.dumps(snapshot_to_dict(snapshot), indent=indent)


def _volume_dict(volume: CollisionVolume) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "name": volume.name,
        "kind": volume.kind,
        "bone": volume.bone,
        "finger": volume.finger,
        "radius_m": volume.radius_m,
    }
    if volume.start_m is not None:
        data["start_m"] = list(volume.start_m)
    if volume.end_m is not None:
        data["end_m"] = list(volume.end_m)
    if volume.center_m is not None:
        data["center_m"] = list(volume.center_m)
    if volume.half_extents_m is not None:
        data["half_extents_m"] = list(volume.half_extents_m)
    if volume.axes is not None:
        data["axes_row_major"] = [list(row) for row in volume.axes]
    return data
