"""Articulated hand model for simulation.

The public game-facing entry points are ``HandModel`` and ``HandSnapshot``.
See ``schema/hand_snapshot.v1.json`` for the consumed data shape.
"""

from hand_model.anthropometry import SCALE_PRESETS
from hand_model.collision import Contact, find_self_contacts, volume_overlap
from hand_model.kinematics import HandSnapshot, evaluate
from hand_model.model import DOF_COUNT, DOF_NAMES, HandModel, Pose
from hand_model.snapshot import snapshot_to_dict, snapshot_to_json

__all__ = [
    "Contact",
    "DOF_COUNT",
    "DOF_NAMES",
    "HandModel",
    "HandSnapshot",
    "Pose",
    "SCALE_PRESETS",
    "evaluate",
    "find_self_contacts",
    "snapshot_to_dict",
    "snapshot_to_json",
    "volume_overlap",
]

__version__ = "0.1.0"
