"""Joint hierarchy, degrees of freedom, and pose for the hand model.

Coordinate frame (right hand, rest):
- origin: radiocarpal joint centre
- +Y: distal, along the third metacarpal
- +X: radial (thumb side)
- +Z: dorsal (back of the hand)

A left hand is stored in the same local frame and mirrored across X only
when a world/body placement is requested.

DOF order is stable and is the pose vector the rest of the game should use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from hand_model.anthropometry import (
    ABDUCTION_FLEXION_COUPLING,
    FINGER_SPECS,
    FOREARM_LENGTH_M,
    LIMITS_DEG,
    MCP_DORSAL_OFFSET_M,
    REFERENCE_HAND_LENGTH_M,
    SCALE_PRESETS,
    SEX_BREADTH_FACTOR,
    FingerSpec,
    scale_length,
    scale_point,
)
from hand_model.math3d import Vec3, clamp, normalize, rad, vec3
import math

# Positive-axis conventions, documented here so consumers do not guess.
# forearm_pronation: + pronation (palm toward the body / ulnar rotation of the radius)
# wrist_flexion: + palmar flexion, - extension
# wrist_deviation: + ulnar deviation, - radial deviation
# *_flexion: + flexion
# *_abduction: + abduction (spread); thumb + palmar abduction
# little/ring CMC: + flexion / + abduction as named

DOF_NAMES: Tuple[str, ...] = (
    "forearm_pronation",
    "wrist_flexion",
    "wrist_deviation",
    "index_mcp_flexion",
    "index_mcp_abduction",
    "index_pip_flexion",
    "index_dip_flexion",
    "middle_mcp_flexion",
    "middle_mcp_abduction",
    "middle_pip_flexion",
    "middle_dip_flexion",
    "ring_cmc_flexion",
    "ring_mcp_flexion",
    "ring_mcp_abduction",
    "ring_pip_flexion",
    "ring_dip_flexion",
    "little_cmc_flexion",
    "little_cmc_abduction",
    "little_mcp_flexion",
    "little_mcp_abduction",
    "little_pip_flexion",
    "little_dip_flexion",
    "thumb_cmc_flexion",
    "thumb_cmc_abduction",
    "thumb_mcp_flexion",
    "thumb_mcp_abduction",
    "thumb_ip_flexion",
)

DOF_COUNT = len(DOF_NAMES)
DOF_INDEX = {name: i for i, name in enumerate(DOF_NAMES)}

# MediaPipe Hands 21-landmark order, mapped onto this skeleton.
MEDIAPIPE_21: Tuple[str, ...] = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "little_mcp",
    "little_pip",
    "little_dip",
    "little_tip",
)


@dataclass(frozen=True)
class JointDef:
    name: str
    parent: str | None
    rest_translation_m: Vec3
    rest_direction: Vec3
    kind: str
    finger: str | None = None


@dataclass(frozen=True)
class BoneDef:
    name: str
    proximal_joint: str
    distal_joint: str
    length_m: float
    radius_m: float
    pad_radius_m: float
    finger: str | None


@dataclass(frozen=True)
class DofDef:
    name: str
    joint: str
    axis_local: Vec3
    order: int
    active_min: float
    active_max: float
    passive_min: float
    passive_max: float
    unit: str = "rad"
    axis_space: str = "local"


@dataclass
class Pose:
    """Named or vector pose. Angles are radians."""

    values: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def zeros(cls) -> "Pose":
        return cls({name: 0.0 for name in DOF_NAMES})

    @classmethod
    def from_vector(cls, vector: Sequence[float]) -> "Pose":
        if len(vector) != DOF_COUNT:
            raise ValueError(f"pose vector must have {DOF_COUNT} entries")
        return cls({name: float(vector[i]) for i, name in enumerate(DOF_NAMES)})

    @classmethod
    def named(cls, name: str) -> "Pose":
        from hand_model.poses import named_pose

        return named_pose(name)

    def copy(self) -> "Pose":
        return Pose(dict(self.values))

    def get(self, name: str) -> float:
        return float(self.values.get(name, 0.0))

    def set(self, name: str, value: float) -> None:
        if name not in DOF_INDEX:
            raise KeyError(name)
        self.values[name] = float(value)

    def as_vector(self) -> List[float]:
        return [self.get(name) for name in DOF_NAMES]

    def as_degrees(self) -> Dict[str, float]:
        return {name: math.degrees(self.get(name)) for name in DOF_NAMES}


@dataclass(frozen=True)
class HandModel:
    """Scaled, sided articulated hand ready for forward kinematics."""

    side: str
    sex: str
    hand_length_m: float
    breadth_factor: float
    scale: float
    joints: Tuple[JointDef, ...]
    bones: Tuple[BoneDef, ...]
    dofs: Tuple[DofDef, ...]
    joint_by_name: Mapping[str, JointDef]
    bone_by_name: Mapping[str, BoneDef]
    fingertip_radius_m: Mapping[str, float]

    @classmethod
    def adult(
        cls,
        side: str = "right",
        sex: str = "male",
        hand_length_m: float | None = None,
        percentile_preset: str | None = None,
    ) -> "HandModel":
        if side not in ("right", "left"):
            raise ValueError("side must be 'right' or 'left'")
        if sex not in SEX_BREADTH_FACTOR:
            raise ValueError("sex must be male, female, or neutral")
        if percentile_preset is not None:
            preset = SCALE_PRESETS[percentile_preset]
            hand_length_m = float(preset["hand_length_m"])
            sex = str(preset["sex"])
        if hand_length_m is None:
            hand_length_m = float(
                SCALE_PRESETS["adult_female_p50" if sex == "female" else "adult_male_p50"][
                    "hand_length_m"
                ]
            )
        if hand_length_m <= 0.05 or hand_length_m >= 0.30:
            raise ValueError("hand_length_m is outside a plausible adult range")
        breadth = SEX_BREADTH_FACTOR[sex]
        scale_factor = hand_length_m / REFERENCE_HAND_LENGTH_M
        joints, bones, tips = _build_skeleton(hand_length_m, breadth)
        dofs = _build_dofs()
        return cls(
            side=side,
            sex=sex,
            hand_length_m=hand_length_m,
            breadth_factor=breadth,
            scale=scale_factor,
            joints=tuple(joints),
            bones=tuple(bones),
            dofs=tuple(dofs),
            joint_by_name={j.name: j for j in joints},
            bone_by_name={b.name: b for b in bones},
            fingertip_radius_m=tips,
        )

    def clamp_pose(
        self, pose: Pose, passive: bool = False, couple: bool = True
    ) -> Pose:
        """Clamp to joint limits. Optionally apply flexion-abduction coupling."""
        out = Pose.zeros()
        limits = {d.name: d for d in self.dofs}
        for name in DOF_NAMES:
            dof = limits[name]
            lo = dof.passive_min if passive else dof.active_min
            hi = dof.passive_max if passive else dof.active_max
            out.set(name, clamp(pose.get(name), lo, hi))
        if couple:
            _apply_abduction_coupling(out, limits, passive=passive)
        return out

    def children_of(self, joint_name: str) -> Tuple[JointDef, ...]:
        return tuple(j for j in self.joints if j.parent == joint_name)


def _limit_rad(name: str) -> Tuple[float, float, float, float]:
    lim = LIMITS_DEG[name]
    return (
        rad(lim.active[0]),
        rad(lim.active[1]),
        rad(lim.passive[0]),
        rad(lim.passive[1]),
    )


def _dof(
    name: str, joint: str, axis: Vec3, order: int, axis_space: str = "local"
) -> DofDef:
    a0, a1, p0, p1 = _limit_rad(name)
    return DofDef(
        name=name,
        joint=joint,
        axis_local=axis,
        order=order,
        active_min=a0,
        active_max=a1,
        passive_min=p0,
        passive_max=p1,
        axis_space=axis_space,
    )


def _build_dofs() -> List[DofDef]:
    # Axes are in the joint rest frame. Flexion of the long fingers is about
    # local +X so that a positive angle carries +Y toward palmar -Z.
    # Abduction axes are signed per finger so that + always means spread.
    dofs = [
        _dof("forearm_pronation", "forearm", vec3(0.0, 1.0, 0.0), 0),
        _dof("wrist_flexion", "wrist", vec3(-1.0, 0.0, 0.0), 0),
        _dof("wrist_deviation", "wrist", vec3(0.0, 0.0, 1.0), 1),
        _dof("index_mcp_flexion", "index_mcp", vec3(-1.0, 0.0, 0.0), 1),
        _dof("index_mcp_abduction", "index_mcp", vec3(0.0, 0.0, -1.0), 0),
        _dof("index_pip_flexion", "index_pip", vec3(-1.0, 0.0, 0.0), 0),
        _dof("index_dip_flexion", "index_dip", vec3(-1.0, 0.0, 0.0), 0),
        _dof("middle_mcp_flexion", "middle_mcp", vec3(-1.0, 0.0, 0.0), 1),
        _dof("middle_mcp_abduction", "middle_mcp", vec3(0.0, 0.0, -1.0), 0),
        _dof("middle_pip_flexion", "middle_pip", vec3(-1.0, 0.0, 0.0), 0),
        _dof("middle_dip_flexion", "middle_dip", vec3(-1.0, 0.0, 0.0), 0),
        _dof("ring_cmc_flexion", "ring_cmc", vec3(-1.0, 0.0, 0.0), 0),
        _dof("ring_mcp_flexion", "ring_mcp", vec3(-1.0, 0.0, 0.0), 1),
        _dof("ring_mcp_abduction", "ring_mcp", vec3(0.0, 0.0, 1.0), 0),
        _dof("ring_pip_flexion", "ring_pip", vec3(-1.0, 0.0, 0.0), 0),
        _dof("ring_dip_flexion", "ring_dip", vec3(-1.0, 0.0, 0.0), 0),
        _dof("little_cmc_flexion", "little_cmc", vec3(-1.0, 0.0, 0.0), 1),
        _dof("little_cmc_abduction", "little_cmc", vec3(0.0, 0.0, 1.0), 0),
        _dof("little_mcp_flexion", "little_mcp", vec3(-1.0, 0.0, 0.0), 1),
        _dof("little_mcp_abduction", "little_mcp", vec3(0.0, 0.0, 1.0), 0),
        _dof("little_pip_flexion", "little_pip", vec3(-1.0, 0.0, 0.0), 0),
        _dof("little_dip_flexion", "little_dip", vec3(-1.0, 0.0, 0.0), 0),
        # Thumb CMC is a saddle. Axes are in the wrist frame so flexion
        # opposes the thumb across the palm and abduction lifts it palmarly.
        _dof(
            "thumb_cmc_flexion",
            "thumb_cmc",
            normalize(vec3(0.551, -0.15, 0.821)),
            1,
            "parent",
        ),
        _dof(
            "thumb_cmc_abduction",
            "thumb_cmc",
            normalize(vec3(0.216, 0.97, 0.108)),
            0,
            "parent",
        ),
        _dof("thumb_mcp_flexion", "thumb_mcp", vec3(-1.0, 0.0, 0.0), 1),
        _dof("thumb_mcp_abduction", "thumb_mcp", vec3(0.0, 0.0, -1.0), 0),
        _dof("thumb_ip_flexion", "thumb_ip", vec3(-1.0, 0.0, 0.0), 0),
    ]
    names = tuple(d.name for d in dofs)
    if names != DOF_NAMES:
        raise RuntimeError("DOF table drifted from DOF_NAMES")
    return dofs


def _scaled_bone(seg, prox: str, dist: str, hand_length_m: float, breadth: float, finger: str) -> BoneDef:
    return BoneDef(
        name=seg.name,
        proximal_joint=prox,
        distal_joint=dist,
        length_m=scale_length(seg.length_m, hand_length_m),
        radius_m=scale_length(seg.radius_m, hand_length_m) * breadth,
        pad_radius_m=scale_length(seg.pad_radius_m, hand_length_m) * breadth,
        finger=finger,
    )


def _finger_chain(
    spec: FingerSpec, hand_length_m: float, breadth: float
) -> Tuple[List[JointDef], List[BoneDef], float]:
    """Build one digit. Rest translations are in the parent joint's rest frame,
    whose +Y axis already follows the digit."""
    finger = spec.name
    direction = normalize(spec.metacarpal_dir)
    base = scale_point(spec.base_m, hand_length_m, breadth)
    mc_len = scale_length(spec.metacarpal.length_m, hand_length_m)
    dorsal = scale_length(MCP_DORSAL_OFFSET_M, hand_length_m)

    cmc = f"{finger}_cmc"
    mcp = f"{finger}_mcp"
    tip = f"{finger}_tip"
    joints: List[JointDef] = [
        JointDef(cmc, "wrist", base, direction, "cmc", finger),
        JointDef(mcp, cmc, vec3(0.0, mc_len, dorsal), direction, "mcp", finger),
    ]
    bones: List[BoneDef] = [
        _scaled_bone(spec.metacarpal, cmc, mcp, hand_length_m, breadth, finger)
    ]

    if finger == "thumb":
        ip = "thumb_ip"
        prox_len = scale_length(spec.proximal.length_m, hand_length_m)
        dist_len = scale_length(spec.distal.length_m, hand_length_m)
        joints.extend(
            [
                JointDef(ip, mcp, vec3(0.0, prox_len, 0.0), direction, "ip", finger),
                JointDef(tip, ip, vec3(0.0, dist_len, 0.0), direction, "tip", finger),
            ]
        )
        bones.extend(
            [
                _scaled_bone(spec.proximal, mcp, ip, hand_length_m, breadth, finger),
                _scaled_bone(spec.distal, ip, tip, hand_length_m, breadth, finger),
            ]
        )
    else:
        assert spec.middle is not None
        pip = f"{finger}_pip"
        dip = f"{finger}_dip"
        prox_len = scale_length(spec.proximal.length_m, hand_length_m)
        mid_len = scale_length(spec.middle.length_m, hand_length_m)
        dist_len = scale_length(spec.distal.length_m, hand_length_m)
        joints.extend(
            [
                JointDef(pip, mcp, vec3(0.0, prox_len, 0.0), direction, "pip", finger),
                JointDef(dip, pip, vec3(0.0, mid_len, 0.0), direction, "dip", finger),
                JointDef(tip, dip, vec3(0.0, dist_len, 0.0), direction, "tip", finger),
            ]
        )
        bones.extend(
            [
                _scaled_bone(spec.proximal, mcp, pip, hand_length_m, breadth, finger),
                _scaled_bone(spec.middle, pip, dip, hand_length_m, breadth, finger),
                _scaled_bone(spec.distal, dip, tip, hand_length_m, breadth, finger),
            ]
        )

    tip_r = scale_length(spec.distal.pad_radius_m, hand_length_m) * breadth
    return joints, bones, tip_r


def _build_skeleton(
    hand_length_m: float, breadth: float
) -> Tuple[List[JointDef], List[BoneDef], Dict[str, float]]:
    s = hand_length_m / REFERENCE_HAND_LENGTH_M
    joints: List[JointDef] = [
        JointDef(
            "forearm",
            None,
            vec3(0.0, -FOREARM_LENGTH_M * s, 0.0),
            vec3(0.0, 1.0, 0.0),
            "forearm",
        ),
        JointDef("wrist", "forearm", vec3(0.0, FOREARM_LENGTH_M * s, 0.0), vec3(0.0, 1.0, 0.0), "wrist"),
    ]
    bones: List[BoneDef] = [
        BoneDef(
            "forearm",
            "forearm",
            "wrist",
            FOREARM_LENGTH_M * s,
            scale_length(0.0320, hand_length_m) * breadth,
            scale_length(0.0340, hand_length_m) * breadth,
            None,
        )
    ]
    tips: Dict[str, float] = {}
    for finger_name in ("thumb", "index", "middle", "ring", "little"):
        fj, fb, tip_r = _finger_chain(FINGER_SPECS[finger_name], hand_length_m, breadth)
        joints.extend(fj)
        bones.extend(fb)
        tips[finger_name] = tip_r
    return joints, bones, tips


def _apply_abduction_coupling(
    pose: Pose, limits: Mapping[str, DofDef], passive: bool
) -> None:
    pairs = [
        ("index_mcp_flexion", "index_mcp_abduction", 90.0),
        ("middle_mcp_flexion", "middle_mcp_abduction", 90.0),
        ("ring_mcp_flexion", "ring_mcp_abduction", 90.0),
        ("little_mcp_flexion", "little_mcp_abduction", 90.0),
        ("thumb_mcp_flexion", "thumb_mcp_abduction", 55.0),
    ]
    for flex_name, abd_name, flex_max_deg in pairs:
        flex = pose.get(flex_name)
        flex_max = rad(flex_max_deg)
        t = 0.0 if flex_max <= 0 else clamp(flex / flex_max, 0.0, 1.0)
        remain = 1.0 - (1.0 - ABDUCTION_FLEXION_COUPLING) * t
        dof = limits[abd_name]
        lo = (dof.passive_min if passive else dof.active_min) * remain
        hi = (dof.passive_max if passive else dof.active_max) * remain
        pose.set(abd_name, clamp(pose.get(abd_name), lo, hi))


def iter_joint_names(model: HandModel) -> Iterable[str]:
    return (j.name for j in model.joints)
