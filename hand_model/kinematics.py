"""Forward kinematics and the evaluated hand snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

from hand_model.anthropometry import (
    FOREARM_LENGTH_M,
    HYPOTHENAR_END_M,
    HYPOTHENAR_RADIUS_M,
    HYPOTHENAR_START_M,
    PALM_CENTER_M,
    PALM_HALF_EXTENTS_M,
    THENAR_END_M,
    THENAR_RADIUS_M,
    THENAR_START_M,
    TIP_PAD_DISTAL_M,
    TIP_PAD_PALMAR_M,
    WRIST_CAPSULE_END_M,
    WRIST_CAPSULE_START_M,
    WRIST_RADIUS_M,
    scale_length,
    scale_point,
)
from hand_model.math3d import (
    Mat3,
    Mat4,
    Vec3,
    add,
    basis_from_axes,
    identity3,
    mat3_mul,
    mat3_vec,
    mat4_from_rt,
    mat4_mul,
    mat4_rotation_of,
    mat4_transform_point,
    mat4_translation_of,
    mirror_x_mat4,
    mirror_x_point,
    rotation_axis_angle,
    scale,
    vec3,
)
from hand_model.model import MEDIAPIPE_21, HandModel, JointDef, Pose


@dataclass(frozen=True)
class JointState:
    name: str
    parent: str | None
    position_m: Vec3
    rotation: Mat3
    transform: Mat4
    finger: str | None
    kind: str


@dataclass(frozen=True)
class BoneState:
    name: str
    proximal_m: Vec3
    distal_m: Vec3
    length_m: float
    finger: str | None


@dataclass(frozen=True)
class CollisionVolume:
    name: str
    kind: str  # capsule | sphere | box
    bone: str | None
    finger: str | None
    radius_m: float
    start_m: Vec3 | None = None
    end_m: Vec3 | None = None
    center_m: Vec3 | None = None
    half_extents_m: Vec3 | None = None
    axes: Mat3 | None = None


@dataclass(frozen=True)
class HandSnapshot:
    """Game-facing evaluated hand. All geometry is in the hand local frame
    unless ``world_mirrored`` is set, in which case a left hand has been
    mirrored across X for body placement."""

    schema: str
    side: str
    sex: str
    hand_length_m: float
    scale: float
    pose: Pose
    pose_vector: Tuple[float, ...]
    joints: Mapping[str, JointState]
    bones: Mapping[str, BoneState]
    collision: Tuple[CollisionVolume, ...]
    landmarks_21: Mapping[str, Vec3]
    landmarks_extended: Mapping[str, Vec3]
    world_mirrored: bool

    def joint_position(self, name: str) -> Vec3:
        return self.joints[name].position_m


def evaluate(
    model: HandModel,
    pose: Pose | None = None,
    *,
    clamp: bool = True,
    passive_limits: bool = False,
    mirror_left_to_world: bool = False,
) -> HandSnapshot:
    if pose is None:
        pose = Pose.zeros()
    used = model.clamp_pose(pose, passive=passive_limits) if clamp else pose.copy()
    joints = _forward_kinematics(model, used)
    bones = _bone_states(model, joints)
    collision = _collision_volumes(model, joints)
    landmarks_ext = {name: joints[name].position_m for name in joints}
    for finger in model.fingertip_radius_m:
        landmarks_ext[f"{finger}_pad"] = _tip_pad(model, joints, finger)
    landmarks_21 = {name: joints[name].position_m for name in MEDIAPIPE_21}

    world_mirrored = bool(mirror_left_to_world and model.side == "left")
    if world_mirrored:
        joints = {k: _mirror_joint(v) for k, v in joints.items()}
        bones = {k: _mirror_bone(v) for k, v in bones.items()}
        collision = tuple(_mirror_volume(v) for v in collision)
        landmarks_ext = {k: mirror_x_point(v) for k, v in landmarks_ext.items()}
        landmarks_21 = {k: mirror_x_point(v) for k, v in landmarks_21.items()}

    return HandSnapshot(
        schema="allhands.hand_snapshot.v1",
        side=model.side,
        sex=model.sex,
        hand_length_m=model.hand_length_m,
        scale=model.scale,
        pose=used,
        pose_vector=tuple(used.as_vector()),
        joints=joints,
        bones=bones,
        collision=collision,
        landmarks_21=landmarks_21,
        landmarks_extended=landmarks_ext,
        world_mirrored=world_mirrored,
    )


def _forward_kinematics(model: HandModel, pose: Pose) -> Dict[str, JointState]:
    dofs_by_joint: Dict[str, List] = {}
    for dof in model.dofs:
        dofs_by_joint.setdefault(dof.joint, []).append(dof)
    for items in dofs_by_joint.values():
        items.sort(key=lambda d: d.order)

    # Root frame is the wrist. Forearm pronation and wrist angles live here.
    wrist_rot = identity3()
    # Pronation about +Y, then flexion, then deviation, matching DOF order.
    for dof_name, axis in (
        ("forearm_pronation", (0.0, 1.0, 0.0)),
        ("wrist_flexion", (-1.0, 0.0, 0.0)),
        ("wrist_deviation", (0.0, 0.0, 1.0)),
    ):
        wrist_rot = mat3_mul(wrist_rot, rotation_axis_angle(axis, pose.get(dof_name)))

    wrist_tf = mat4_from_rt(wrist_rot, (0.0, 0.0, 0.0))
    forearm_origin = mat4_transform_point(
        wrist_tf, (0.0, -model.scale * FOREARM_LENGTH_M, 0.0)
    )
    # Forearm (ulna) stays unpronated in the parent body; only the hand turns.
    forearm_tf = mat4_from_rt(identity3(), forearm_origin)

    states: Dict[str, JointState] = {
        "forearm": JointState(
            "forearm",
            None,
            forearm_origin,
            identity3(),
            forearm_tf,
            None,
            "forearm",
        ),
        "wrist": JointState(
            "wrist",
            "forearm",
            (0.0, 0.0, 0.0),
            wrist_rot,
            wrist_tf,
            None,
            "wrist",
        ),
    }

    pending = [j for j in model.joints if j.name not in states]
    guard = 0
    while pending:
        guard += 1
        if guard > 64:
            raise RuntimeError("joint hierarchy failed to resolve")
        next_pending = []
        for joint in pending:
            parent = states.get(joint.parent) if joint.parent else None
            if joint.parent is not None and parent is None:
                next_pending.append(joint)
                continue
            states[joint.name] = _eval_joint(joint, parent, dofs_by_joint, pose)
        pending = next_pending
    return states


def _eval_joint(
    joint: JointDef,
    parent: JointState | None,
    dofs_by_joint: Mapping[str, List],
    pose: Pose,
) -> JointState:
    rest_rot = identity3()
    if joint.kind == "cmc":
        rest_rot = basis_from_axes((1.0, 0.0, 0.0), joint.rest_direction)
    local_rot = rest_rot
    parent_pre = identity3()
    for dof in dofs_by_joint.get(joint.name, ()):
        rotation = rotation_axis_angle(dof.axis_local, pose.get(dof.name))
        if dof.axis_space == "parent":
            parent_pre = mat3_mul(rotation, parent_pre)
        else:
            local_rot = mat3_mul(local_rot, rotation)
    local_rot = mat3_mul(parent_pre, local_rot)
    local_tf = mat4_from_rt(local_rot, joint.rest_translation_m)
    world_tf = local_tf if parent is None else mat4_mul(parent.transform, local_tf)
    return JointState(
        name=joint.name,
        parent=joint.parent,
        position_m=mat4_translation_of(world_tf),
        rotation=mat4_rotation_of(world_tf),
        transform=world_tf,
        finger=joint.finger,
        kind=joint.kind,
    )


def _bone_states(model: HandModel, joints: Mapping[str, JointState]) -> Dict[str, BoneState]:
    out: Dict[str, BoneState] = {}
    for bone in model.bones:
        prox = joints[bone.proximal_joint].position_m
        dist = joints[bone.distal_joint].position_m
        out[bone.name] = BoneState(
            name=bone.name,
            proximal_m=prox,
            distal_m=dist,
            length_m=bone.length_m,
            finger=bone.finger,
        )
    return out


def _tip_pad(model: HandModel, joints: Mapping[str, JointState], finger: str) -> Vec3:
    tip = joints[f"{finger}_tip"]
    distal_offset = scale_length(TIP_PAD_DISTAL_M, model.hand_length_m)
    palmar_offset = scale_length(TIP_PAD_PALMAR_M, model.hand_length_m)
    # Local +Y distal, local -Z palmar.
    offset = mat3_vec(tip.rotation, vec3(0.0, distal_offset, -palmar_offset))
    return add(tip.position_m, offset)


def _collision_volumes(
    model: HandModel, joints: Mapping[str, JointState]
) -> Tuple[CollisionVolume, ...]:
    volumes: List[CollisionVolume] = []
    hl = model.hand_length_m
    bf = model.breadth_factor

    wrist_tf = joints["wrist"].transform
    volumes.append(
        CollisionVolume(
            name="wrist",
            kind="capsule",
            bone="forearm",
            finger=None,
            radius_m=scale_length(WRIST_RADIUS_M, hl) * bf,
            start_m=mat4_transform_point(
                wrist_tf, scale_point(WRIST_CAPSULE_START_M, hl, bf)
            ),
            end_m=mat4_transform_point(wrist_tf, scale_point(WRIST_CAPSULE_END_M, hl, bf)),
        )
    )
    volumes.append(
        CollisionVolume(
            name="forearm",
            kind="capsule",
            bone="forearm",
            finger=None,
            radius_m=scale_length(0.0320, hl) * bf,
            start_m=joints["forearm"].position_m,
            end_m=joints["wrist"].position_m,
        )
    )

    palm_center = mat4_transform_point(wrist_tf, scale_point(PALM_CENTER_M, hl, bf))
    palm_half = (
        scale_length(PALM_HALF_EXTENTS_M[0], hl) * bf,
        scale_length(PALM_HALF_EXTENTS_M[1], hl),
        scale_length(PALM_HALF_EXTENTS_M[2], hl),
    )
    volumes.append(
        CollisionVolume(
            name="palm",
            kind="box",
            bone=None,
            finger=None,
            radius_m=0.0,
            center_m=palm_center,
            half_extents_m=palm_half,
            axes=joints["wrist"].rotation,
        )
    )
    volumes.append(
        CollisionVolume(
            name="thenar",
            kind="capsule",
            bone=None,
            finger="thumb",
            radius_m=scale_length(THENAR_RADIUS_M, hl) * bf,
            start_m=mat4_transform_point(wrist_tf, scale_point(THENAR_START_M, hl, bf)),
            end_m=mat4_transform_point(wrist_tf, scale_point(THENAR_END_M, hl, bf)),
        )
    )
    volumes.append(
        CollisionVolume(
            name="hypothenar",
            kind="capsule",
            bone=None,
            finger="little",
            radius_m=scale_length(HYPOTHENAR_RADIUS_M, hl) * bf,
            start_m=mat4_transform_point(
                wrist_tf, scale_point(HYPOTHENAR_START_M, hl, bf)
            ),
            end_m=mat4_transform_point(wrist_tf, scale_point(HYPOTHENAR_END_M, hl, bf)),
        )
    )

    for bone in model.bones:
        if bone.name == "forearm":
            continue
        prox = joints[bone.proximal_joint].position_m
        dist = joints[bone.distal_joint].position_m
        volumes.append(
            CollisionVolume(
                name=bone.name,
                kind="capsule",
                bone=bone.name,
                finger=bone.finger,
                radius_m=bone.pad_radius_m,
                start_m=prox,
                end_m=dist,
            )
        )

    for finger, radius in model.fingertip_radius_m.items():
        volumes.append(
            CollisionVolume(
                name=f"{finger}_tip",
                kind="sphere",
                bone=f"{finger}_distal",
                finger=finger,
                radius_m=radius,
                center_m=_tip_pad(model, joints, finger),
            )
        )
    return tuple(volumes)


def _mirror_joint(joint: JointState) -> JointState:
    tf = mirror_x_mat4(joint.transform)
    return JointState(
        name=joint.name,
        parent=joint.parent,
        position_m=mirror_x_point(joint.position_m),
        rotation=mat4_rotation_of(tf),
        transform=tf,
        finger=joint.finger,
        kind=joint.kind,
    )


def _mirror_bone(bone: BoneState) -> BoneState:
    return BoneState(
        name=bone.name,
        proximal_m=mirror_x_point(bone.proximal_m),
        distal_m=mirror_x_point(bone.distal_m),
        length_m=bone.length_m,
        finger=bone.finger,
    )


def _mirror_volume(volume: CollisionVolume) -> CollisionVolume:
    axes = None
    if volume.axes is not None:
        axes = mat4_rotation_of(mirror_x_mat4(mat4_from_rt(volume.axes, (0.0, 0.0, 0.0))))
    return CollisionVolume(
        name=volume.name,
        kind=volume.kind,
        bone=volume.bone,
        finger=volume.finger,
        radius_m=volume.radius_m,
        start_m=None if volume.start_m is None else mirror_x_point(volume.start_m),
        end_m=None if volume.end_m is None else mirror_x_point(volume.end_m),
        center_m=None if volume.center_m is None else mirror_x_point(volume.center_m),
        half_extents_m=volume.half_extents_m,
        axes=axes,
    )
