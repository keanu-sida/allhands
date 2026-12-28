"""Contact queries against hand collision volumes.

Adjacent segments of the same digit are ignored. Palm, thenar, and
hypothenar volumes participate in fingertip and opposing-digit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from hand_model.kinematics import CollisionVolume, HandSnapshot
from hand_model.math3d import (
    Vec3,
    add,
    closest_points_on_segments,
    distance,
    point_in_obb,
    scale,
    sub,
)


@dataclass(frozen=True)
class Contact:
    a: str
    b: str
    point_a: Vec3
    point_b: Vec3
    penetration_m: float
    normal: Vec3


_IGNORE_PAIRS = {
    frozenset({"wrist", "forearm"}),
    frozenset({"wrist", "palm"}),
    frozenset({"wrist", "thenar"}),
    frozenset({"wrist", "hypothenar"}),
    frozenset({"palm", "thenar"}),
    frozenset({"palm", "hypothenar"}),
    frozenset({"palm", "forearm"}),
    frozenset({"thenar", "thumb_metacarpal"}),
    frozenset({"hypothenar", "little_metacarpal"}),
    frozenset({"thenar", "hypothenar"}),
    frozenset({"forearm", "thenar"}),
    frozenset({"forearm", "hypothenar"}),
    frozenset({"forearm", "palm"}),
}


def find_self_contacts(
    snapshot: HandSnapshot, slop_m: float = 0.0005
) -> Tuple[Contact, ...]:
    volumes = snapshot.collision
    contacts: List[Contact] = []
    for i, a in enumerate(volumes):
        for b in volumes[i + 1 :]:
            if _should_ignore(a, b):
                continue
            hit = volume_overlap(a, b, slop_m=slop_m)
            if hit is not None:
                contacts.append(hit)
    return tuple(contacts)


def find_snapshot_contacts(
    a: HandSnapshot, b: HandSnapshot, slop_m: float = 0.0005
) -> Tuple[Contact, ...]:
    contacts: List[Contact] = []
    for va in a.collision:
        for vb in b.collision:
            hit = volume_overlap(va, vb, slop_m=slop_m)
            if hit is not None:
                contacts.append(hit)
    return tuple(contacts)


def volume_overlap(
    a: CollisionVolume, b: CollisionVolume, slop_m: float = 0.0
) -> Contact | None:
    if a.kind == "sphere" and b.kind == "sphere":
        return _sphere_sphere(a, b, slop_m)
    if a.kind == "sphere" and b.kind == "capsule":
        return _sphere_capsule(a, b, slop_m)
    if a.kind == "capsule" and b.kind == "sphere":
        hit = _sphere_capsule(b, a, slop_m)
        return None if hit is None else _swap(hit)
    if a.kind == "capsule" and b.kind == "capsule":
        return _capsule_capsule(a, b, slop_m)
    if a.kind == "sphere" and b.kind == "box":
        return _sphere_box(a, b, slop_m)
    if a.kind == "box" and b.kind == "sphere":
        hit = _sphere_box(b, a, slop_m)
        return None if hit is None else _swap(hit)
    if a.kind == "capsule" and b.kind == "box":
        return _capsule_box(a, b, slop_m)
    if a.kind == "box" and b.kind == "capsule":
        hit = _capsule_box(b, a, slop_m)
        return None if hit is None else _swap(hit)
    if a.kind == "box" and b.kind == "box":
        return None
    return None


def _should_ignore(a: CollisionVolume, b: CollisionVolume) -> bool:
    if frozenset({a.name, b.name}) in _IGNORE_PAIRS:
        return True
    if a.finger and a.finger == b.finger:
        return True
    # Neighbouring metacarpals share the palm and rest against each other.
    if a.name.endswith("_metacarpal") and b.name.endswith("_metacarpal"):
        return True
    proximal_palm = {"palm", "wrist", "forearm", "thenar", "hypothenar"}
    if a.name.endswith("_metacarpal") and b.name in proximal_palm:
        return True
    if b.name.endswith("_metacarpal") and a.name in proximal_palm:
        return True
    return False


def _swap(contact: Contact) -> Contact:
    return Contact(
        a=contact.b,
        b=contact.a,
        point_a=contact.point_b,
        point_b=contact.point_a,
        penetration_m=contact.penetration_m,
        normal=scale(contact.normal, -1.0),
    )


def _normal(from_pt: Vec3, to_pt: Vec3) -> Vec3:
    delta = sub(to_pt, from_pt)
    n = distance(from_pt, to_pt)
    if n < 1e-12:
        return (0.0, 1.0, 0.0)
    return scale(delta, 1.0 / n)


def _sphere_sphere(a: CollisionVolume, b: CollisionVolume, slop: float) -> Contact | None:
    assert a.center_m is not None and b.center_m is not None
    d = distance(a.center_m, b.center_m)
    pen = a.radius_m + b.radius_m + slop - d
    if pen < 0.0:
        return None
    n = _normal(a.center_m, b.center_m)
    return Contact(a.name, b.name, a.center_m, b.center_m, pen, n)


def _sphere_capsule(sphere: CollisionVolume, capsule: CollisionVolume, slop: float) -> Contact | None:
    assert sphere.center_m is not None
    assert capsule.start_m is not None and capsule.end_m is not None
    closest, _, _ = closest_points_on_segments(
        capsule.start_m, capsule.end_m, sphere.center_m, sphere.center_m
    )
    d = distance(sphere.center_m, closest)
    pen = sphere.radius_m + capsule.radius_m + slop - d
    if pen < 0.0:
        return None
    n = _normal(sphere.center_m, closest)
    return Contact(sphere.name, capsule.name, sphere.center_m, closest, pen, n)


def _capsule_capsule(a: CollisionVolume, b: CollisionVolume, slop: float) -> Contact | None:
    assert a.start_m and a.end_m and b.start_m and b.end_m
    pa, pb, d = closest_points_on_segments(a.start_m, a.end_m, b.start_m, b.end_m)
    pen = a.radius_m + b.radius_m + slop - d
    if pen < 0.0:
        return None
    return Contact(a.name, b.name, pa, pb, pen, _normal(pa, pb))


def _sphere_box(sphere: CollisionVolume, box: CollisionVolume, slop: float) -> Contact | None:
    assert sphere.center_m and box.center_m and box.half_extents_m and box.axes
    inside, signed = point_in_obb(
        sphere.center_m, box.center_m, box.axes, box.half_extents_m
    )
    # Sphere hits the box when the centre is within radius of the box.
    if inside:
        pen = sphere.radius_m + slop + signed
        return Contact(
            sphere.name,
            box.name,
            sphere.center_m,
            box.center_m,
            pen,
            (0.0, 0.0, -1.0),
        )
    # signed is negative distance to the box.
    dist = -signed
    pen = sphere.radius_m + slop - dist
    if pen < 0.0:
        return None
    return Contact(
        sphere.name,
        box.name,
        sphere.center_m,
        box.center_m,
        pen,
        _normal(sphere.center_m, box.center_m),
    )


def _capsule_box(capsule: CollisionVolume, box: CollisionVolume, slop: float) -> Contact | None:
    assert capsule.start_m and capsule.end_m
    # Sample the capsule axis; enough for a first simulation broad/narrow hybrid.
    samples = 6
    best: Contact | None = None
    for i in range(samples + 1):
        t = i / samples
        center = add(capsule.start_m, scale(sub(capsule.end_m, capsule.start_m), t))
        probe = CollisionVolume(
            name=capsule.name,
            kind="sphere",
            bone=capsule.bone,
            finger=capsule.finger,
            radius_m=capsule.radius_m,
            center_m=center,
        )
        hit = _sphere_box(probe, box, slop)
        if hit is not None and (best is None or hit.penetration_m > best.penetration_m):
            best = hit
    return best
