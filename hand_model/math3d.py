"""Float64 3D math used by the hand model.

Vectors and matrices are plain tuples so the package stays stdlib-only.
Matrices are 3x3 or 4x4, row-major, and act on column vectors.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]
Mat4 = Tuple[
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
]

EPS = 1e-12


def vec3(x: float, y: float, z: float) -> Vec3:
    return (float(x), float(y), float(z))


def add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def norm(a: Vec3) -> float:
    return math.sqrt(dot(a, a))


def normalize(a: Vec3) -> Vec3:
    n = norm(a)
    if n < EPS:
        raise ValueError("cannot normalize a near-zero vector")
    return scale(a, 1.0 / n)


def lerp(a: Vec3, b: Vec3, t: float) -> Vec3:
    return add(a, scale(sub(b, a), t))


def distance(a: Vec3, b: Vec3) -> float:
    return norm(sub(a, b))


def almost_equal(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def vec_almost_equal(a: Vec3, b: Vec3, tol: float = 1e-9) -> bool:
    return distance(a, b) <= tol


def identity3() -> Mat3:
    return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def identity4() -> Mat4:
    return (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


def mat3_mul(a: Mat3, b: Mat3) -> Mat3:
    rows = []
    for i in range(3):
        rows.append(
            (
                a[i][0] * b[0][0] + a[i][1] * b[1][0] + a[i][2] * b[2][0],
                a[i][0] * b[0][1] + a[i][1] * b[1][1] + a[i][2] * b[2][1],
                a[i][0] * b[0][2] + a[i][1] * b[1][2] + a[i][2] * b[2][2],
            )
        )
    return (rows[0], rows[1], rows[2])


def mat3_vec(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def mat3_transpose(m: Mat3) -> Mat3:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


def mat3_det(m: Mat3) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def rotation_axis_angle(axis: Vec3, angle: float) -> Mat3:
    """Rodrigues rotation. ``angle`` is radians; right-hand rule."""
    x, y, z = normalize(axis)
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    return (
        (t * x * x + c, t * x * y - s * z, t * x * z + s * y),
        (t * x * y + s * z, t * y * y + c, t * y * z - s * x),
        (t * x * z - s * y, t * y * z + s * x, t * z * z + c),
    )


def rotation_from_to(src: Vec3, dst: Vec3) -> Mat3:
    """Rotation taking unit ``src`` onto unit ``dst``."""
    a = normalize(src)
    b = normalize(dst)
    c = max(-1.0, min(1.0, dot(a, b)))
    if c > 1.0 - 1e-12:
        return identity3()
    if c < -1.0 + 1e-12:
        # 180 degrees: pick a stable orthogonal axis.
        helper = (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0)
        axis = normalize(cross(a, helper))
        return rotation_axis_angle(axis, math.pi)
    axis = cross(a, b)
    return rotation_axis_angle(axis, math.acos(c))


def basis_from_axes(x_axis: Vec3, y_axis: Vec3) -> Mat3:
    """Right-handed orthonormal basis with columns (x, y, z). Returned row-major."""
    y = normalize(y_axis)
    x = sub(x_axis, scale(y, dot(x_axis, y)))
    if norm(x) < 1e-9:
        helper = (1.0, 0.0, 0.0) if abs(y[0]) < 0.9 else (0.0, 0.0, 1.0)
        x = cross(y, helper)
    x = normalize(x)
    z = cross(x, y)
    # Columns are x, y, z.
    return (
        (x[0], y[0], z[0]),
        (x[1], y[1], z[1]),
        (x[2], y[2], z[2]),
    )


def mat4_from_rt(rotation: Mat3, translation: Vec3) -> Mat4:
    return (
        (rotation[0][0], rotation[0][1], rotation[0][2], translation[0]),
        (rotation[1][0], rotation[1][1], rotation[1][2], translation[1]),
        (rotation[2][0], rotation[2][1], rotation[2][2], translation[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


def mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    rows = []
    for i in range(4):
        row = []
        for j in range(4):
            row.append(
                a[i][0] * b[0][j]
                + a[i][1] * b[1][j]
                + a[i][2] * b[2][j]
                + a[i][3] * b[3][j]
            )
        rows.append(tuple(row))
    return (rows[0], rows[1], rows[2], rows[3])  # type: ignore[return-value]


def mat4_transform_point(m: Mat4, p: Vec3) -> Vec3:
    return (
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    )


def mat4_transform_vector(m: Mat4, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def mat4_translation_of(m: Mat4) -> Vec3:
    return (m[0][3], m[1][3], m[2][3])


def mat4_rotation_of(m: Mat4) -> Mat3:
    return (
        (m[0][0], m[0][1], m[0][2]),
        (m[1][0], m[1][1], m[1][2]),
        (m[2][0], m[2][1], m[2][2]),
    )


def invert_rigid(m: Mat4) -> Mat4:
    r = mat4_rotation_of(m)
    rt = mat3_transpose(r)
    t = mat4_translation_of(m)
    nt = mat3_vec(rt, scale(t, -1.0))
    return mat4_from_rt(rt, nt)


def mirror_x_point(p: Vec3) -> Vec3:
    return (-p[0], p[1], p[2])


def mirror_x_mat4(m: Mat4) -> Mat4:
    """Mirror a rigid transform across the YZ plane (left-hand placement)."""
    # S * M * S, with S = diag(-1, 1, 1). Rotation must stay right-handed
    # after the two reflections, which this composition preserves as a
    # proper rigid transform of the mirrored embedding... actually S*R*S
    # has det +1 when det R is +1, so the mirrored frame stays right-handed
    # in world coordinates after the point reflection of the embedding.
    s = (
        (-1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )
    return mat4_mul(s, mat4_mul(m, s))


def clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else hi if value > hi else value


def deg(radians: float) -> float:
    return radians * 180.0 / math.pi


def rad(degrees: float) -> float:
    return degrees * math.pi / 180.0


def as_list(v: Sequence[float]) -> list[float]:
    return [float(x) for x in v]


def flatten_mat4(m: Mat4) -> list[float]:
    return [m[i][j] for i in range(4) for j in range(4)]


def closest_points_on_segments(
    p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3
) -> Tuple[Vec3, Vec3, float]:
    """Closest points between segments p1q1 and p2q2, plus the distance."""
    d1 = sub(q1, p1)
    d2 = sub(q2, p2)
    r = sub(p1, p2)
    a = dot(d1, d1)
    e = dot(d2, d2)
    f = dot(d2, r)

    if a <= EPS and e <= EPS:
        return p1, p2, distance(p1, p2)
    if a <= EPS:
        t = clamp(f / e, 0.0, 1.0)
        c2 = add(p2, scale(d2, t))
        return p1, c2, distance(p1, c2)
    c = dot(d1, r)
    if e <= EPS:
        s = clamp(-c / a, 0.0, 1.0)
        c1 = add(p1, scale(d1, s))
        return c1, p2, distance(c1, p2)

    b = dot(d1, d2)
    denom = a * e - b * b
    if abs(denom) > EPS:
        s = clamp((b * f - c * e) / denom, 0.0, 1.0)
    else:
        s = 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t = 0.0
        s = clamp(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t = 1.0
        s = clamp((b - c) / a, 0.0, 1.0)
    c1 = add(p1, scale(d1, s))
    c2 = add(p2, scale(d2, t))
    return c1, c2, distance(c1, c2)


def point_in_obb(
    point: Vec3, center: Vec3, axes: Mat3, half_extents: Vec3
) -> Tuple[bool, float]:
    """Return (inside, signed penetration). Penetration is positive when inside."""
    local = mat3_vec(mat3_transpose(axes), sub(point, center))
    dx = half_extents[0] - abs(local[0])
    dy = half_extents[1] - abs(local[1])
    dz = half_extents[2] - abs(local[2])
    inside = dx >= 0.0 and dy >= 0.0 and dz >= 0.0
    if inside:
        return True, min(dx, dy, dz)
    # Outside: negative distance to the box surface along the dominant exit.
    ox = max(-dx, 0.0)
    oy = max(-dy, 0.0)
    oz = max(-dz, 0.0)
    return False, -math.sqrt(ox * ox + oy * oy + oz * oz)


def iter_aabb_corners(center: Vec3, axes: Mat3, half_extents: Vec3) -> Iterable[Vec3]:
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                offset = add(
                    scale(mat3_column(axes, 0), sx * half_extents[0]),
                    add(
                        scale(mat3_column(axes, 1), sy * half_extents[1]),
                        scale(mat3_column(axes, 2), sz * half_extents[2]),
                    ),
                )
                yield add(center, offset)


def mat3_column(m: Mat3, index: int) -> Vec3:
    return (m[0][index], m[1][index], m[2][index])
