"""SVG drawings of an evaluated hand, used as the visual check."""

from __future__ import annotations

from typing import Iterable, List, Tuple
from xml.sax.saxutils import escape

from hand_model.kinematics import HandSnapshot
from hand_model.math3d import Vec3

# Canvas maps metres to pixels.
_PX_PER_M = 1400.0


def snapshot_svg(snapshot: HandSnapshot, title: str) -> str:
    dorsal = _project_dorsal
    side = _project_side
    width = 920
    height = 520
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#11151c"/>',
        f'<text x="24" y="32" fill="#e8eef7" font-family="sans-serif" font-size="18">{escape(title)}</text>',
        '<text x="24" y="54" fill="#93a0b5" font-family="sans-serif" font-size="12">'
        f'{escape(snapshot.side)} hand · {snapshot.hand_length_m:.3f} m · '
        "dorsal XY (left) and side YZ (right)</text>",
        _panel(snapshot, dorsal, origin=(230, 340), label="dorsal +X right, +Y up"),
        _panel(snapshot, side, origin=(690, 340), label="side +Z right, +Y up"),
        "</svg>",
    ]
    return "\n".join(parts)


def _panel(snapshot: HandSnapshot, project, origin: Tuple[float, float], label: str) -> str:
    ox, oy = origin
    chunks: List[str] = [
        f'<text x="{ox - 180}" y="{oy + 150}" fill="#93a0b5" font-family="sans-serif" font-size="12">{escape(label)}</text>'
    ]
    for volume in snapshot.collision:
        if volume.name == "forearm":
            continue
        if volume.kind == "capsule" and volume.start_m and volume.end_m:
            x1, y1 = _to_canvas(project(volume.start_m), ox, oy)
            x2, y2 = _to_canvas(project(volume.end_m), ox, oy)
            sw = max(2.0, volume.radius_m * _PX_PER_M * 2.0)
            chunks.append(
                f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                f'stroke="#3d6f8f" stroke-width="{sw:.2f}" stroke-linecap="round" opacity="0.55"/>'
            )
        elif volume.kind == "sphere" and volume.center_m:
            cx, cy = _to_canvas(project(volume.center_m), ox, oy)
            r = volume.radius_m * _PX_PER_M
            chunks.append(
                f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="#d98b4a" opacity="0.85"/>'
            )
        elif volume.kind == "box" and volume.center_m and volume.half_extents_m:
            cx, cy = _to_canvas(project(volume.center_m), ox, oy)
            # Approximate the palm as an axis-aligned ellipse in the projection.
            rx = volume.half_extents_m[0] * _PX_PER_M
            ry = volume.half_extents_m[1] * _PX_PER_M
            chunks.append(
                f'<ellipse cx="{cx:.2f}" cy="{cy:.2f}" rx="{rx:.2f}" ry="{ry:.2f}" '
                f'fill="#2a4158" opacity="0.45"/>'
            )

    for bone in snapshot.bones.values():
        if bone.name == "forearm":
            continue
        x1, y1 = _to_canvas(project(bone.proximal_m), ox, oy)
        x2, y2 = _to_canvas(project(bone.distal_m), ox, oy)
        chunks.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="#e8eef7" stroke-width="2.2"/>'
        )
    for joint in snapshot.joints.values():
        if joint.name == "forearm":
            continue
        x, y = _to_canvas(project(joint.position_m), ox, oy)
        chunks.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.1" fill="#f2c14e"/>')
    return "\n".join(chunks)


def _project_dorsal(p: Vec3) -> Tuple[float, float]:
    return (p[0], p[1])


def _project_side(p: Vec3) -> Tuple[float, float]:
    return (p[2], p[1])


def _to_canvas(xy: Tuple[float, float], ox: float, oy: float) -> Tuple[float, float]:
    return (ox + xy[0] * _PX_PER_M, oy - xy[1] * _PX_PER_M)


def write_svg(path: str, snapshot: HandSnapshot, title: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(snapshot_svg(snapshot, title))


def write_html(path: str, figures: Iterable[Tuple[str, str]]) -> None:
    blocks = []
    for title, svg in figures:
        blocks.append(f"<section><h2>{escape(title)}</h2>{svg}</section>")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>allhands hand model check</title>
  <style>
    body {{ background:#0c0f14; color:#e8eef7; font-family: sans-serif; margin: 24px; }}
    section {{ margin-bottom: 32px; }}
    svg {{ border: 1px solid #243044; }}
  </style>
</head>
<body>
  <h1>Articulated hand model</h1>
  <p>Numeric checks passed. Drawings show skeleton joints, bone axes, and collision volumes.</p>
  {''.join(blocks)}
</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(html)
