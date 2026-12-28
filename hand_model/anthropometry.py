"""Reference anthropometry for the articulated hand.

Lengths are metres at a 50th-percentile adult male with hand length
0.189 m (wrist crease to middle fingertip). Other bodies are produced by
uniform scaling from measured or preset hand length, optionally with a
small sex-specific breadth factor.

Sources used as the numerical basis (rounded to 0.1 mm):
- Buchholz, Armstrong, Goldstein (1992), segment elliptical dimensions
- Buryanov & Kotiuk (2010), phalanx lengths
- NASA-STD-3000 / ANSUR-style hand length and breadth
- AAOS / Neumann typical active range of motion

These are simulation reference values, not a clinical measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

from hand_model.math3d import Vec3, normalize, rad, vec3

REFERENCE_HAND_LENGTH_M = 0.189
REFERENCE_HAND_BREADTH_M = 0.087
REFERENCE_SEX = "male"
REFERENCE_PERCENTILE = 50

# Soft-tissue radii include a thin pad over the bony segment.
FINGERS = ("thumb", "index", "middle", "ring", "little")
LONG_FINGERS = ("index", "middle", "ring", "little")


@dataclass(frozen=True)
class SegmentSpec:
    name: str
    length_m: float
    radius_m: float
    pad_radius_m: float


@dataclass(frozen=True)
class FingerSpec:
    name: str
    # CMC / trapeziometacarpal rest position in the right-hand local frame.
    base_m: Vec3
    metacarpal_dir: Vec3
    metacarpal: SegmentSpec
    proximal: SegmentSpec
    middle: SegmentSpec | None
    distal: SegmentSpec
    rest_splay_rad: float


# Rest frame: origin at the radiocarpal centre, +Y distal along the third
# metacarpal, +X radial (thumb side of a right hand), +Z dorsal.
FINGER_SPECS: Dict[str, FingerSpec] = {
    "thumb": FingerSpec(
        name="thumb",
        base_m=vec3(0.0265, 0.0110, -0.0095),
        metacarpal_dir=normalize(vec3(0.78, 0.42, -0.28)),
        metacarpal=SegmentSpec("thumb_metacarpal", 0.0462, 0.0105, 0.0120),
        proximal=SegmentSpec("thumb_proximal", 0.0316, 0.0094, 0.0108),
        middle=None,
        distal=SegmentSpec("thumb_distal", 0.0217, 0.0086, 0.0102),
        rest_splay_rad=rad(35.0),
    ),
    "index": FingerSpec(
        name="index",
        base_m=vec3(0.0185, 0.0275, -0.0010),
        metacarpal_dir=normalize(vec3(0.16, 0.986, 0.04)),
        metacarpal=SegmentSpec("index_metacarpal", 0.0681, 0.0092, 0.0104),
        proximal=SegmentSpec("index_proximal", 0.0398, 0.0088, 0.0100),
        middle=SegmentSpec("index_middle", 0.0224, 0.0078, 0.0090),
        distal=SegmentSpec("index_distal", 0.0158, 0.0072, 0.0086),
        rest_splay_rad=rad(8.0),
    ),
    "middle": FingerSpec(
        name="middle",
        base_m=vec3(0.0040, 0.0310, 0.0000),
        metacarpal_dir=normalize(vec3(0.015, 0.999, 0.02)),
        metacarpal=SegmentSpec("middle_metacarpal", 0.0646, 0.0094, 0.0106),
        proximal=SegmentSpec("middle_proximal", 0.0446, 0.0090, 0.0102),
        middle=SegmentSpec("middle_middle", 0.0265, 0.0080, 0.0092),
        distal=SegmentSpec("middle_distal", 0.0174, 0.0074, 0.0088),
        rest_splay_rad=rad(0.0),
    ),
    "ring": FingerSpec(
        name="ring",
        base_m=vec3(-0.0105, 0.0290, -0.0005),
        metacarpal_dir=normalize(vec3(-0.12, 0.992, 0.01)),
        metacarpal=SegmentSpec("ring_metacarpal", 0.0582, 0.0090, 0.0102),
        proximal=SegmentSpec("ring_proximal", 0.0414, 0.0086, 0.0098),
        middle=SegmentSpec("ring_middle", 0.0258, 0.0076, 0.0088),
        distal=SegmentSpec("ring_distal", 0.0173, 0.0071, 0.0085),
        rest_splay_rad=rad(-7.0),
    ),
    "little": FingerSpec(
        name="little",
        base_m=vec3(-0.0235, 0.0245, -0.0015),
        metacarpal_dir=normalize(vec3(-0.24, 0.968, -0.02)),
        metacarpal=SegmentSpec("little_metacarpal", 0.0537, 0.0082, 0.0094),
        proximal=SegmentSpec("little_proximal", 0.0327, 0.0078, 0.0090),
        middle=SegmentSpec("little_middle", 0.0181, 0.0070, 0.0082),
        distal=SegmentSpec("little_distal", 0.0157, 0.0066, 0.0080),
        rest_splay_rad=rad(-14.0),
    ),
}

# Palm box in the rest frame, before scaling. Half-extents, centre, axes
# aligned with the hand frame.
PALM_CENTER_M = vec3(0.0000, 0.0380, -0.0020)
PALM_HALF_EXTENTS_M = vec3(0.0360, 0.0270, 0.0125)

THENAR_START_M = vec3(0.0140, 0.0140, -0.0100)
THENAR_END_M = vec3(0.0300, 0.0340, -0.0160)
THENAR_RADIUS_M = 0.0125

HYPOTHENAR_START_M = vec3(-0.0160, 0.0160, -0.0080)
HYPOTHENAR_END_M = vec3(-0.0300, 0.0380, -0.0120)
HYPOTHENAR_RADIUS_M = 0.0110

WRIST_CAPSULE_START_M = vec3(0.0000, -0.0180, 0.0000)
WRIST_CAPSULE_END_M = vec3(0.0000, 0.0120, 0.0000)
WRIST_RADIUS_M = 0.0245

FOREARM_LENGTH_M = 0.260
FOREARM_RADIUS_M = 0.0320

# Dorsal offset of MCP joint centres from the metacarpal shaft, metres.
MCP_DORSAL_OFFSET_M = 0.0015
# Palmar pad offset of the fingertip contact sphere from the distal tip.
TIP_PAD_PALMAR_M = 0.0024
TIP_PAD_DISTAL_M = 0.0012


# Active and passive limits in degrees. Sign: flexion +, extension -;
# abduction away from the middle-finger ray is + for every long finger
# after per-finger axis signs are applied. Thumb abduction is palmar +.
LimitDeg = Tuple[float, float]


@dataclass(frozen=True)
class DofLimit:
    active: LimitDeg
    passive: LimitDeg


LIMITS_DEG: Dict[str, DofLimit] = {
    "forearm_pronation": DofLimit(active=(-80.0, 80.0), passive=(-90.0, 90.0)),
    "wrist_flexion": DofLimit(active=(-70.0, 80.0), passive=(-80.0, 90.0)),
    "wrist_deviation": DofLimit(active=(-20.0, 30.0), passive=(-25.0, 40.0)),
    "index_mcp_flexion": DofLimit(active=(-30.0, 90.0), passive=(-45.0, 95.0)),
    "index_mcp_abduction": DofLimit(active=(-20.0, 20.0), passive=(-25.0, 28.0)),
    "index_pip_flexion": DofLimit(active=(-5.0, 110.0), passive=(-8.0, 115.0)),
    "index_dip_flexion": DofLimit(active=(-20.0, 80.0), passive=(-30.0, 90.0)),
    "middle_mcp_flexion": DofLimit(active=(-30.0, 90.0), passive=(-45.0, 95.0)),
    "middle_mcp_abduction": DofLimit(active=(-20.0, 20.0), passive=(-25.0, 28.0)),
    "middle_pip_flexion": DofLimit(active=(-5.0, 110.0), passive=(-8.0, 120.0)),
    "middle_dip_flexion": DofLimit(active=(-20.0, 80.0), passive=(-30.0, 90.0)),
    "ring_cmc_flexion": DofLimit(active=(-5.0, 15.0), passive=(-8.0, 20.0)),
    "ring_mcp_flexion": DofLimit(active=(-30.0, 90.0), passive=(-45.0, 95.0)),
    "ring_mcp_abduction": DofLimit(active=(-20.0, 20.0), passive=(-25.0, 28.0)),
    "ring_pip_flexion": DofLimit(active=(-5.0, 110.0), passive=(-8.0, 120.0)),
    "ring_dip_flexion": DofLimit(active=(-20.0, 80.0), passive=(-30.0, 90.0)),
    "little_cmc_flexion": DofLimit(active=(-5.0, 25.0), passive=(-8.0, 30.0)),
    "little_cmc_abduction": DofLimit(active=(-10.0, 15.0), passive=(-15.0, 20.0)),
    "little_mcp_flexion": DofLimit(active=(-40.0, 90.0), passive=(-50.0, 95.0)),
    "little_mcp_abduction": DofLimit(active=(-25.0, 25.0), passive=(-30.0, 33.0)),
    "little_pip_flexion": DofLimit(active=(-5.0, 110.0), passive=(-8.0, 120.0)),
    "little_dip_flexion": DofLimit(active=(-25.0, 80.0), passive=(-35.0, 90.0)),
    "thumb_cmc_flexion": DofLimit(active=(-20.0, 50.0), passive=(-25.0, 60.0)),
    "thumb_cmc_abduction": DofLimit(active=(-10.0, 70.0), passive=(-15.0, 80.0)),
    "thumb_mcp_flexion": DofLimit(active=(-10.0, 55.0), passive=(-15.0, 70.0)),
    "thumb_mcp_abduction": DofLimit(active=(-15.0, 20.0), passive=(-20.0, 28.0)),
    "thumb_ip_flexion": DofLimit(active=(-15.0, 80.0), passive=(-25.0, 90.0)),
}

# MCP abduction shrinks as the joint flexes. Remaining fraction at full flexion.
ABDUCTION_FLEXION_COUPLING = 0.22

SEX_BREADTH_FACTOR = {"male": 1.0, "female": 0.96, "neutral": 0.98}

SCALE_PRESETS: Mapping[str, Mapping[str, float | str]] = {
    "adult_male_p50": {"hand_length_m": 0.189, "sex": "male"},
    "adult_female_p50": {"hand_length_m": 0.172, "sex": "female"},
    "adult_male_p5": {"hand_length_m": 0.173, "sex": "male"},
    "adult_male_p95": {"hand_length_m": 0.205, "sex": "male"},
    "adult_female_p5": {"hand_length_m": 0.159, "sex": "female"},
    "adult_female_p95": {"hand_length_m": 0.186, "sex": "female"},
}


def scale_length(length_m: float, hand_length_m: float) -> float:
    return length_m * (hand_length_m / REFERENCE_HAND_LENGTH_M)


def scale_point(point: Vec3, hand_length_m: float, breadth_factor: float) -> Vec3:
    s = hand_length_m / REFERENCE_HAND_LENGTH_M
    return (point[0] * s * breadth_factor, point[1] * s, point[2] * s)
