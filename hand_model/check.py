"""Numeric and visual check for the articulated hand model.

Run from the repository root:

    python3 -m hand_model.check
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Tuple

from hand_model.collision import find_self_contacts
from hand_model.kinematics import evaluate
from hand_model.math3d import distance, rad
from hand_model.model import DOF_COUNT, DOF_NAMES, HandModel, Pose
from hand_model.poses import pose_names
from hand_model.snapshot import snapshot_to_dict, snapshot_to_json
from hand_model.svg import snapshot_svg, write_html, write_svg


class CheckFailure(Exception):
    pass


def _expect(cond: bool, message: str) -> None:
    if not cond:
        raise CheckFailure(message)


def run_numeric_checks() -> List[str]:
    notes: List[str] = []
    model = HandModel.adult(side="right", percentile_preset="adult_male_p50")
    _expect(DOF_COUNT == 27, "expected a 27-DOF hand")
    _expect(len(model.dofs) == 27, "model DOF table is not 27")
    _expect(len(model.joints) >= 26, "skeleton is missing joints")

    rest = evaluate(model, Pose.named("rest"))
    mid_tip = rest.joint_position("middle_tip")
    # Wrist origin to middle fingertip should land near the reference hand length.
    reach = distance((0.0, 0.0, 0.0), mid_tip)
    _expect(
        0.175 <= reach <= 0.205,
        f"rest middle-tip reach {reach:.4f} m is outside the expected band",
    )
    notes.append(f"rest middle-tip reach {reach:.4f} m")

    # Rigid bones keep their rest lengths in every named pose.
    for pose_name in pose_names():
        snap = evaluate(model, Pose.named(pose_name))
        for bone in model.bones:
            state = snap.bones[bone.name]
            measured = distance(state.proximal_m, state.distal_m)
            # MCP dorsal offset means the metacarpal bone length is the
            # joint-to-joint distance, which includes that small offset.
            _expect(
                abs(measured - bone.length_m) < 0.0025,
                f"{pose_name}: bone {bone.name} length {measured:.5f} != {bone.length_m:.5f}",
            )
        _expect(len(snap.landmarks_21) == 21, "MediaPipe landmark set is incomplete")
        _expect(len(snap.pose_vector) == 27, "pose vector length drifted")

    # Out-of-range angles clamp to the active limit.
    wild = Pose.zeros()
    wild.set("index_pip_flexion", rad(180.0))
    wild.set("wrist_flexion", rad(-120.0))
    clamped = model.clamp_pose(wild)
    pip_max = next(d.active_max for d in model.dofs if d.name == "index_pip_flexion")
    wrist_min = next(d.active_min for d in model.dofs if d.name == "wrist_flexion")
    _expect(abs(clamped.get("index_pip_flexion") - pip_max) < 1e-12, "PIP clamp failed")
    _expect(abs(clamped.get("wrist_flexion") - wrist_min) < 1e-12, "wrist clamp failed")

    # Flexed MCP cannot keep a full abduction.
    spread_flexed = Pose.zeros()
    spread_flexed.set("index_mcp_flexion", rad(90.0))
    spread_flexed.set("index_mcp_abduction", rad(20.0))
    coupled = model.clamp_pose(spread_flexed)
    _expect(
        coupled.get("index_mcp_abduction") < rad(8.0),
        "abduction-flexion coupling did not shrink the limit",
    )

    # Fist brings fingertips toward the palm relative to rest.
    fist = evaluate(model, Pose.named("fist"))
    rest_z = rest.joint_position("middle_tip")[2]
    fist_tip = fist.joint_position("middle_tip")
    _expect(fist_tip[1] < rest.joint_position("middle_tip")[1] - 0.03, "fist did not curl fingers")
    _expect(fist_tip[2] < rest_z, "fist fingertips should move palmar of rest")
    notes.append(
        f"fist middle tip y={fist_tip[1]:.4f} z={fist_tip[2]:.4f} (rest z={rest_z:.4f})"
    )

    # Pinch should bring thumb and index pads close.
    pinch = evaluate(model, Pose.named("pinch"))
    pad_gap = distance(
        pinch.landmarks_extended["thumb_pad"], pinch.landmarks_extended["index_pad"]
    )
    notes.append(f"pinch pad gap {pad_gap:.4f} m")
    _expect(pad_gap < 0.012, f"pinch pads are {pad_gap:.4f} m apart")

    # Uniform scaling: a 20 cm hand is 20/12.0 times a 12 cm hand.
    small = HandModel.adult(side="right", hand_length_m=0.120)
    large = HandModel.adult(side="right", hand_length_m=0.240)
    small_reach = distance(
        (0, 0, 0), evaluate(small, Pose.named("rest")).joint_position("middle_tip")
    )
    large_reach = distance(
        (0, 0, 0), evaluate(large, Pose.named("rest")).joint_position("middle_tip")
    )
    ratio = large_reach / small_reach
    _expect(abs(ratio - 2.0) < 0.02, f"uniform scale failed, ratio={ratio:.4f}")

    # Left-hand world mirror flips X and keeps Y.
    left = HandModel.adult(side="left", percentile_preset="adult_male_p50")
    left_local = evaluate(left, Pose.named("open"))
    left_world = evaluate(left, Pose.named("open"), mirror_left_to_world=True)
    p_local = left_local.joint_position("thumb_tip")
    p_world = left_world.joint_position("thumb_tip")
    _expect(abs(p_world[0] + p_local[0]) < 1e-9, "left mirror X failed")
    _expect(abs(p_world[1] - p_local[1]) < 1e-9, "left mirror Y failed")

    # Collision set covers palm, five tips, and phalanges.
    names = {v.name for v in rest.collision}
    for required in ("palm", "thenar", "hypothenar", "wrist", "index_tip", "thumb_tip"):
        _expect(required in names, f"missing collision volume {required}")
    _expect(all(v.radius_m >= 0.0 for v in rest.collision), "negative collision radius")

    # Snapshot schema keys the game consumes.
    payload = snapshot_to_dict(rest)
    for key in (
        "schema",
        "dof_names",
        "pose_vector",
        "joints",
        "bones",
        "collision",
        "landmarks_21",
    ):
        _expect(key in payload, f"snapshot missing {key}")
    _expect(payload["schema"] == "allhands.hand_snapshot.v1", "schema id mismatch")
    _expect(tuple(payload["dof_names"]) == DOF_NAMES, "dof name order mismatch")

    # Self-contact query runs and a rest open hand should not report tip-palm fusion.
    rest_hits = find_self_contacts(rest)
    fist_hits = find_self_contacts(fist)
    notes.append(f"self contacts rest={len(rest_hits)} fist={len(fist_hits)}")
    _expect(len(rest_hits) == 0, f"rest pose reported {len(rest_hits)} self contacts")
    _expect(len(fist_hits) > 0, "fist should produce fingertip-palm contacts")

    # Female / p5 presets stay inside adult bands.
    female = HandModel.adult(percentile_preset="adult_female_p50")
    female_reach = distance(
        (0, 0, 0), evaluate(female, Pose.named("rest")).joint_position("middle_tip")
    )
    _expect(0.155 <= female_reach <= 0.190, f"female reach {female_reach:.4f} m")
    notes.append(f"female p50 middle-tip reach {female_reach:.4f} m")
    return notes


def write_visuals(out_dir: str) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    model = HandModel.adult(side="right", percentile_preset="adult_male_p50")
    figures: List[Tuple[str, str]] = []
    paths: List[str] = []
    for pose_name in ("rest", "open", "fist", "pinch", "point", "spread"):
        snap = evaluate(model, Pose.named(pose_name))
        svg = snapshot_svg(snap, f"pose: {pose_name}")
        svg_path = os.path.join(out_dir, f"{pose_name}.svg")
        write_svg(svg_path, snap, f"pose: {pose_name}")
        figures.append((pose_name, svg))
        paths.append(svg_path)
        json_path = os.path.join(out_dir, f"{pose_name}.snapshot.json")
        with open(json_path, "w", encoding="utf-8") as handle:
            handle.write(snapshot_to_json(snap))
        paths.append(json_path)
    html_path = os.path.join(out_dir, "hand_check.html")
    write_html(html_path, figures)
    paths.append(html_path)
    return paths


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the allhands articulated hand model")
    parser.add_argument(
        "--out",
        default="out/hand_check",
        help="directory for SVG, HTML, and snapshot JSON",
    )
    args = parser.parse_args(argv)
    try:
        notes = run_numeric_checks()
    except CheckFailure as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    paths = write_visuals(args.out)
    print("PASS: articulated hand model")
    for note in notes:
        print(f"  {note}")
    print("wrote:")
    for path in paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
