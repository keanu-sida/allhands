# allhands

Camera-tracked fighting game. This repository currently contains the first
simulation-ready articulated hand model.

## Hand model

`hand_model` is a stdlib-only Python package that evaluates a 27-DOF hand:

- joint hierarchy from forearm/wrist through each digit
- anthropometric segment lengths, scaled by hand length
- active and passive joint limits, with MCP abduction shrinking in flexion
- capsule, sphere, and palm-box collision volumes
- a JSON snapshot (`schema/hand_snapshot.v1.json`) for the rest of the game

Local rest frame: origin at the radiocarpal centre, +Y distal, +X radial on a
right hand, +Z dorsal. Lengths are metres, angles are radians, arithmetic is
IEEE-754 float64.

### Run the check

```bash
python3 -m hand_model.check
```

The command prints numeric results and writes drawings plus snapshots to
`out/hand_check/`. Open `out/hand_check/hand_check.html` to inspect rest, open,
fist, pinch, point, and spread poses.

### Consume a pose

```python
from hand_model import HandModel, Pose, evaluate, snapshot_to_dict

hand = HandModel.adult(side="right", hand_length_m=0.189)
snap = evaluate(hand, Pose.named("fist"))
payload = snapshot_to_dict(snap)
```

`payload["pose_vector"]` is the stable 27-angle vector. `landmarks_21` follows
the MediaPipe Hands order so a later camera tracker can retarget onto this
skeleton.

This is a game simulation model: anatomy, kinematics, limits, and contact
volumes.
