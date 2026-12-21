# Track II: 6-DoF Spatial Precision (`spatial`)

Track II evaluates continuous 6-DoF spatial accuracy across **240 settings** spanning 4 physical sub-categories, 3 initial offset/rotation difficulty levels (`near`, `offset`, `offset_rotated`), and 8 tabletop layouts (`arx_x5/0`).

| Category | Objects & Targets | Settings | Physical Evaluation Focus |
| :---: | :--- | :---: | :--- |
| **3.1 · Place** | Pen holder, dustpan, bowl, rectangular block, figurine | 120 | Release pose accuracy (detached from fingers, supported, within target region, XY/height/tilt/yaw error) |
| **3.2 · Stop** | Open gripper above blue cross marker (`+5 cm`) | 24 | Translation positioning with open gripper (`XY + height`) |
| **3.3 · Orient** | Rectangular block above outline, test tube above rack hole | 48 | Held-object 6-DoF alignment with continuous bilateral contact |
| **3.4 · Insert** | Test tube into rack hole, charger into dual-slot power strip | 48 | Tight-clearance physical insertion (depth, orientation, contact) |

All episodes use the standardized three-line hierarchical prompt (`Global Task` / `Sub Task` / `Atom Task`, controlled by `DOJO_BENCH_PROMPT_MODE=full`) and a 64-step closed-loop control horizon at 25 Hz (250 Hz PhysX). Target visual markers are projected onto the calibrated head RGB camera without modifying physics geometry.

## Usage

```bash
# Run one spatial category on a single GPU against any WebSocket policy server
python -m spatial.worker \
  --item 3.1 --object pen_holder --layout 0 --gpu 0 \
  --out ./outputs \
  --model-url my_policy=ws://127.0.0.1:19950

# Run Track II CPU metric unit tests
python -m unittest spatial.test_metrics
```

See [`docs/PROTOCOL.md`](../docs/PROTOCOL.md) for the continuous 6-DoF scoring formula (`D2`, 20% weight).
