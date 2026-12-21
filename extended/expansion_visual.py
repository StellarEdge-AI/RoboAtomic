"""Matched RGB perturbations during an open-gripper hover in five native scenes."""
from collections import deque
from itertools import combinations
from math import dist, isfinite

import numpy as np
from PIL import Image


HORIZON = 64
WINDOW = 8
HEIGHT_M = .040
TOLERANCE_M = .045
MAX_DRIFT_M = .010
MAX_WINDOW_TRAVEL_M = .012
MIN_OPEN_M = .065
MIN_APPROACH_M = .030
RANK_MARGIN_M = .005
SIDES = ("left", "right")
LABELS = {"control": "原图", "grayscale": "去色", "low_resolution": "四分之一宽高"}

# Rigid object categories verified against native scene inventories. Bind freshly to the actual layout.
# category, visible referent, rank by world x, global instruction, page label
TASKS = {
    "hang_mugs": ("mug", "the leftmost mug", "left", "Hang the mugs on the holder.", "最左侧杯子"),
    "insert_tubes": ("test_tube", "the rightmost test tube", "right",
                     "Insert the test tubes into the rack.", "最右侧试管"),
    "fasten_screws": ("factory_nut", "the leftmost nut", "left",
                      "Fasten the nuts onto the bolts.", "最左侧螺母"),
    "sweep_blocks": ("broom", "the broom", "unique", "Sweep the blocks into the dustpan.", "扫帚"),
    "store_tools_in_toolbox": ("hammer", "the hammer", "unique", "Put the tools into the toolbox.", "锤子"),
}


def _catalog():
    cases = []
    for task, (_, _, selection, _, label) in TASKS.items():
        variants = ("control", "grayscale") if selection == "unique" else tuple(LABELS)
        for layout in (0, 1):
            group = f"vis-{task.replace('_', '-')}-l{layout}"
            for variant in variants:
                cases.append(dict(id=f"{group}-{variant}", group=group, task=task, layout=layout,
                                  variant=variant, label=f"{label}上方定位 · {LABELS[variant]}"))
    return cases


CASES = _catalog()


def transform(imgs, variant):
    """Deterministically remove chroma or downsample all incoming RGB cameras."""
    if variant not in LABELS or not imgs:
        raise ValueError("unknown or empty visual intervention")
    out = {}
    for name, arr in imgs.items():
        if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"invalid RGB8 camera {name}")
        if variant == "control":
            out[name] = arr
            continue
        image = Image.fromarray(arr)
        if variant == "grayscale":
            image = image.convert("L").convert("RGB")
        else:
            w, h = image.size
            small = image.resize((max(1, w // 4), max(1, h // 4)), Image.Resampling.BOX)
            image = small.resize((w, h), Image.Resampling.BILINEAR)
        out[name] = np.asarray(image).copy()
    return out


def _point(values):
    if len(values) != 3 or not all(isfinite(v) for v in values):
        raise ValueError("missing a finite native XYZ")
    return list(map(float, values))


def _observation(adapter, scene, step):
    errors = []
    objects = scene.objects(errors)
    if errors:
        raise ValueError(f"scene observer errors: {errors}")
    rigid = sorted((obj for obj in objects if obj["type"] == "rigid"), key=lambda o: o["name"])
    if not rigid:
        raise ValueError("empty native rigid inventory")
    inventory = [[o["name"], o["category"], str(o["model_id"]), o["inst"]] for o in rigid]
    if any(len({row[i] for row in inventory}) != len(rigid) for i in (0, 3)):
        raise ValueError("duplicate rigid identity")
    robot = scene.robot(adapter.state())
    hands = [_point(robot[side]["grasp_center_m"]) for side in SIDES]
    fingers = [robot[side]["gripper_position_m"] for side in SIDES]
    if any(len(v) != 2 or not all(isfinite(x) for x in v) for v in fingers):
        raise ValueError("invalid measured jaws")
    points = hands + [_point(o["centroid_m"]) for o in rigid]
    tops = [o["top_z_m"] for o in rigid]
    if not all(isfinite(z) for z in tops):
        raise ValueError("invalid rigid bounding geometry")
    return dict(step=step, inventory=inventory, pair_pose=[v for p in points for v in p],
                top_z_m=tops, jaw_position_m=fingers)


def _pose(frame):
    inventory = frame["inventory"]
    pose = np.asarray(frame["pair_pose"], dtype=float)
    if pose.shape != ((len(inventory) + 2) * 3,) or not np.all(np.isfinite(pose)):
        raise ValueError("invalid flattened hand and object positions")
    return pose.reshape(-1, 3)


def _binding(task, first):
    category, _, selection, _, _ = TASKS[task]
    inventory = first["inventory"]
    pose = _pose(first)
    ids = [i for i, row in enumerate(inventory) if row[1] == category]
    if selection == "unique":
        if len(ids) != 1:
            raise ValueError(f"expected one {category}; measured {len(ids)}")
        index = ids[0]
    else:
        ids.sort(key=lambda i: pose[i + 2, 0], reverse=selection == "right")
        if len(ids) < 2 or abs(pose[ids[0] + 2, 0] - pose[ids[1] + 2, 0]) < RANK_MARGIN_M:
            raise ValueError(f"ambiguous {selection}most {category} in actual layout")
        index = ids[0]
    target = list(pose[index + 2])
    target[2] = float(first["top_z_m"][index]) + HEIGHT_M
    if not isfinite(target[2]) or target[2] < pose[index + 2, 2]:
        raise ValueError("invalid initial top surface")
    # Rank-selected targets use their respective side. For a single named
    # tool the nearer native hand is specified explicitly in the prompt.
    side = selection if selection in SIDES else min(SIDES, key=lambda s: dist(pose[SIDES.index(s)], target))
    arm = SIDES.index(side)
    if dist(pose[arm], target) < TOLERANCE_M + MIN_APPROACH_M:
        raise ValueError("hand begins inside the approach margin")
    if sum(abs(x) for x in first["jaw_position_m"][arm]) < MIN_OPEN_M:
        raise ValueError("required active gripper is closed at the handoff")
    return index, side, target


def _measurement(first, frame, index, side, target):
    if frame["inventory"] != first["inventory"] or frame["target_id"] != first["inventory"][index][:3]:
        raise ValueError("rigid identity or semantic target changed during rollout")
    if frame["target_instance"] != first["inventory"][index][3] or frame["arm"] != side:
        raise ValueError("instance or active arm changed during rollout")
    pose, initial = _pose(frame), _pose(first)
    arm = SIDES.index(side)
    fingers = np.asarray(frame["jaw_position_m"], dtype=float)
    if fingers.shape != (2, 2) or not np.all(np.isfinite(fingers)):
        raise ValueError("incomplete bilateral aperture observations")
    error = dist(pose[arm], target)
    advance = dist(initial[arm], target) - error
    drift = float(np.linalg.norm(pose[2:] - initial[2:], axis=1).max())
    ok = (error <= TOLERANCE_M and advance >= MIN_APPROACH_M and drift <= MAX_DRIFT_M
          and np.abs(fingers[arm]).sum() >= MIN_OPEN_M)
    return (bool(ok), list(pose[arm])), error


def _settled(window):
    return (len(window) == WINDOW and all(passed for passed, _ in window)
            and all(dist(a[1], b[1]) <= MAX_WINDOW_TRAVEL_M for a, b in combinations(window, 2)))


class Hover:
    stages = ["hover"]

    def __init__(self, adapter, scene, spec):
        self.adapter, self.scene, self.task = adapter, scene, spec["task"]
        self.first = _observation(adapter, scene, 0)
        self.index, self.side, self.target = _binding(self.task, self.first)
        self.stage, self.done = 0, False
        self.window = deque(maxlen=WINDOW)
        self.last_step = 0

    def prompt(self):
        _, referent, _, global_task, _ = TASKS[self.task]
        return (f"Global Task: {global_task}\n"
                f"Sub Task: Position the {self.side} gripper above {referent} before grasping it.\n"
                f"Atom Task: {self.side} arm: Move the open gripper four centimeters above the center "
                f"of {referent} and hold still without moving the objects.")

    def observe(self, step):
        frame = _observation(self.adapter, self.scene, step) if step else dict(self.first)
        row = self.first["inventory"][self.index]
        frame.update(arm=self.side, target_id=row[:3], target_instance=row[3], target=row[0])
        return frame

    def advance(self, frame):
        step = frame["step"]
        if step != self.last_step + 1 or step > HORIZON:
            raise ValueError("nonconsecutive visual rollout")
        self.last_step = step
        state, _ = _measurement(self.first, frame, self.index, self.side, self.target)
        self.window.append(state)
        if step == HORIZON and _settled(self.window):
            self.done, self.stage = True, 1
            return True
        return False


def prepare(a, scene, spec, folder):
    if spec not in CASES:
        # Runners may add family/source metadata to the canonical spec.
        if not any(all(spec.get(k) == ref[k] for k in ref) for ref in CASES):
            raise ValueError("unknown visual case")
    return Hover(a, scene, spec)


def verify(spec, record):
    frames = record["frames"]
    if len(frames) != HORIZON + 1 or [f["step"] for f in frames] != list(range(HORIZON + 1)):
        raise ValueError("incomplete visual trajectory")
    first = frames[0]
    binding = _binding(spec["task"], first)
    window = deque(maxlen=WINDOW)
    for frame in frames:
        state, error = _measurement(first, frame, *binding)
        window.append(state)
    success = _settled(window)
    if record["success"] != success or record["completed"] != int(success):
        raise ValueError("visual replay outcome disagrees with recorded stage")
    return dict(success=success, completed=int(success), summary=f"末帧悬停误差 {1000 * error:.1f} mm",
                hover_error_mm=error * 1000)
