"""Closed-loop camera robustness on an open-gripper approach to the leftmost bowl."""
from math import dist, isfinite

import numpy as np


TASK = "stack_bowls"
TITLE = "视觉变化鲁棒性"
VARIANTS = ["control", "exposure_low", "warm_white_balance"]
HORIZON = 64
WINDOW = 8
TASK_BLOCK = (
    "Global Task: Stack the three bowls together.\n"
    "Sub Task: Approach the bowl on the left with the left gripper open before manipulating it.\n"
    "Atom Task: left arm: Move the open gripper toward the bowl on the left side of the table."
)

# The manipulation is in the delivered RGB stream. Applying gain to linear
# light before sRGB encoding makes -1 EV a halving of irradiance.
def _rgb_lut(gains):
    srgb = np.arange(256, dtype=np.float64)[:, None] / 255
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    gained = np.clip(linear * gains, 0, 1)
    encoded = np.where(gained <= .0031308, 12.92 * gained, 1.055 * gained ** (1 / 2.4) - .055)
    return np.rint(encoded * 255).astype(np.uint8)


RGB_GAINS = {"control": (1., 1., 1.), "exposure_low": (.5, .5, .5),
             "warm_white_balance": (1.25, 1., .72)}
_LUT = {key: _rgb_lut(gains) for key, gains in RGB_GAINS.items() if key != "control"}
_CHANNELS = np.arange(3)


def transform(imgs, variant):
    """Transform all camera views once, before replay capture and policy history storage."""
    if variant not in RGB_GAINS or not imgs:
        raise ValueError("unknown visual variant or empty observation")
    out = {}
    for name, rgb in imgs.items():
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError(f"expected RGB8 camera image for {name}, got {rgb.shape} {rgb.dtype}")
        out[name] = rgb if variant == "control" else _LUT[variant][rgb, _CHANNELS]
    return out


def _point(values):
    if len(values) != 3 or not all(isfinite(x) for x in values):
        raise ValueError("missing or nonfinite world position")
    return [float(x) for x in values]


class VisualApproach:
    stages = ["approach"]

    def __init__(self, adapter, scene):
        self.adapter = adapter
        self.scene = scene
        self.stage = 0
        self.done = False
        self.streak = 0
        self.last_step = None
        self.start_bowls, self.start_hands, self.start_jaws, self.identities, self.instances = self._measure()
        ranked = sorted(self.start_bowls, key=lambda name: self.start_bowls[name][0])
        if len(ranked) != 3 or self.start_bowls[ranked[1]][0] - self.start_bowls[ranked[0]][0] < .020:
            raise ValueError("leftmost of three bowls is not uniquely grounded at handoff")
        if self.start_jaws["left"] < .065:
            raise ValueError("left gripper is not open at handoff")
        self.target = ranked[0]
        self.start_distance = dist(self.start_hands["left"], self.start_bowls[self.target])
        if self.start_distance <= .030:
            raise ValueError("target too close at handoff for a 30 mm approach")

    def _measure(self):
        errors = []
        objects = self.scene.objects(errors)
        if errors:
            raise ValueError(f"incomplete scene poses: {errors}")
        bowl_rows = [o for o in objects if o["category"] in ("bowl", "wine_bowl")]
        # Native instance suffixes change on resets. Labelled bowl0, bowl1,
        # bowl2 refer to the same layout slots across runs.
        bowls = {o["name"]: _point(o["centroid_m"]) for o in bowl_rows}
        identities = sorted((o["name"], str(o["category"]), str(o["model_id"])) for o in bowl_rows)
        instances = {o["name"]: o["inst"] for o in bowl_rows}
        if len(bowls) != len(identities) or len(set(instances.values())) != len(identities):
            raise ValueError("duplicate bowl label or instance")
        robot = self.scene.robot(self.adapter.state())
        hands = {arm: _point(robot[arm]["grasp_center_m"]) for arm in ("left", "right")}
        jaws = {}
        for arm in hands:
            positions = robot[arm]["gripper_position_m"]
            if len(positions) != 2 or not all(isfinite(v) for v in positions):
                raise ValueError("invalid gripper aperture")
            jaws[arm] = sum(abs(float(v)) for v in positions)
        return bowls, hands, jaws, identities, instances

    def prompt(self):
        return TASK_BLOCK

    def observe(self, step):
        bowls, hands, jaws, identities, instances = self._measure()
        if identities != self.identities or instances != self.instances:
            raise ValueError("bowl identity changed during rollout")
        # Refer to the goal at handoff so knocking a bowl closer never earns
        # progress. Its live distance and the other bowls' drift are also kept.
        distance = dist(hands["left"], self.start_bowls[self.target])
        progress_mm = 1000 * (self.start_distance - distance)
        drift_mm = 1000 * max(dist(bowls[k], self.start_bowls[k]) for k in bowls)
        pose = [*hands["left"], *hands["right"]]
        for k in sorted(bowls):
            pose.extend(bowls[k])
        return dict(step=step, pair_pose=pose, target=self.target, bowl_ids=identities,
                    target_instance=instances[self.target],
                    left_aperture_mm=jaws["left"] * 1000, right_aperture_mm=jaws["right"] * 1000,
                    progress_mm=progress_mm, distance_mm=1000 * distance, bowl_drift_mm=drift_mm,
                    live_distance_mm=1000 * dist(hands["left"], bowls[self.target]),
                    goal=progress_mm >= 30 and jaws["left"] >= .065 and drift_mm <= 10)

    def advance(self, frame):
        step = frame["step"]
        if self.last_step is None:
            if step not in (0, 1):
                raise ValueError("missing visual rollout start")
        elif step != self.last_step + 1:
            raise ValueError("nonconsecutive visual rollout")
        if step > HORIZON:
            raise ValueError("visual horizon exceeded")
        self.last_step = step
        if step == 0:
            return False
        self.streak = self.streak + 1 if frame["goal"] else 0
        if step == HORIZON and self.streak >= WINDOW:
            self.stage = len(self.stages)
            self.done = True
            return True
        return False


def prepare(a, scene, layout, variant, folder):
    if layout not in range(8) or variant not in VARIANTS:
        raise ValueError("unknown layout or visual condition")
    return VisualApproach(a, scene)
