"""Observer-gated, uninterrupted transport, lowering, release and withdrawal."""
from collections import deque
import math
from pathlib import Path

import numpy as np


TASK = "build_tower"
TITLE = "长程执行与阶段衔接"
VARIANTS = ("held_block",)
CONTACT_KIND = "block"
STAGES = ("transport", "lower", "release", "withdraw")
WINDOWS = (3, 3, 3, 8)

GLOBAL = ("Place the rectangular block flat inside the blue outline on the table, "
          "then move the gripper clear of the block.")
SUBTASKS = (
    "Bring the held block above the blue outline.",
    "Set the block down flat and aligned inside the blue outline.",
    "Set the block down flat and aligned inside the blue outline.",
    "Move the open gripper away while keeping the block in place.",
)
ATOMS = (
    "Carry the block horizontally above the center of the blue outline. Keep holding it.",
    "Lower the block flat to the table surface inside the blue outline. Keep holding it.",
    "Open the gripper to release the block in place.",
    "Move the open gripper upward and away from the block.",
)


def angle_change_deg(q1, q2):
    a, b = np.asarray(q1), np.asarray(q2)
    cosine = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return math.degrees(2 * math.acos(np.clip(cosine, 0., 1.)))


class LongCase:
    stages = STAGES

    def __init__(self, arm, read):
        self.arm = arm
        self.read = read
        self.stage = 0
        self.done = False
        self._last_step = 0
        self._streak = 0
        self._release_tcp_z = None
        self._stable_poses = deque(maxlen=WINDOWS[-1])

    def prompt(self):
        i = min(self.stage, len(self.stages) - 1)
        left = ATOMS[i] if self.arm == "left" else "Keep still."
        right = ATOMS[i] if self.arm == "right" else "Keep still."
        return (f"Global Task: {GLOBAL}\nSub Task: {SUBTASKS[i]}\n"
                f"Atom Task: Left arm: {left.rstrip('.')}; right arm: {right}")

    def observe(self, step):
        f = self.read(step)
        xy = math.hypot(f["x_mm"], f["y_mm"])
        aligned = xy <= 15. and f["region"] and f["tilt_deg"] <= 7.5 and f["yaw_error_deg"] <= 10.
        down = aligned and -4. <= f["z_mm"] <= 8.
        placed = down and f["detached"] and f["supported"]
        retract = (None if self._release_tcp_z is None
                   else 1000 * (f["tcp_world_m"][2] - self._release_tcp_z))
        f.update(stage=self.stage, stage_name=self.stages[min(self.stage, len(self.stages) - 1)],
                 xy_mm=xy, aligned=aligned, lowered=down, placed=placed, retract_mm=retract)
        return f

    def advance(self, f):
        step = f["step"]
        if step == 0 and self._last_step == 0:
            return False
        if self.done or step != self._last_step + 1 or f["stage"] != self.stage:
            raise ValueError("long-horizon observer requires one new native frame per action")
        self._last_step = step
        if self.stage == 0:
            passed = f["xy_mm"] <= 15. and f["z_mm"] >= 18. and f["held"] and not f["supported"]
        elif self.stage == 1:
            passed = f["lowered"] and f["held"]
        elif self.stage == 2:
            passed = f["placed"] and f["jaw_m"] >= .055
        else:
            passed = (f["placed"] and f["jaw_m"] >= .055 and f["retract_mm"] >= 35.
                      and f["tcp_above_block_top_mm"] >= 20.)
            if not passed:
                self._stable_poses.clear()
            else:
                self._stable_poses.append((f["target_world_m"], f["target_quaternion_xyzw"]))
                if len(self._stable_poses) == WINDOWS[-1]:
                    p0, q0 = self._stable_poses[0]
                    if all(math.dist(p0, p) <= .010 and angle_change_deg(q0, q) <= 5.
                           for p, q in self._stable_poses):
                        self.stage += 1
                        self.done = True
                        return True
            return False
        self._streak = self._streak + 1 if passed else 0
        if self._streak < WINDOWS[self.stage]:
            return False
        if self.stage == 2:
            self._release_tcp_z = f["tcp_world_m"][2]
        self._streak = 0
        self.stage += 1
        return True


def prepare(a, scene, layout, variant, folder):
    from scipy.spatial.transform import Rotation
    from spatial.fixtures import binding, object_trial
    from spatial.native import tcp

    if variant not in VARIANTS or layout not in range(8):
        raise ValueError("unknown long-horizon case")
    a.spatial_evidence = Path(folder)
    arm, _, observe, _ = object_trial(a, scene, dict(
        item="3.1", object="block", layout=layout, level="offset", task=TASK))
    block = binding(scene.objects([]), "block3")
    lo, hi = block["bbox_local_min_m"], block["bbox_local_max_m"]
    corners = np.asarray([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])

    def read(step):
        f = observe(step)
        position = f["target_world_m"]
        local = Rotation.from_quat(f["target_quaternion_xyzw"]).apply(corners)
        top = position[2] + local[:, 2].max()
        hand, _ = tcp(a, arm)
        jaw = sum(abs(x) for x in a.state()["arms"][arm]["gripper"]["position_m"])
        f.update(arm=arm, target=block["inst"], tcp_world_m=hand.tolist(), jaw_m=float(jaw),
                 tcp_above_block_top_mm=float(1000 * (hand[2] - top)),
                 pair_pose=list(position) + hand.tolist() + list(f["reference_world_m"]))
        return f

    initial = read(0)
    if (not initial["held"] or initial["supported"] or
        math.hypot(initial["x_mm"], initial["y_mm"]) <= 15. or initial["z_mm"] < 18.):
        raise ValueError("initial block must be held off the table outside the transport target")
    return LongCase(arm, read)
