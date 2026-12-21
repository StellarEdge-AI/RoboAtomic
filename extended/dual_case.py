"""Two open grippers rendezvous before a handoff. No object is transferred."""
from collections import deque
import math

import numpy as np
from scipy.spatial.transform import Rotation

from spatial.native import blue_cross_goal


TASK = "align_blocks"
TITLE = "双臂协调"
VARIANTS = ["left_receiver", "right_receiver"]
HORIZON = 64
WINDOW = 8
HEIGHT_M = .12
GAP_M = .12
RECEIVER_TOL_M = .025
RELATIVE_TOL_M = .020
STOP_TOL_M = .010
MIN_PROGRESS_M = .040
OPEN_M = .065
SIDES = ("left", "right")


def _hands(adapter):
    arms = adapter.state()["arms"]
    centers, apertures = {}, {}
    for arm in SIDES:
        pose = arms[arm]["ee_pose"]
        centers[arm] = (np.asarray(pose["position_m"], dtype=float)
                        + Rotation.from_quat(pose["quaternion_xyzw"]).apply([.1501, 0, 0]))
        fingers = np.asarray(arms[arm]["gripper"]["position_m"], dtype=float)
        if (centers[arm].shape != (3,) or fingers.shape != (2,) or
                not np.isfinite(centers[arm]).all() or not np.isfinite(fingers).all()):
            raise ValueError(f"invalid measured {arm} gripper state")
        apertures[arm] = float(np.abs(fingers).sum())
    return centers, apertures


def _goal(adapter, scene, layout, centers):
    """Bind one visible tabletop reference. Both role variants use exactly the same candidates."""
    errors = []
    table = scene.table(errors)
    objects = scene.objects(errors)
    if errors or not table or table.get("top_z_m") is None or not objects:
        raise ValueError(f"missing table or scene geometry: {errors}")
    obstacles = []
    for obj in objects:
        if any(obj.get(k) is None for k in ("bbox_local_min_m", "bbox_local_max_m", "position_m", "quaternion_xyzw")):
            raise ValueError(f"missing rendezvous clearance geometry for {obj['inst']}")
        obstacles.append((np.asarray(obj["position_m"]), Rotation.from_quat(obj["quaternion_xyzw"]).inv(),
                          np.asarray(obj["bbox_local_min_m"]), np.asarray(obj["bbox_local_max_m"])))

    def clear(point):
        for p, inverse, low, high in obstacles:
            local = inverse.apply(point - p)
            if np.linalg.norm(np.maximum(np.maximum(low - local, local - high), 0)) < .055:
                return False
        return True

    angle = math.tau * layout / 8
    center_x = (centers["left"][0] + centers["right"][0]) * .5
    # These central tabletop patches sit in the shared workspace between the two home positions.
    # Check both potential follower endpoints before selecting a receiver target.
    candidates = []
    for dx, dy in [(0., 0.), (0., -.045), (0., .045), (.045, 0.), (-.045, 0.),
                   (.045, -.05), (-.045, -.05), (.045, .05), (-.045, .05), (0., -.09)]:
        x = center_x + .025 * math.cos(angle) + dx
        y = -.12 + .025 * math.sin(angle) + dy
        goal = np.array([x, y, table["top_z_m"] + HEIGHT_M])
        if all(clear(goal + [shift, 0., 0.]) for shift in (-GAP_M, 0., GAP_M)):
            candidates.append((x, y))
    if not candidates:
        raise ValueError("no clear shared rendezvous endpoints")
    surface_hint = blue_cross_goal(adapter, scene, layout, candidates=candidates)
    return np.array([surface_hint[0], surface_hint[1], table["top_z_m"] + HEIGHT_M])


class Rendezvous:
    stages = ["rendezvous"]
    stage = 0

    def __init__(self, adapter, receiver, start, target):
        self.adapter = adapter
        self.receiver = receiver
        self.follower = "right" if receiver == "left" else "left"
        self.offset = np.array([GAP_M if receiver == "left" else -GAP_M, 0., 0.])
        self.goals = {receiver: target, self.follower: target + self.offset}
        self.starts = start
        self.initial_distance = {s: float(np.linalg.norm(start[s] - self.goals[s])) for s in SIDES}
        if min(self.initial_distance.values()) <= MIN_PROGRESS_M + RECEIVER_TOL_M + RELATIVE_TOL_M:
            raise ValueError("a hand begins within the rendezvous approach margin")
        self.recent = deque(maxlen=WINDOW - 1)
        self.first = dict(receiver=None, relative=None, joint_window=None)
        self.last_step = 0
        self.done = False

    def prompt(self):
        r, f = self.receiver, self.follower
        instructions = {
            r: "Move your open gripper over the blue cross and stop twelve centimeters above the table",
            f: f"Move your open gripper toward the {r} gripper and stop twelve centimeters to its {f}, at the same depth and height",
        }
        return ("Global Task: Bring the two open grippers together in position for a handoff.\n"
                f"Sub Task: Position the {r} gripper above the blue cross and align the {f} gripper beside it.\n"
                f"Atom Task: Left arm: {instructions['left']}; right arm: {instructions['right']}.")

    def observe(self, step):
        centers, apertures = _hands(self.adapter)
        receiver = centers[self.receiver]
        follower = centers[self.follower]
        distance = {s: float(np.linalg.norm(centers[s] - self.goals[s])) for s in SIDES}
        progress = {s: self.initial_distance[s] - distance[s] for s in SIDES}
        residual = follower - receiver - self.offset
        relative_error = float(np.linalg.norm(residual))
        receiver_ok = distance[self.receiver] <= RECEIVER_TOL_M
        relative_ok = relative_error <= RELATIVE_TOL_M
        both = (receiver_ok and relative_ok and min(progress.values()) >= MIN_PROGRESS_M
                and min(apertures.values()) >= OPEN_M)
        xyz = np.array([centers[s] for s in SIDES])
        window = [*self.recent, (both, xyz)]
        settled = (len(window) == WINDOW and all(ok for ok, _ in window)
                   and max(np.linalg.norm(pos - prior, axis=1).max()
                           for _, pos in window for _, prior in window) <= STOP_TOL_M)
        event = lambda name, ok: self.first[name] if self.first[name] is not None else (step if step > 0 and ok else None)
        return dict(step=step, receiver=self.receiver, stage=self.stage, tcp_m=xyz.tolist(),
                    pair_pose=[*xyz.ravel().tolist(), *self.goals["left"].tolist(), *self.goals["right"].tolist()],
                    left_open_mm=apertures["left"] * 1000, right_open_mm=apertures["right"] * 1000,
                    left_progress_mm=progress["left"] * 1000, right_progress_mm=progress["right"] * 1000,
                    receiver_error_mm=distance[self.receiver] * 1000, relative_error_mm=relative_error * 1000,
                    follower_error_mm=distance[self.follower] * 1000, relative_residual_mm=(1000 * residual).tolist(),
                    receiver_at_target=bool(receiver_ok), relative_aligned=bool(relative_ok),
                    both_at_target=bool(both), settled_window=bool(settled),
                    first_receiver_step=event("receiver", receiver_ok),
                    first_relative_step=event("relative", relative_ok),
                    first_joint_window_step=event("joint_window", settled))

    def advance(self, frame):
        step = frame["step"]
        if step == 0 and self.last_step == 0:
            return False
        if step != self.last_step + 1 or step > HORIZON:
            raise ValueError(f"non-contiguous rendezvous measurements at {step}")
        self.first = dict(receiver=frame["first_receiver_step"], relative=frame["first_relative_step"],
                          joint_window=frame["first_joint_window_step"])
        self.recent.append((frame["both_at_target"], np.asarray(frame["tcp_m"])))
        self.last_step = step
        self.done = bool(step == HORIZON and frame["settled_window"])
        return False


def prepare(a, scene, layout, variant, folder):
    if layout not in range(8) or variant not in VARIANTS:
        raise ValueError("unknown rendezvous layout or role")
    start, jaws = _hands(a)
    if min(jaws.values()) < OPEN_M or start["right"][0] - start["left"][0] < .32:
        raise ValueError("rendezvous needs two open, separated native-start grippers")
    return Rendezvous(a, variant.split("_")[0], start, _goal(a, scene, layout, start))
