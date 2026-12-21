"""A physical block handoff, observed independently from both grippers."""
from collections import deque
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


TASK = "build_tower"
TITLE = "双臂协调 · 持块交接"
CONTACT_KIND = "block"
VARIANTS = ("block_handoff",)
HORIZON = 128
SHARED_WINDOW = 3
TRANSFER_WINDOW = 8
APPROACH_M = .030
OPEN_M = .065
TABLE_CLEARANCE_M = .012
OTHER_CLEARANCE_M = .002
MAX_SLIP_M = .010
MAX_TWIST_DEG = 5.
ARMS = ("left", "right")


def _rotation_change(q1, q2):
    return math.degrees((Rotation.from_quat(q1).inv() * Rotation.from_quat(q2)).magnitude())


def _hand_pose(state):
    pose = state["ee_pose"]
    rot = Rotation.from_quat(pose["quaternion_xyzw"])
    tcp = np.asarray(pose["position_m"]) + rot.apply([.1501, 0., 0.])
    fingers = np.asarray(state["gripper"]["position_m"])
    if fingers.shape != (2,) or not np.isfinite(fingers).all() or not np.isfinite(tcp).all():
        raise ValueError("incomplete measured gripper pose")
    return tcp, rot, float(abs(fingers).sum())


def _aabb(p, rotation, low, high):
    low, high = np.asarray(low), np.asarray(high)
    midpoint = p + rotation.apply(.5 * (low + high))
    half = abs(rotation.as_matrix()) @ (.5 * (high - low))
    return midpoint - half, midpoint + half


def states(f):
    d, r = f["donor_contacts"], f["receiver_contacts"]
    if (len(d) != 3 or len(r) != 3 or
        any(type(n) is not int or n < 0 for n in (*d, *r)) or bool(d[2]) != bool(r[2])):
        raise ValueError("incomplete or inconsistent target contact observations")
    donor_held = d[0] > 0 and d[1] > 0
    receiver_held = r[0] > 0 and r[1] > 0
    clear = (not d[2] and f["bottom_clearance_m"] >= TABLE_CLEARANCE_M and
             (f["other_aabb_gap_m"] is None or f["other_aabb_gap_m"] >= OTHER_CLEARANCE_M))
    approach = (donor_held and clear and f["receiver_aperture_m"] >= OPEN_M
                and f["receiver_end_distance_m"] <= APPROACH_M)
    return dict(approached=approach, shared=donor_held and receiver_held and clear,
                in_hand=(donor_held or receiver_held) and not d[2],
                receiver_only=not (d[0] or d[1]) and receiver_held and clear and f["donor_aperture_m"] >= OPEN_M)


class Transfer:
    stages = ("offer_and_approach", "secure_with_both_hands", "release_and_hold")

    def __init__(self, donor, read=None):
        if donor not in ARMS:
            raise ValueError("unknown donor arm")
        self.donor = donor
        self.receiver = "right" if donor == "left" else "left"
        self.read = read
        self.stage = 0
        self.done = False
        self.last_step = 0
        self.approach_streak = 0
        self.shared_streak = 0
        self.first_shared_step = None
        self.first_transfer_step = None
        self.first_lost_hold_step = None
        self.relative_poses = deque(maxlen=TRANSFER_WINDOW)

    def prompt(self):
        d, r = self.donor, self.receiver
        if self.stage == 0:
            sub = f"Present the held block to the {r} gripper near the middle of the table."
            a = "Carry the held block toward the middle of the table, keeping it raised"
            b = "Move the open gripper to the exposed end of the held block on your side"
        elif self.stage == 1:
            sub = f"Secure the exposed end of the block in the {r} gripper before releasing it."
            a = "Hold the block steady in the air"
            b = "Close the gripper around the exposed end of the block"
        else:
            sub = f"Leave the block held in the {r} gripper above the table."
            a = "Open the gripper and let go of the block"
            b = "Keep holding the block steady above the table"
        atoms = {d: a, r: b}
        return (f"Global Task: Pass the rectangular block from the {d} gripper to the {r} gripper without putting it down.\n"
                f"Sub Task: {sub}\nAtom Task: Left arm: {atoms['left']}; right arm: {atoms['right']}.")

    def observe(self, step):
        frame = self.read(step)
        frame.update(stage=self.stage, **states(frame))
        return frame

    def advance(self, f):
        step = f["step"]
        if step == 0 and self.last_step == 0:
            return False
        if step != self.last_step + 1 or step > HORIZON or f["stage"] != self.stage:
            raise ValueError("transfer requires one contiguous measurement for each action")
        self.last_step = step
        observed = states(f)
        if not observed["in_hand"] and self.first_lost_hold_step is None:
            self.first_lost_hold_step = step
        self.approach_streak = self.approach_streak + 1 if observed["approached"] else 0
        self.shared_streak = self.shared_streak + 1 if observed["shared"] else 0
        if self.shared_streak >= SHARED_WINDOW and self.first_shared_step is None:
            self.first_shared_step = step
        old_stage = self.stage
        if self.stage == 0 and (self.approach_streak >= 2 or observed["shared"]):
            self.stage = 1
        elif self.stage == 1 and self.shared_streak >= SHARED_WINDOW:
            self.stage = 2

        valid = self.stage == 2 and observed["receiver_only"] and self.first_lost_hold_step is None
        if valid:
            self.relative_poses.append((f["target_in_receiver_m"], f["target_in_receiver_xyzw"]))
        else:
            self.relative_poses.clear()
        stable = False
        if len(self.relative_poses) == TRANSFER_WINDOW:
            p0, q0 = self.relative_poses[0]
            stable = all(math.dist(p0, p) <= MAX_SLIP_M and _rotation_change(q0, q) <= MAX_TWIST_DEG
                         for p, q in self.relative_poses)
        if stable and self.first_transfer_step is None:
            self.first_transfer_step = step
        if step == HORIZON and stable:
            self.stage = len(self.stages)
            self.done = True
        f.update(first_shared_step=self.first_shared_step, first_transfer_step=self.first_transfer_step,
                 first_lost_hold_step=self.first_lost_hold_step, stable_transfer_window=stable)
        return old_stage != self.stage


def prepare(a, scene, layout, variant, folder):
    from spatial.fixtures import binding, object_trial, physical_contacts
    from spatial.native import FRONT_DOTS, MARKERS

    if layout not in range(8) or variant not in VARIANTS:
        raise ValueError("unknown block handoff case")
    a.spatial_evidence = Path(folder)
    donor, _, block_observe, _ = object_trial(a, scene, dict(
        item="3.1", object="block", layout=layout, level="offset", task=TASK))
    receiver = "right" if donor == "left" else "left"
    # The spatial fixture draws its own placement goal. Handoff uses the
    # visible block and the other gripper as its references.
    MARKERS.clear()
    FRONT_DOTS.clear()
    block = binding(scene.objects([]), "block3")
    target = block["inst"]
    low, high = (np.asarray(block[k]) for k in ("bbox_local_min_m", "bbox_local_max_m"))
    center = (high + low) / 2
    span = high - low
    if span[0] < .085 or span[1] >= OPEN_M or span[0] < 1.4 * span[1]:
        raise ValueError("block long axis or aperture unsuitable for end grasp")
    table = scene.table([])["top_z_m"]
    receiver_contacts = physical_contacts(a, target, receiver, None)
    first = block_observe(0)
    receiver_tcp, _, _ = _hand_pose(a.state()["arms"][receiver])
    local_tcp = Rotation.from_quat(first["target_quaternion_xyzw"]).inv().apply(
        receiver_tcp - first["target_world_m"])
    sign = 1 if local_tcp[0] >= center[0] else -1
    end = center + [sign * .36 * span[0], 0., 0.]

    def read(step):
        native = block_observe(step)
        pos = np.asarray(native["target_world_m"])
        rot = Rotation.from_quat(native["target_quaternion_xyzw"])
        corners_lo, corners_hi = _aabb(pos, rot, low, high)
        errors = []
        others = [ob for ob in scene.objects(errors) if ob["inst"] != target]
        if errors:
            raise ValueError(f"incomplete handoff participant geometry: {errors}")
        gaps = []
        for obj in others:
            o_lo, o_hi = _aabb(obj["position_m"], Rotation.from_quat(obj["quaternion_xyzw"]),
                              obj["bbox_local_min_m"], obj["bbox_local_max_m"])
            gaps.append(float(np.linalg.norm(np.maximum(0., np.maximum(o_lo - corners_hi, corners_lo - o_hi)))))
        arms = a.state()["arms"]
        dpos, _, dwidth = _hand_pose(arms[donor])
        rpos, rrot, rwidth = _hand_pose(arms[receiver])
        end_world = pos + rot.apply(end)
        positions = {donor: dpos, receiver: rpos}
        return dict(step=step, donor=donor, receiver=receiver,
                    target_label=block["name"], target_instance=target, target_model_id=block["model_id"],
                    target_world_m=pos.tolist(), target_quaternion_xyzw=rot.as_quat().tolist(),
                    receiver_end_local_m=end.tolist(), receiver_end_world_m=end_world.tolist(),
                    receiver_end_distance_m=float(np.linalg.norm(rpos - end_world)),
                    donor_contacts=native["contacts"], receiver_contacts=receiver_contacts(),
                    bottom_clearance_m=float(corners_lo[2] - table), other_aabb_gap_m=min(gaps, default=None),
                    donor_aperture_m=dwidth, receiver_aperture_m=rwidth,
                    target_in_receiver_m=rrot.inv().apply(pos - rpos).tolist(),
                    target_in_receiver_xyzw=(rrot.inv() * rot).as_quat().tolist(),
                    pair_pose=[*pos.tolist(), *positions["left"].tolist(), *positions["right"].tolist(),
                               *end_world.tolist()])

    case = Transfer(donor, read)
    start = case.observe(0)
    if not (start["donor_contacts"][0] and start["donor_contacts"][1] and not start["donor_contacts"][2]
            and not any(start["receiver_contacts"]) and start["receiver_aperture_m"] >= OPEN_M
            and start["bottom_clearance_m"] >= TABLE_CLEARANCE_M and start["receiver_end_distance_m"] > APPROACH_M):
        raise ValueError("handoff must start with the donor alone holding the raised block")
    return case
