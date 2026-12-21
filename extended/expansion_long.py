"""Six native-scene manipulation chains. All distances below are in metres."""
from itertools import combinations, product
from math import dist

import numpy as np
from scipy.spatial.transform import Rotation


HORIZON = 192
CONTACT_KIND = "block"  # the shared reporter instruments rigid roots and both fingers

RECIPES = {
    "push_T": ("滑动 T 形块、对准并撤手", 6, ("approach", "push", "align_and_withdraw")),
    "stack_blocks_by_language": ("选取相邻方块并堆叠", 6, ("approach", "lift", "stack_and_release")),
    "deposit_coin": ("取出硬币并朝存钱罐运送", 6, ("approach", "lift", "carry_toward_bank")),
    "put_bottles_into_dustbin": ("拿起瓶子、移至桶口并投入", 6, ("approach", "lift", "above_bin", "drop_inside")),
    "arrange_largest_number": ("取最大数字并放在第一张垫上", 5, ("approach", "lift", "place_and_release")),
    "play_Xylophone": ("取槌、敲击木琴并回弹", 5, ("approach", "lift", "tap", "rebound")),
}
CASES = [dict(id=f"long-{task.lower()}-{layout}", task=task, layout=layout, label=label, group=task)
         for task, (label, count, stages) in RECIPES.items() for layout in range(count)]


def _center(obj):
    return np.asarray(obj["centroid_m"], dtype=float)


def _unique(rows, category):
    found = [o for o in rows if o["category"] == category]
    if len(found) != 1:
        raise ValueError(f"expected one {category}, found {len(found)}")
    return found[0]


def _select(task, rows):
    if task == "stack_blocks_by_language":
        cubes = [o for o in rows if o["category"] == "cube"]
        pairs = sorted(combinations(cubes, 2), key=lambda pair: dist(*map(_center, pair)))
        if len(pairs) < 2 or dist(*map(_center, pairs[1])) - dist(*map(_center, pairs[0])) < .002:
            raise ValueError("ambiguous nearest pair of cubes")
        target, dest = sorted(pairs[0], key=lambda o: _center(o)[0])
        if _center(dest)[0] - _center(target)[0] < .002:
            raise ValueError("cubes do not have distinct left/right positions")
        return target, dest, "the left cube of the two cubes closest to one another", "the other cube of that pair"
    if task == "put_bottles_into_dustbin":
        dest = _unique(rows, "dustbin")
        bottles = sorted((o for o in rows if o["category"] == "bottle"),
                         key=lambda o: np.linalg.norm((_center(o) - _center(dest))[:2]))
        if not bottles:
            raise ValueError("no bottle beside the bin")
        if len(bottles) > 1:
            d = [np.linalg.norm((_center(b) - _center(dest))[:2]) for b in bottles[:2]]
            if d[1] - d[0] < .002:
                raise ValueError("ambiguous bottle closest to the bin")
        return bottles[0], dest, "the bottle closest to the trash bin", "the trash bin"
    if task == "arrange_largest_number":
        # RoboDojo encodes the displayed digit as the units place of its asset ID.
        def digit(obj):
            return int(obj["model_id"]) % 10
        digits = sorted((o for o in rows if o["category"] == "number"), key=digit, reverse=True)
        mats = sorted((o for o in rows if o["category"] == "cube_cushion"), key=lambda o: _center(o)[0])
        if len(digits) < 2 or len(mats) < 2 or digit(digits[0]) == digit(digits[1]):
            raise ValueError("highest digit or leftmost square mat not uniquely bound")
        if _center(mats[1])[0] - _center(mats[0])[0] < .002:
            raise ValueError("ambiguous mat order")
        return digits[0], mats[0], f"the digit {digit(digits[0])}", "the leftmost square mat"
    categories = {"push_T": ("t", "t_cushion", "the movable T-shaped block", "the T-shaped outline"),
                  "deposit_coin": ("coin", "piggy_bank", "the upright coin", "the piggy bank"),
                  "play_Xylophone": ("mallet", "xylophone", "the mallet", "the xylophone")}
    obj, dst, name, where = categories[task]
    return _unique(rows, obj), _unique(rows, dst), name, where


def _instructions(task, obj, dest):
    plans = {
        "push_T": (f"Slide {obj} onto {dest}, align its arms with the outline, and withdraw.",
                   [f"Move the gripper alongside {obj}.", f"Push {obj} along the table toward {dest}.",
                    f"Finish sliding and turning {obj} to match {dest}, then move your hand clear."]),
        "stack_blocks_by_language": (f"Stack {obj} on top of {dest} and leave it there.",
                    [f"Approach {obj} with the gripper open.", f"Grasp {obj} and lift it off the table.",
                     f"Set the held cube on top of {dest} and release it."]),
        "deposit_coin": (f"Lift {obj} out of its stand, then carry it six centimeters toward {dest}.",
                    [f"Approach {obj} in its stand with the gripper open.", "Grasp the coin and lift it clear of its stand.",
                     f"Carry the raised coin at least six centimeters toward {dest} and keep holding it."]),
        "put_bottles_into_dustbin": (f"Pick up {obj} and put it inside {dest}.",
                    [f"Approach {obj} with the gripper open.", "Grasp the bottle and lift it off the table.",
                     f"Carry the bottle above the opening of {dest}.", "Release the bottle so it drops into the bin."]),
        "arrange_largest_number": (f"Place {obj} on {dest} as the leading digit of the number.",
                    [f"Approach {obj} with the gripper open.", f"Pick up {obj} and lift it clear of the table.",
                     f"Place the digit flat on {dest} and open your gripper."]),
        "play_Xylophone": (f"Pick up {obj}, tap {dest} once and lift the mallet clear again.",
                    [f"Approach {obj} with the gripper open.", "Grasp the mallet and lift it from its stand.",
                     f"Bring the held mallet down to tap {dest}.", "Lift the mallet clear again while retaining your grasp."]),
    }
    return plans[task]


def _orientation(q):
    v = np.asarray(q, dtype=float)
    if v.shape != (4,) or not np.isfinite(v).all() or not .995 < np.linalg.norm(v) < 1.005:
        raise ValueError("invalid rigid orientation")
    return Rotation.from_quat(v)


def _geometry(obj):
    keys = ("centroid_m", "position_m", "quaternion_xyzw", "bbox_local_min_m", "bbox_local_max_m", "bottom_z_m", "top_z_m")
    g = {k: obj[k] for k in keys}
    if not all(np.isfinite(g[k]).all() for k in keys):
        raise ValueError("nonfinite target geometry")
    lo, hi = np.array(g["bbox_local_min_m"]), np.array(g["bbox_local_max_m"])
    if lo.shape != (3,) or hi.shape != (3,) or min(hi - lo) <= 0:
        raise ValueError("invalid native object bounds")
    _orientation(g["quaternion_xyzw"])
    return g


def _local(g, p):
    return _orientation(g["quaternion_xyzw"]).inv().apply(np.asarray(p) - g["position_m"])


def _from_surface(g, p):
    local = _local(g, p)
    return np.linalg.norm(np.maximum(np.maximum(g["bbox_local_min_m"] - local, local - g["bbox_local_max_m"]), 0))


def _over_destination(target, dest, margin=.001):
    lo, hi = target["bbox_local_min_m"], target["bbox_local_max_m"]
    corners = list(product(*zip(lo, hi)))
    world = _orientation(target["quaternion_xyzw"]).apply(corners) + target["position_m"]
    xy = _local(dest, world)[:, :2]
    return (np.all(xy >= np.array(dest["bbox_local_min_m"][:2]) + margin)
            and np.all(xy <= np.array(dest["bbox_local_max_m"][:2]) - margin))


def _passed(task, name, first, f, previous):
    target, dest, initial = f["object_pose"], f["destination_pose"], first["object_pose"]
    hand = f["pair_pose"][:3] if f["arm"] == "left" else f["pair_pose"][3:6]
    gap = _from_surface(target, hand)
    center, dst = _center(target), _center(dest)
    xy = np.linalg.norm((center - dst)[:2])
    init_xy = np.linalg.norm((_center(initial) - _center(first["destination_pose"]))[:2])
    height = target["bottom_z_m"] - initial["bottom_z_m"]
    finger1, finger2, on_dest = f["contact_counts"]
    holding = finger1 > 0 and finger2 > 0
    released = not finger1 and not finger2 and f["jaw_m"] >= .055
    moved_ref = dist(_center(first["destination_pose"]), dst)
    if moved_ref > .020:
        return False
    if name == "approach":
        return gap <= .035 and (task == "push_T" or f["jaw_m"] >= .055) and dist(center, _center(initial)) <= .020
    if name == "lift":
        return holding and height >= .025
    if name == "push":
        return bool((finger1 or finger2) and init_xy - xy >= .025 and abs(height) <= .015)
    if name == "align_and_withdraw":
        angular = (_orientation(target["quaternion_xyzw"]).inv() * _orientation(dest["quaternion_xyzw"])).magnitude()
        return xy <= .018 and angular <= np.deg2rad(15) and abs(height) <= .015 and gap >= .040 and not (finger1 or finger2)
    if name == "stack_and_release":
        return released and bool(on_dest) and xy <= .012 and abs(target["bottom_z_m"] - dest["top_z_m"]) <= .010
    if name == "place_and_release":
        return (released and bool(on_dest) and _over_destination(target, dest)
                and abs(target["bottom_z_m"] - dest["top_z_m"]) <= .010)
    if name == "carry_toward_bank":
        return holding and height >= .025 and init_xy - xy >= .060
    if name == "above_bin":
        return holding and _over_destination(target, dest, .005) and target["bottom_z_m"] >= dest["top_z_m"] + .005
    if name == "drop_inside":
        return (released and bool(on_dest) and _over_destination(target, dest, .002)
                and dest["bottom_z_m"] <= target["bottom_z_m"] and center[2] < dest["top_z_m"] - .025)
    if name == "tap":
        prior = [p["object_pose"]["bottom_z_m"] for p in previous[-8:]]
        return holding and bool(on_dest) and prior and max(prior) - target["bottom_z_m"] >= .004
    if name == "rebound":
        return holding and not on_dest and target["bottom_z_m"] >= dest["top_z_m"] + .018
    raise ValueError("unknown stage")


def _stable(history):
    start = history[0]["object_pose"]
    return all(dist(_center(start), _center(f["object_pose"])) <= .010 and
               (_orientation(start["quaternion_xyzw"]).inv() * _orientation(f["object_pose"]["quaternion_xyzw"])).magnitude()
               <= np.deg2rad(8) for f in history)


class _Phases:
    def __init__(self, task, first):
        self.task, self.first = task, first
        self.stages = RECIPES[task][2]
        self.stage, self.streak, self.done = 0, 0, False
        self.history = [first]

    def advance(self, frame):
        if (self.done or frame["step"] != self.history[-1]["step"] + 1 or frame["stage"] != self.stage or
                any(frame[k] != self.first[k] for k in ("arm", "target", "target_instance", "target_category",
                      "destination", "destination_instance", "destination_category"))):
            raise ValueError("stage sequence, temporal index or physical binding changed")
        if not isinstance(frame["jaw_m"], (int, float)) or not 0 <= frame["jaw_m"] <= .15:
            raise ValueError("invalid observed gripper opening")
        if len(frame["contact_counts"]) != 3 or any(type(x) is not int or x < 0 for x in frame["contact_counts"]):
            raise ValueError("missing finger / destination contact observations")
        name = self.stages[self.stage]
        ok = _passed(self.task, name, self.first, frame, self.history)
        self.history.append(frame)
        self.streak = self.streak + 1 if ok else 0
        final = self.stage == len(self.stages) - 1
        window = 8 if final else (1 if name == "tap" else 3)
        if self.streak < window or (final and not _stable(self.history[-window:])):
            return False
        self.stage += 1
        self.streak, self.done = 0, final
        return True


class Chain(_Phases):
    def __init__(self, adapter, scene, task):
        from spatial.fixtures import physical_contacts
        self.adapter, self.scene = adapter, scene
        rows = self._objects()
        obj, dest, obj_label, dest_label = _select(task, rows)
        if obj["type"] != "rigid" or obj["inst"] == dest["inst"]:
            raise ValueError("target must be a separately bound native rigid body")
        self.identities = dict(target=obj["name"], target_instance=obj["inst"], target_category=obj["category"],
                               destination=dest["name"], destination_instance=dest["inst"], destination_category=dest["category"])
        self.names = obj_label, dest_label
        robot = scene.robot(adapter.state())
        self.arm = min(("left", "right"), key=lambda s: dist(robot[s]["grasp_center_m"], _center(obj)))
        self.contacts = physical_contacts(adapter, obj["inst"], self.arm, dest["inst"])
        self.stage = 0
        first = self.observe(0)
        super().__init__(task, first)

    def _objects(self):
        errors = []
        rows = self.scene.objects(errors)
        if errors:
            raise ValueError(str(errors))
        return rows

    def prompt(self):
        global_text, atoms = _instructions(self.task, *self.names)
        action = atoms[min(self.stage, len(atoms) - 1)]
        sub = global_text if len(atoms) == 1 else (f"Get into position to manipulate {self.names[0]}." if self.stage == 0
              else f"Manipulate {self.names[0]} to complete the requested operation.")
        left = action if self.arm == "left" else "Keep still."
        right = action if self.arm == "right" else "Keep still."
        return f"Global Task: {global_text}\nSub Task: {sub}\nAtom Task: Left arm: {left.rstrip('.')}; right arm: {right}"

    def observe(self, step):
        by_id = {o["inst"]: o for o in self._objects()}
        obj = by_id[self.identities["target_instance"]]
        dest = by_id[self.identities["destination_instance"]]
        for role, row in (("target", obj), ("destination", dest)):
            if (row["name"], row["category"]) != (self.identities[role], self.identities[role + "_category"]):
                raise ValueError("semantic binding changed within rollout")
        robot = self.scene.robot(self.adapter.state())
        pose = [v for s in ("left", "right") for v in robot[s]["grasp_center_m"]]
        pose += list(obj["centroid_m"]) + list(dest["centroid_m"])
        return dict(step=step, stage=self.stage, arm=self.arm, **self.identities, pair_pose=pose,
                    jaw_m=float(np.abs(robot[self.arm]["gripper_position_m"]).sum()),
                    object_pose=_geometry(obj), destination_pose=_geometry(dest), contact_counts=self.contacts())


def prepare(a, scene, spec, folder):
    if spec not in CASES and not any(all(spec.get(k) == c[k] for k in ("id", "task", "layout")) for c in CASES):
        raise ValueError("unknown long case")
    return Chain(a, scene, spec["task"])


def verify(spec, record):
    frames = record["frames"]
    if not frames or frames[0]["step"] != 0 or frames[0]["stage"] != 0:
        raise ValueError("invalid first observer frame")
    tracker = _Phases(spec["task"], frames[0])
    changes = []
    for frame in frames[1:]:
        if tracker.advance(frame):
            changes.append(dict(step=frame["step"], stage=tracker.stage))
    if changes != record["changes"] or (tracker.done, tracker.stage) != (record["success"], record["completed"]):
        raise ValueError("independent stage replay disagrees with recorded outcome")
    return dict(success=tracker.done, completed=tracker.stage,
                summary=f"{tracker.stage}/{len(tracker.stages)} 阶段")
