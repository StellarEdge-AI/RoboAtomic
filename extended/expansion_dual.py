"""Coordinated approaches in seven native tasks, with geometry-recorded targets."""
from collections import deque
from math import dist, isfinite


HORIZON = 64
SIDES = ("left", "right")
OPEN_M = .065
HEIGHT_M = .060
GOAL_M = .055
HOLD_M = .015
DRIFT_M = .012
WINDOW = 8
SYNC_STEPS = 12


# A selector is (visible target description, categories, spatial rank).
# Empty categories selects the loose rigid tools, excluding their toolbox.
RECIPES = {
    "sweep_blocks": ("同步接近扫帚与簸箕", "together",
        ("the broom", ("broom",), "unique"), ("the dustpan", ("broom_shovel",), "unique"), (0, 2, 4, 6)),
    "cover_blocks": ("同步接近积木与杯子", "together",
        ("the leftmost block", ("cube",), "left"), ("the rightmost cup", ("cup",), "right"), (1, 3, 5, 7)),
    "pour_by_language": ("先对准碗，再对准酒瓶", "left_first",
        ("the leftmost bowl", ("wine_bowl","bowl"), "left"),
        ("the rightmost bottle", ("wine_bottle",), "right"), (0, 3, 6)),
    "insert_tubes": ("先对准试管，再对准试管架", "right_first",
        ("the test tube rack", ("test_tube_slot",), "unique"),
        ("the rightmost test tube", ("test_tube",), "right"), (1, 4, 7)),
    "fill_pen_holder": ("先对准笔筒，再对准笔", "left_first",
        ("the pen holder", ("pen_holder",), "unique"),
        ("the rightmost pen", ("pen", "oil_pen"), "right"), (0, 2, 4, 6)),
    "store_tools_in_toolbox": ("左臂守位、右臂接近工具", "left_stays",
        None, ("the rightmost loose tool", (), "right"), (1, 3, 5, 7)),
    "hang_mugs": ("右臂守位、左臂接近杯子", "right_stays",
        ("the leftmost mug", ("mug",), "left"), None, (0, 2, 1, 6)),
}
CASES = [
    dict(id=f"dual-{task}-{layout}", task=task, layout=layout, label=label, group=task)
    for task, (label, _, _, _, layouts) in RECIPES.items() for layout in layouts
]


def _xyz(values):
    if len(values) != 3 or not all(isfinite(x) for x in values):
        raise ValueError("invalid native xyz")
    return [float(x) for x in values]


def select(rows, rule):
    if rule is None:
        return None
    _, categories, rank = rule
    if categories:
        candidates = [r for r in rows if r["category"] in categories]
    else:
        candidates = [r for r in rows if r["type"] == "rigid" and r["category"] != "toolbox"]
    if not candidates:
        raise ValueError(f"missing target {rule[0]}")
    if rank == "unique":
        if len(candidates) != 1:
            raise ValueError(f"ambiguous target {rule[0]}")
        return candidates[0]
    ordered = sorted(candidates, key=lambda r:r["centroid_m"][0], reverse=rank == "right")
    if len(ordered) > 1 and abs(ordered[1]["centroid_m"][0]-ordered[0]["centroid_m"][0]) < .002:
        raise ValueError(f"ambiguous horizontal ordering for {rule[0]}")
    return ordered[0]


def read_targets(rows, rules):
    targets = [select(rows, rule) for rule in rules]
    ids, points, goals = [], [], []
    for r in targets:
        if r is None:
            ids.append(None)
            points.append(None)
            goals.append(None)
            continue
        if not all(r.get(k) is not None for k in ("inst", "name", "category", "model_id", "top_z_m")):
            raise ValueError("incomplete target binding")
        ids.append([str(r[k]) for k in ("inst","name","category","model_id")])
        p = _xyz(r["centroid_m"])
        points.append(p)
        goals.append(_xyz([p[0],p[1],float(r["top_z_m"])+HEIGHT_M]))
    if all(ids) and ids[0][0] == ids[1][0]:
        raise ValueError("both arm roles bound to one instance")
    return ids,points,goals


def stage_names(mode):
    if mode.endswith("_first"):
        return ["position_leader", "position_follower"]
    return ["approach_together" if mode == "together" else "approach_and_hold"]


def task_prompt(task, stage):
    _, mode, left, right, _ = RECIPES[task]
    rules = [left, right]
    moves = [f"hover six centimeters above {r[0]} with your gripper open" if r else "" for r in rules]
    global_task = {
        "sweep_blocks":"Prepare both hands to sweep the blocks with the broom and dustpan.",
        "cover_blocks":"Prepare a block and a cup for covering the block.",
        "pour_by_language":"Prepare the bowl and bottle for pouring.",
        "insert_tubes":"Prepare a test tube and its rack for insertion.",
        "fill_pen_holder":"Prepare the pen holder and a pen for loading.",
        "store_tools_in_toolbox":"Prepare to pick a loose tool for storage in the toolbox.",
        "hang_mugs":"Prepare to pick a mug for hanging on the holder.",
    }[task]
    sub = "Bring both open grippers to their assigned targets at the same time and hold them there."
    if mode.endswith("_first"):
        first = SIDES.index(mode.split("_")[0])
        follower = 1-first
        sub = f"First position the {SIDES[first]} hand. Once it arrives, keep it in place while positioning the {SIDES[follower]} hand."
        if stage == 0:
            moves[follower] = "stay open at your starting position until the other gripper arrives"
        else:
            moves[first] = f"keep hovering above {rules[first][0]} with your gripper open"
    elif mode.endswith("_stays"):
        fixed = SIDES.index(mode.split("_")[0])
        moves[fixed] = "stay open at your starting position for the entire approach"
        sub = f"Keep the {SIDES[fixed]} hand still while positioning the {SIDES[1-fixed]} hand above its target."
    return (f"Global Task: {global_task}\nSub Task: {sub}\n"
            f"Atom Task: Left arm: {moves[0]}; right arm: {moves[1]}.")


class State:
    """Score chronological native hand/object positions, with uninterrupted role guards."""

    def __init__(self, spec, first):
        self.mode = RECIPES[spec["task"]][1]
        self.stages = stage_names(self.mode)
        self.index = SIDES.index(self.mode.split("_")[0]) if self.mode != "together" else None
        self.start = [_xyz(p) for p in first["tcp_m"]]
        self.objects = first["objects_m"]
        self.goals = first["goals_m"]
        self.ids = first["target_ids"]
        if len(self.start)!=2 or len(self.ids)!=2 or any(
                goal is not None and dist(self.start[i],goal) <= GOAL_M+.035 for i,goal in enumerate(self.goals)):
            raise ValueError("invalid or already-achieved hover start")
        if all(self.goals) and dist(*self.goals) <= 2*GOAL_M:
            raise ValueError("two target hover volumes overlap")
        if len(first["open_m"]) != 2 or min(first["open_m"]) < OPEN_M:
            raise ValueError("closed starting hand")
        self.stage = self.step = self.streak = 0
        self.done = self.violation = False
        self.first_arrival = [None, None]
        self.window = deque(maxlen=WINDOW)

    def apply(self, f):
        if f["step"] != self.step+1 or f["step"] > HORIZON or self.done:
            raise ValueError("nonconsecutive bimanual trajectory")
        self.step = f["step"]
        if f["target_ids"]!=self.ids or f["goals_m"]!=self.goals:
            raise ValueError("changed role bindings")
        hands = [_xyz(p) for p in f["tcp_m"]]
        jaws = f["open_m"]
        if len(hands)!=2 or len(jaws)!=2 or not all(isfinite(v) and v>=0 for v in jaws):
            raise ValueError("missing native gripper reading")
        if len(f["objects_m"])!=2:
            raise ValueError("missing native object pose")
        arrived = []
        for i,goal in enumerate(self.goals):
            obj = f["objects_m"][i]
            if goal is None:
                if obj is not None:
                    raise ValueError("unexpected target on stationary side")
                arrived.append(False)
                continue
            if dist(_xyz(obj),self.objects[i]) > DRIFT_M:
                self.violation = True
            at = dist(hands[i],goal) <= GOAL_M and jaws[i] >= OPEN_M
            if at and self.first_arrival[i] is None:
                self.first_arrival[i] = self.step
            arrived.append(at)
        changed = False
        if self.mode == "together":
            on_time = None not in self.first_arrival and abs(self.first_arrival[0]-self.first_arrival[1])<=SYNC_STEPS
            joint = all(arrived) and on_time
        elif self.mode.endswith("_stays"):
            fixed = self.index
            if dist(hands[fixed],self.start[fixed]) > HOLD_M or jaws[fixed]<OPEN_M:
                self.violation = True
            joint = arrived[1-fixed]
        else:
            lead = self.index
            follow = 1-lead
            if self.stage == 0:
                if dist(hands[follow],self.start[follow]) > HOLD_M or jaws[follow]<OPEN_M:
                    self.violation = True
                self.streak = self.streak+1 if arrived[lead] and not self.violation else 0
                if self.streak >= 3:
                    self.stage = 1
                    changed = True
                joint = False
            else:
                if dist(hands[lead],self.goals[lead]) > GOAL_M+.015 or jaws[lead]<OPEN_M:
                    self.violation = True
                joint = all(arrived)
        self.window.append(bool(joint and not self.violation))
        if self.step == HORIZON and len(self.window)==WINDOW and all(self.window):
            self.stage = len(self.stages)
            self.done = changed = True
        return changed


class Scenario:
    def __init__(self,a,scene,spec):
        self.a,self.scene,self.spec = a,scene,spec
        _,_,left,right,_ = RECIPES[spec["task"]]
        self.rules = [left,right]
        rows = self._rows()
        self.ids, _, self.goals = read_targets(rows,self.rules)
        self.state = State(spec,self._frame(0,rows))
        self.stages = self.state.stages

    @property
    def stage(self):
        return self.state.stage

    @property
    def done(self):
        return self.state.done

    def prompt(self):
        return task_prompt(self.spec["task"],self.stage)

    def _rows(self):
        errors = []
        rows = self.scene.objects(errors)
        if errors:
            raise ValueError(f"incomplete native object evidence: {errors}")
        return rows

    def _frame(self,step,rows):
        by_inst = {r["inst"]:r for r in rows}
        if len(by_inst)!=len(rows):
            raise ValueError("duplicate native object instance")
        coords = []
        for identity in self.ids:
            if identity is None:
                coords.append(None)
                continue
            r = by_inst[identity[0]]
            if [str(r[k]) for k in ("inst","name","category","model_id")] != identity:
                raise ValueError("target identity changed")
            coords.append(_xyz(r["centroid_m"]))
        robot = self.scene.robot(self.a.state())
        hands = [_xyz(robot[s]["grasp_center_m"]) for s in SIDES]
        jaws = []
        for s in SIDES:
            j = robot[s]["gripper_position_m"]
            if len(j) != 2 or not all(isfinite(v) for v in j):
                raise ValueError("missing jaw measurement")
            jaws.append(sum(abs(v) for v in j))
        frame = dict(step=step,tcp_m=hands,open_m=jaws,target_ids=self.ids,objects_m=coords,goals_m=self.goals)
        if step == 0:
            frame["candidates"] = [{k:r.get(k) for k in ("inst","name","category","model_id","type","centroid_m","top_z_m")} for r in rows]
        frame["pair_pose"] = [v for p in hands+coords+self.goals if p is not None for v in p]
        return frame

    def observe(self,step):
        return self._frame(step,self._rows())

    def advance(self,frame):
        return self.state.apply(frame)


def prepare(a,scene,spec,folder):
    if not any(all(c[k]==spec.get(k) for k in ("id","task","layout")) for c in CASES):
        raise ValueError("unknown bimanual setting")
    return Scenario(a,scene,spec)


def verify(spec,record):
    frames = record["frames"]
    if len(frames)!=HORIZON+1 or frames[0]["step"]!=0:
        raise ValueError("incomplete bimanual trajectory")
    f0 = frames[0]
    ids,coords,goals = read_targets(f0["candidates"],RECIPES[spec["task"]][2:4])
    if (ids,coords,goals)!=(f0["target_ids"],f0["objects_m"],f0["goals_m"]):
        raise ValueError("initial geometry does not ground the selected targets")
    state = State(spec,f0)
    events = []
    for f in frames[1:]:
        if state.apply(f):
            events.append(dict(step=f["step"],stage=state.stage))
    if (record["changes"]!=events or record["success"]!=state.done or record["completed"]!=state.stage
            or record["steps"]!=HORIZON or record["stages"]!=state.stages):
        raise ValueError("reported dual-arm outcome differs from native evidence")
    for forward in record["forwards"]:
        s = sum(1 for e in events if e["step"]<=forward["step"])
        if forward["stage"]!=s or forward["prompt"]!=task_prompt(spec["task"],s):
            raise ValueError("dual-arm instruction did not match the active stage")
    return dict(success=state.done,completed=state.stage,summary=f"完成 {state.stage}/{len(state.stages)} 个阶段",
                first_arrival_steps=state.first_arrival,path_violation=state.violation)
