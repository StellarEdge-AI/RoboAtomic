import unittest
from copy import deepcopy

from extended import expansion_dual as dual


class Simulator:
    def __init__(self, task):
        self.start = [[-.3,-.22,.96],[.3,-.22,.96]]
        self.hands = deepcopy(self.start)
        self.items = []
        for i,rule in enumerate(dual.RECIPES[task][2:4]):
            if rule is None:
                continue
            cat = rule[1][0] if rule[1] else "hammer"
            x = (-.2,.2)[i]
            self.items.append(dict(name=cat,inst=f"{cat}_1_{i}",category=cat,type="rigid",model_id="1",
                                   centroid_m=[x,.08,.84],top_z_m=.86))

    def objects(self, errors):
        return deepcopy(self.items)

    def state(self):
        return self.hands

    def robot(self, hands):
        return {arm:dict(grasp_center_m=hands[i],gripper_position_m=[-.04,.04])
                for i,arm in enumerate(dual.SIDES)}


def rollout(task, motion):
    spec = next(s for s in dual.CASES if s["task"]==task)
    sim = Simulator(task)
    case = dual.prepare(sim,sim,spec,None)
    first = case.observe(0)
    record = dict(frames=[first],forwards=[],changes=[],stages=case.stages)
    for i in range(1,dual.HORIZON+1):
        if i==1:
            record["forwards"].append(dict(step=0,stage=case.stage,prompt=case.prompt()))
        motion(i,case,sim)
        frame = case.observe(i)
        record["frames"].append(frame)
        if case.advance(frame):
            record["changes"].append(dict(step=i,stage=case.stage))
            if i<dual.HORIZON:
                record["forwards"].append(dict(step=i,stage=case.stage,prompt=case.prompt()))
    record.update(success=case.done,completed=case.stage,steps=dual.HORIZON)
    return spec,record,dual.verify(spec,record)


class DualExpansionTests(unittest.TestCase):
    def test_settings_bind_native_objects_and_do_not_duplicate(self):
        self.assertEqual(len(dual.CASES),26)
        self.assertEqual(len({s["id"] for s in dual.CASES}),26)
        self.assertEqual(len({(s["task"],s["layout"]) for s in dual.CASES}),26)
        self.assertEqual(len({s["task"] for s in dual.CASES}),7)
        for spec in dual.CASES:
            with self.subTest(spec=spec):
                sim = Simulator(spec["task"])
                case = dual.prepare(sim,sim,spec,None)
                self.assertEqual(len(case.prompt().splitlines()),3)
                f = case.observe(0)
                self.assertEqual(len(f["pair_pose"])%3,0)
                self.assertTrue(any(f["target_ids"]))

    def test_together_requires_synchrony_and_bound_trajectories(self):
        def move(t,case,s):
            if t>=2:s.hands[0]=case.goals[0]
            if t>=6:s.hands[1]=case.goals[1]
        spec,record,result=rollout("sweep_blocks",move)
        self.assertTrue(result["success"])
        self.assertEqual(result["first_arrival_steps"],[2,6])
        record["frames"][40]["target_ids"]=[None,None]
        with self.assertRaises(ValueError):dual.verify(spec,record)
        def late(t,case,s):
            if t>=2:s.hands[0]=case.goals[0]
            if t>=20:s.hands[1]=case.goals[1]
        self.assertFalse(rollout("cover_blocks",late)[2]["success"])

    def test_order_and_stationary_guards_latch(self):
        def ordered(t,case,s):
            if t>=3:s.hands[0]=case.goals[0]
            if t>=8:s.hands[1]=case.goals[1]
        _,record,result=rollout("pour_by_language",ordered)
        self.assertEqual(record["changes"],[dict(step=5,stage=1),dict(step=64,stage=2)])
        self.assertTrue(result["success"])
        def moved_before_cue(t,case,s):
            if t==1:s.hands[1]=[.30,-.19,.96]
            if t==2:s.hands[1]=s.start[1]
            ordered(t,case,s)
        self.assertFalse(rollout("pour_by_language",moved_before_cue)[2]["success"])
        def guarded(t,case,s):
            s.hands[1]=case.goals[1]
        self.assertTrue(rollout("store_tools_in_toolbox",guarded)[2]["success"])
        def returned(t,case,s):
            guarded(t,case,s)
            s.hands[0]=[-.28,-.22,.96] if t==2 else s.start[0]
        self.assertFalse(rollout("store_tools_in_toolbox",returned)[2]["success"])

    def test_loss_of_target_and_ambiguous_language(self):
        def bump(t,case,s):
            if t==5:s.items[0]["centroid_m"][1]+=.02
            if t==6:s.items[0]["centroid_m"][1]-=.02
            s.hands[0],s.hands[1]=case.goals
        self.assertFalse(rollout("sweep_blocks",bump)[2]["success"])
        sim=Simulator("hang_mugs")
        sim.items.append(dict(sim.items[0],inst="second-mug"))
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            dual.prepare(sim,sim,next(s for s in dual.CASES if s["task"]=="hang_mugs"),None)


if __name__=="__main__":
    unittest.main()
