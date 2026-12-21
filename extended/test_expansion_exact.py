import random
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from extended import expansion_exact as exact


def state(angular=1.54):
    return dict(position=[.2, -.1, .772], quaternion=[1., 0., 0., 0.],
                linear_velocity=[0., 0., -.01], angular_velocity=[0., -angular, 0.])


def snapshot():
    s=object.__new__(exact.ExactSnapshot)
    motor=Mock()
    sim=SimpleNamespace(current_time=12., forward=Mock())
    env=SimpleNamespace(sim=SimpleNamespace(sim=sim,_sim_step_counter=150), render=Mock(),
                        reward_manager=SimpleNamespace(func_parser=SimpleNamespace()), success=[True],
                        end_flag=[False], take_action_cnt=[0])
    s.a=SimpleNamespace(env=env,robot=SimpleNamespace(control_manager=Mock()),native_actions_dispatched=0,
                        _native_validity=lambda:{"valid":True})
    s.scene=Mock()
    s.scene.articulations={"arm":motor}
    s.joints=[]
    s.measured={"arms":{},"rigid":{"digit":state()}}
    s.rigid=s.measured["rigid"]
    s.physical={}
    s.bodies={"digit":Mock()}
    s.targets={"arm":dict(joint_pos_target=[0.],joint_vel_target=[0.],joint_effort_target=[0.])}
    s.evaluator=s.counters=s.adapter=s.reward=s.parser={}
    s.previous=None
    s.rng=(random.getstate(),np.random.get_state(),Mock(),Mock())
    return s


class ExactNativeTest(unittest.TestCase):
    def run_restore(self,s,actual):
        with patch.dict(sys.modules,{"torch":Mock()}), patch.object(exact,"_scene_joints",return_value=[]), \
                patch.object(exact.vb.Snapshot,"restore",return_value={"arms":{},"rigid":{"digit":state(.01)}}), \
                patch.object(exact,"_measure",return_value=actual):
            return s.restore()

    def test_exact_nonzero_twist_survives_render(self):
        s=snapshot()
        self.assertEqual(self.run_restore(s,s.measured),s.measured)
        s.bodies["digit"].set_angular_velocity.assert_called_once_with([0.,-1.54,0.])
        s.a.env.sim.sim.forward.assert_called_once()
        self.assertEqual(s.a.env.render.call_count,48)
        self.assertEqual(s.last_readback["saved_to_rendered_delta"]["angular_velocity"],0.)

    def test_wrong_rendered_twist_fails_original_gate(self):
        s=snapshot()
        with self.assertRaisesRegex(ValueError,"angular_velocity"):
            self.run_restore(s,{"arms":{},"rigid":{"digit":state(.05)}})

    def test_physics_time_progress_during_refresh_rejected(self):
        s=snapshot()
        s.a.env.render.side_effect=lambda:setattr(s.a.env.sim.sim,"current_time",13.)
        with self.assertRaisesRegex(ValueError,"renderer advanced physics"):
            self.run_restore(s,s.measured)

    def test_quaternion_sign_is_equivalent_and_motion_is_rejected(self):
        a,b=state(),state()
        b["quaternion"]=[-1.,0.,0.,0.]
        self.assertEqual(exact._check_pose_window({"t":a},{"t":b}),{"position":0.,"angle_deg":0.})
        b["position"][0]+=.0041
        with self.assertRaisesRegex(ValueError,"unstable native pose"):
            exact._check_pose_window({"t":a},{"t":b})


if __name__=="__main__":
    unittest.main()
