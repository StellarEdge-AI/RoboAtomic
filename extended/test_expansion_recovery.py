import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from extended import expansion_recovery as recovery


class SettledSnapshotTest(unittest.TestCase):
    def adapter(self):
        manager = Mock()
        manager.get_layout_records.side_effect = lambda _, kind: [{"inst_name":"digit"}] if kind == "Rigid" else []
        view = Mock()
        view.get_velocities.return_value = [[0., 0., .003, 0., .02, 0.]]
        manager.get_scene_object.return_value = SimpleNamespace(_rigid_prim_view=view)
        env = SimpleNamespace(sim_step=Mock(), take_action_cnt=[0], end_flag=[False], success=[True],
                              scene_manager=SimpleNamespace(layout_manager=manager))
        return SimpleNamespace(env=env, native_actions_dispatched=0, _native_validity=lambda:{"valid":True})

    def test_settle_then_check_before_return(self):
        a = self.adapter()
        snap = Mock()
        snap.restore.side_effect = ["first", "second"]
        def make(adapter, minimum_rigid_bodies):
            self.assertIs(a, adapter)
            self.assertEqual(a.env.sim_step.call_count, 120)
            self.assertEqual(minimum_rigid_bodies, 1)
            return snap
        with patch.object(recovery.visual_batch, "Snapshot", side_effect=make), \
                patch.object(recovery.visual_batch, "check_restore", return_value={"angle_deg":.2}) as check:
            self.assertIs(recovery.make_snapshot(a), snap)
            check.assert_called_once_with("first", "second")
        self.assertEqual(snap.preparation_evidence["maximum_native_twist"]["digit"], {"linear":.003,"angular":.02})
        a.env.sim_step.assert_called_with(render=False)

    def test_native_tolerance_failure_propagates(self):
        a = self.adapter()
        with patch.object(recovery.visual_batch, "Snapshot"), \
                patch.object(recovery.visual_batch, "check_restore", side_effect=ValueError("restore mismatch")):
            with self.assertRaisesRegex(ValueError, "restore mismatch"):
                recovery.make_snapshot(a)

    def test_dispatched_scene_is_rejected_before_settling(self):
        a = self.adapter()
        a.env.take_action_cnt = [1]
        with self.assertRaises(ValueError):
            recovery.make_snapshot(a)
        a.env.sim_step.assert_not_called()

    def test_no_retrial_after_any_model_prediction(self):
        expected = {("digit", "vla50k"), ("digit", "vla100k")}
        records = [dict(case_id=case, model=model, status="preparation_error", forwards=[], frames=[],
                        error="ValueError('restore mismatch: angular_velocity=1.7')") for case,model in expected]
        self.assertTrue(recovery.eligible(records, expected))
        self.assertFalse(recovery.eligible(records[:1], expected))
        records[0]["forwards"] = [{"step":0}]
        self.assertFalse(recovery.eligible(records, expected))


if __name__ == "__main__":
    unittest.main()
