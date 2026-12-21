"""Restore the same measured native rigid state *after* contact-cache priming."""
import hashlib
import random
from pathlib import Path

import numpy as np

from extended import expansion_recovery, visual_batch as vb


SETTLE_STEPS = 240
TAIL = 24


def _pose_delta(a, b):
    p = float(np.linalg.norm(np.asarray(a["position"]) - b["position"]))
    u, v = (np.asarray(x["quaternion"], dtype=float) for x in (a,b))
    norms = [np.linalg.norm(q) for q in (u,v)]
    if not all(.995 < n < 1.005 for n in norms) or not np.isfinite(p):
        raise ValueError("invalid measured rigid pose")
    angle = np.degrees(2*np.arccos(np.clip(abs(np.dot(u/norms[0],v/norms[1])),0.,1.)))
    return p, float(angle)


def _measure(snap):
    # Use independent PhysX readbacks for the DOFs. The IsaacLab asset.data
    # position cache can still contain the value just written by reset_to.
    arms = {}
    for name, asset in snap.scene.articulations.items():
        view = asset.root_physx_view
        arms[name] = dict(joint_pos=view.get_dof_positions(), joint_vel=view.get_dof_velocities(),
                          **vb.fields(asset.data, ["joint_pos_target","joint_vel_target","joint_effort_target"]))
    return vb.numbers(dict(arms=arms, rigid={n:vb.rigid_state(o) for n,o in snap.bodies.items()}))


def _check_pose_window(ref, other):
    if set(ref) != set(other):
        raise ValueError("native rigid inventory changed")
    worst = {"position":0., "angle_deg":0.}
    for n in ref:
        p, a = _pose_delta(ref[n], other[n])
        if p > .004 or a > 3.:
            raise ValueError(f"unstable native pose for {n}: position={p:.6g}, angle_deg={a:.6g}")
        worst["position"] = max(p,worst["position"])
        worst["angle_deg"] = max(a,worst["angle_deg"])
    return worst


def _scene_joints():
    from pxr import UsdPhysics
    import omni.usd
    joints = []
    for prim in omni.usd.get_context().get_stage().Traverse():
        if str(prim.GetPath()).startswith("/World/envs/env_0/") and prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            joints.append((str(prim.GetPath()),j.GetJointEnabledAttr().Get(),
                           tuple(map(str,j.GetBody0Rel().GetTargets())),tuple(map(str,j.GetBody1Rel().GetTargets()))))
    return sorted(joints)


class ExactSnapshot(vb.Snapshot):
    def __init__(self, a):
        super().__init__(a, minimum_rigid_bodies=1)
        self.measured = _measure(self)
        self.joints = _scene_joints()
        self.last_readback = {}

    def restore(self):
        import torch
        a, env = self.a, self.a.env
        if _scene_joints() != self.joints:
            raise ValueError("added, removed or modified a physical joint since bootstrap")
        # reset() clears persisted forces/actuator state, reset_to restores
        # surface-gripper commands where present. The native controls and
        # evaluator are also reset. A fixed solve refreshes contact manifolds
        # from the baseline instead of retaining contacts from a policy step.
        primed = super().restore()
        prime_geometry = _check_pose_window(self.measured["rigid"], primed["rigid"])
        self.scene.reset_to(self.physical,is_relative=False)
        for name, asset in self.scene.articulations.items():
            for field, setter in (("joint_pos_target",asset.set_joint_position_target),
                                  ("joint_vel_target",asset.set_joint_velocity_target),
                                  ("joint_effort_target",asset.set_joint_effort_target)):
                setter(self.targets[name][field])
        for name, obj in self.bodies.items():
            s = self.rigid[name]
            obj.set_world_pose(position=s["position"],orientation=s["quaternion"])
            obj.set_linear_velocity(s["linear_velocity"])
            obj.set_angular_velocity(s["angular_velocity"])
        self.scene.write_data_to_sim()
        a.robot.control_manager.reset()
        a.robot.control_manager.prev_control = vb.clone(self.previous)
        vb.put_fields(env,self.evaluator)
        vb.put_fields(env.sim,self.counters)
        vb.put_fields(a,self.adapter)
        vb.put_fields(env.reward_manager,self.reward)
        vb.put_fields(env.reward_manager.func_parser,self.parser)
        random.setstate(self.rng[0])
        np.random.set_state(self.rng[1])
        torch.random.set_rng_state(self.rng[2])
        torch.cuda.set_rng_state(self.rng[3])

        # The installed IsaacLab forward() publishes PhysX kinematics to
        # Fabric. render() runs Kit with playSimulations=False. Neither
        # advances physics, so the readback includes the native saved twists.
        sim = env.sim.sim
        before = (env.sim._sim_step_counter, float(sim.current_time))
        sim.forward()
        for _ in range(vb.RENDER_SETTLE):
            env.render()
        if before != (env.sim._sim_step_counter, float(sim.current_time)):
            raise ValueError("renderer advanced physics after exact pose write")
        actual = _measure(self)
        self.last_readback = dict(prime_displacement=prime_geometry,
                                   saved_to_rendered_delta=vb.check_restore(self.measured,actual))
        expansion_recovery._undispatched(a)
        return actual


def make_snapshot(adapter):
    a = adapter
    expansion_recovery._undispatched(a)
    manager = a.env.scene_manager.layout_manager
    if any(manager.get_layout_records(0, k) for k in ("Articulation","Garment")):
        raise ValueError("only native rigid task bodies are supported")
    bodies = {r["inst_name"]: manager.get_scene_object(0,r["inst_name"]) for r in manager.get_layout_records(0,"Rigid")}
    if not bodies:
        raise ValueError("empty native rigid inventory")
    history = []
    for i in range(SETTLE_STEPS):
        a.env.sim_step(render=False)
        if i >= SETTLE_STEPS - TAIL:
            history.append(vb.numbers({name:vb.rigid_state(obj) for name,obj in bodies.items()}))
    # Check all poses across this final native interval; retain the measured
    # velocities including sub-step support jitter rather than zeroing them.
    tail_max = {"position":0.,"angle_deg":0.}
    for i,first in enumerate(history):
        for second in history[i+1:]:
            result = _check_pose_window(first, second)
            tail_max = {k:max(tail_max[k],result[k]) for k in tail_max}
    expansion_recovery._undispatched(a)
    snap = ExactSnapshot(a)
    first, second = snap.restore(), snap.restore()
    snap.preparation_evidence = dict(
        version="exact-native-rigid-v1",physics_steps_before_snapshot=SETTLE_STEPS,
        observed_tail_steps=TAIL,native_actions=0,tail_max_pose_delta=tail_max,
        preflight_restore_delta=vb.check_restore(first,second),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        contact_prime_steps=vb.PHYSICS_SETTLE, render_refresh_after_write=vb.RENDER_SETTLE,
        measured_initial_rigid=snap.measured["rigid"],readback=snap.last_readback)
    return snap
