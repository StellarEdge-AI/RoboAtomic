"""Self-contained Isaac Sim / RoboDojo simulation adapter for RoboAtomic.

Provides the minimal `RoboDojoAdapter` interface consumed by Tracks I–IV
(`core_worker`, `spatial`, `extended`, `visual_v2_batch`) directly on top of
an official RoboDojo + Isaac Sim 5.1 installation, with zero private harness
or motion-planner dependencies.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess

from dojo_bench.sim_runtime.embodiments import get_robodojo_robot
from dojo_bench.sim_runtime.native_env import (
    ACTOR_PROFILE,
    create_environment,
    episode_terminal,
    has_calibration,
    host_array,
    launch_application,
    native_eval_config,
    native_validity,
)
from dojo_bench.sim_runtime.scene_truth import make_recorder as make_scene_truth_recorder
from dojo_bench.sim_runtime.urdf_model import urdf_manifest


ADAPTER_SOURCE_SHA256 = hashlib.sha256(
    b"\0".join(
        (Path(__file__).parent / name).read_bytes()
        for name in ("robodojo_adapter.py", "native_env.py", "embodiments.py")
        if (Path(__file__).parent / name).exists()
    )
).hexdigest()


class RoboDojoAdapter:
    """Thin, deterministic wrapper around RoboDojo's native `EvalEnv`."""

    robot_binding = get_robodojo_robot()
    robot_description = robot_binding.robot

    def __init__(self, arguments):
        self.robot_binding = get_robodojo_robot(getattr(arguments, "robot_model_id", "arx-x5"))
        self.robot_description = self.robot_binding.robot
        self.app = launch_application(arguments.gpu)
        import numpy as np

        self.np = np
        self.directory = Path(arguments.run_dir)
        self.root = Path(arguments.robodojo_root)
        self.task = arguments.task
        self.observation_profile = getattr(arguments, "observation_profile", ACTOR_PROFILE)
        self.directory.mkdir(parents=True, exist_ok=True)

        config = native_eval_config(
            self.root,
            arguments.task,
            arguments.seed,
            arguments.layout_id,
            self.observation_profile,
            robot_binding=self.robot_binding,
        )
        # Call via module global so `spatial.fixtures` can intercept `create_environment`.
        self.env, self.layout_acceptance = create_environment(
            arguments, self.app, self.directory, config, self.robot_binding
        )
        self.robot = self.env.robot_manager
        self.obs = self.env.obs_manager
        self.goals = {"left": 1.0, "right": 1.0}
        self.last_dispatched_goals = dict(self.goals)
        self.control_step = 0
        self.dispatch_log = None
        self.native_action_budget_limit = int(self.env.step_lim)
        self.native_actions_dispatched = 0
        self.control_hz = float(self.obs.collect_freq)
        self.native_step_ticks = int(self.obs.collect_interval)

        self.arm_step_limits = {}
        self.arm_velocity_step_limits = {}
        self.arm_joint_limits = {}
        self.arm_joint_names = {}
        for robot, asset in zip(self.robot.robot_list, self.robot.robot_key):
            if robot.type == "target":
                velocity = asset.data.joint_vel_limits[0, robot.arm_joint_indices].cpu().numpy()
                side = robot.arm_name.split("_")[0]
                self.arm_step_limits[side] = np.minimum(velocity / self.control_hz, 0.05)
                self.arm_velocity_step_limits[side] = velocity / self.control_hz
                self.arm_joint_limits[side] = asset.data.soft_joint_pos_limits[0, robot.arm_joint_indices].cpu().tolist()
                self.arm_joint_names[side] = list(robot.arm_joints_name)

        self.gripper_step_limit = min(1.0, 0.2 * self.native_step_ticks, 0.25)
        self.eef_gripper_dwell_step = min(self.gripper_step_limit, 0.18)

        native_step = self.env.step

        def tracked_step(env_idx_list, decimation=1):
            result = native_step(env_idx_list, decimation=decimation)
            self.control_step += decimation
            if self.dispatch_log is not None:
                self.dispatch_log.append(
                    {
                        "sim_step": self.control_step,
                        "commands": {
                            name: {kind: np.asarray(value).tolist() for kind, value in command.items()}
                            for name, command in self.robot.control_manager.prev_control[0].items()
                        },
                    }
                )
            return result

        self.env.step = tracked_step
        self.versions = self._versions(self.root)
        self.robot_model = (
            urdf_manifest(self.root / self.robot_binding.urdf_path)
            if has_calibration(self.observation_profile)
            else None
        )
        self.seed = arguments.seed
        self.layout_id = arguments.layout_id
        self._initialize_evaluator()
        self.camera_calibration = (
            self._camera_calibration() if has_calibration(self.observation_profile) else None
        )
        self.scene_truth = make_scene_truth_recorder(getattr(arguments, "scene_truth_log", None), self.env)
        self.last_ee_ik = None

    def _versions(self, root: Path) -> dict:
        def _git(repo: Path, *args: str) -> str:
            try:
                return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
            except Exception:
                return "unknown"

        return {
            "adapter_source_sha256": ADAPTER_SOURCE_SHA256,
            "robodojo_commit": _git(root, "rev-parse", "HEAD"),
            "robodojo_local_diff_sha256": hashlib.sha256(_git(root, "diff").encode()).hexdigest(),
        }

    def _initialize_evaluator(self) -> None:
        self.env.run_reward()
        if hasattr(self.env, "get_score"):
            self.env.get_score()
        self.evaluator_actions = 0
        self.evaluator_failure = None

    def episode_terminal(self) -> dict:
        return episode_terminal(self.env)

    def _native_validity(self) -> dict:
        return native_validity(self.env)

    def _matrix(self, pose):
        from transforms3d.quaternions import quat2mat

        transform = self.np.eye(4)
        transform[:3, :3] = quat2mat(self.np.asarray(pose[3:]) / self.np.linalg.norm(pose[3:]))
        transform[:3, 3] = pose[:3]
        return transform

    def _camera_pose(self, camera_id: str) -> dict:
        manager = self.env.camera_manager
        index = manager.camera_names[0].index(camera_id)
        camera = manager.cameras[0][index]
        position, quaternion = camera.get_world_pose(camera_axes="ros")
        transform = self._matrix(list(host_array(position)) + list(host_array(quaternion)))
        transform[:3, 3] -= self.env.env_origins[0].cpu().numpy()
        sample = {"T_world_camera": transform.tolist(), "source_kind": "simulator_camera_transform"}
        mount = manager.camera_config[camera_id].camera.get("mount_link")
        if mount and self.robot_model is not None:
            arm = "left" if "left" in camera_id else "right"
            robot = self.robot.get_robot_by_arm_name(arm + "_arm")
            link = str(mount).split("/")[-1]
            key = self.robot.robot_key[self.robot.robot_list.index(robot)]
            parents = {
                joint["child"]: joint["parent"]
                for joint in self.robot_model["joints"]
                if joint["type"] == "fixed"
            }
            while link not in key.body_names and link in parents:
                link = parents[link]
            sample.update(
                arm=arm,
                link_name=link,
                T_world_link=self._matrix(
                    self.robot.get_link_pose(robot, link, [0], is_relative=True)[0]
                ).tolist(),
                T_world_base=self._matrix(
                    self.robot.get_link_pose(robot, self.robot_model["base_link"], [0], is_relative=True)[0]
                ).tolist(),
            )
            calibration = getattr(self, "camera_calibration", None)
            if calibration is not None:
                mounted = (
                    self.np.asarray(sample["T_world_link"])
                    @ self.np.asarray(calibration["cameras"][camera_id]["T_link_camera"])
                )
                sample.update(
                    T_world_camera=mounted.tolist(),
                    source_kind="robot_kinematics",
                    native_usd_pose_diagnostic={
                        "T_world_camera": transform.tolist(),
                        "translation_residual_m": float(
                            self.np.linalg.norm(mounted[:3, 3] - transform[:3, 3])
                        ),
                    },
                )
        return sample

    def _camera_calibration(self) -> dict:
        manager, cameras = self.env.camera_manager, {}
        for index, camera_id in enumerate(manager.camera_names[0]):
            camera = manager.cameras[0][index]
            sample = self._camera_pose(camera_id)
            intrinsics = self.np.asarray(host_array(camera.get_intrinsics_matrix())).copy()
            intrinsics[1, 1] = intrinsics[0, 0]
            item = {
                "K": intrinsics.tolist(),
                "distortion": [0.0] * 5,
                "distortion_model": "pinhole_no_distortion",
                "image_size": list(camera.get_resolution()),
                "optical_axes": "+x right,+y down,+z forward",
                "calibration_source": "native rendered Camera pinhole parameters and optical child pose",
            }
            if "T_world_link" in sample:
                item.update(
                    arm=sample["arm"],
                    link_name=sample["link_name"],
                    T_world_base=sample["T_world_base"],
                    T_link_camera=(
                        self.np.linalg.inv(self.np.asarray(sample["T_world_link"]))
                        @ self.np.asarray(sample["T_world_camera"])
                    ).tolist(),
                )
            else:
                item["T_world_camera"] = sample["T_world_camera"]
            cameras[camera_id] = item
        return {
            "profile_id": "robodojo-arx-x5-pinhole-v1",
            "source_kind": "simulator_configuration",
            "reference_frame_id": self.robot_description.frame_id,
            "cameras": cameras,
        }

    def state(self) -> dict:
        arms = {}
        for robot in self.robot.robot_list:
            if robot.type != "target":
                continue
            name = robot.arm_name.split("_")[0]
            key = self.robot.robot_key[self.robot.robot_list.index(robot)]
            pose = self.robot.get_real_endpose(robot, [0])[0].tolist()
            q_rad = self.robot.get_joint(robot, [0])[0].tolist()
            qdot_rad_s = key.data.joint_vel[0, robot.arm_joint_indices].cpu().tolist()
            ee_pos = self.robot.get_end_effector_real_val(robot, [0])[0].tolist()
            qxyzw = self.np.asarray(pose[4:7] + pose[3:4], dtype=float)
            norm = float(self.np.linalg.norm(qxyzw))
            if (
                not self.np.isfinite(pose).all()
                or not self.np.isfinite(q_rad).all()
                or not self.np.isfinite(qdot_rad_s).all()
                or not self.np.isfinite(ee_pos).all()
                or not self.np.isfinite(norm)
                or norm <= 1e-12
            ):
                raise RuntimeError(f"simulator_nonfinite_robot_state:{name}")
            qxyzw = qxyzw / norm
            gripper_key = self.robot.process_name(robot.gripper_name)
            command = self.robot.control_manager.prev_control[0][gripper_key]["position"][0]
            lower, upper = robot.gripper_scale
            normalized = (
                (command - lower) / (upper - lower)
                if robot.gripper_move["sign"] == 1
                else (upper - command) / (upper - lower)
            )
            arms[name] = {
                "joint_names": list(robot.arm_joints_name),
                "q_rad": q_rad,
                "qdot_rad_s": qdot_rad_s,
                "source_kind": "measurement",
                "ee_pose": {
                    "position_m": pose[:3],
                    "quaternion_xyzw": qxyzw.tolist(),
                    "frame_id": self.robot_description.frame_id,
                    "tcp_config_id": self.robot_description.tcp_config_id,
                    "source_kind": "measurement",
                },
                "gripper": {
                    "goal_normalized": self.goals[name],
                    "goal_source_kind": "command",
                    "command_normalized": float(normalized),
                    "command_source_kind": "command",
                    "joint_names": list(robot.gripper_joints_name),
                    "position_m": ee_pos,
                    "position_source_kind": "measurement",
                    "contact_feedback": None,
                    "contact_feedback_reason": "no contact sensor exposed",
                },
            }
        return {
            "arms": arms,
            "frame_id": self.robot_description.frame_id,
            "tcp_config_id": self.robot_description.tcp_config_id,
            "sim_step": self.control_step,
            "step_domain": "adapter_control_step",
        }

    def _native_action(self, row) -> bool:
        if self.env.end_flag[0]:
            return False
        action = {
            "left_arm_joint_state": row[:6],
            "left_ee_joint_state": row[6:7],
            "right_arm_joint_state": row[7:13],
            "right_ee_joint_state": row[13:14],
        }
        self.native_actions_dispatched += 1
        self.env.take_action(action)
        self.goals = {
            "left": float(self.np.clip(row[6], 0, 1)),
            "right": float(self.np.clip(row[13], 0, 1)),
        }
        self.last_dispatched_goals = dict(self.goals)
        self.evaluator_actions = int(self.env.take_action_cnt[0])
        return True

    def _native_ee_action(self, row) -> bool:
        if self.env.end_flag[0]:
            return False
        statuses, manager = {}, self.robot
        native_solve = manager.solve_ik
        own_attribute = "solve_ik" in vars(manager)

        def recorded_solve(*args, **kwargs):
            result = native_solve(*args, **kwargs)
            robot = kwargs.get("robot", args[2] if len(args) > 2 else None)
            side = robot.arm_name.split("_")[0] if robot is not None else "unknown"
            statuses[side] = isinstance(result, dict) and result.get("status") == "Success"
            return result

        manager.solve_ik = recorded_solve
        try:
            self.native_actions_dispatched += 1
            self.env.take_action({key: [float(x) for x in value] for key, value in row.items()})
        finally:
            if own_attribute:
                manager.solve_ik = native_solve
            else:
                del manager.solve_ik
            self.last_ee_ik = statuses
        self.goals = {
            side: float(self.np.clip(row[side + "_ee_joint_state"][0], 0, 1))
            for side in ("left", "right")
        }
        self.last_dispatched_goals = dict(self.goals)
        self.evaluator_actions = int(self.env.take_action_cnt[0])
        return True

    def native_policy_observation(self) -> dict:
        """Read current RGB + EE proprioception without advancing physics."""
        self.obs.render_for_capture()
        return self.obs.get_obs([0])[0]

    def close(self, progress=None) -> None:
        progress = progress or (lambda _value: None)
        try:
            self.env.close()
            progress({"phase": "environment_closed"})
        finally:
            self.app.close()
            progress({"phase": "application_closed"})
