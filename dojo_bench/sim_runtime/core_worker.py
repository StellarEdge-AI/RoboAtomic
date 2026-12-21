"""Standalone Track I Core worker (`verb_switch` & `contact_primitives`).

Executes one Track I schedule directly on RoboDojo + Isaac Sim via
`dojo_bench.sim_runtime.robodojo_adapter.RoboDojoAdapter` and any WebSocket
policy server, replaying bundled preparation fixtures (`fixtures/start-*.json`)
and emitting a compact, self-contained JSON record consumable by
`dojo-bench score`. Zero private harness dependencies required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dojo_bench.core_extract import compute_isolation
from dojo_bench.policy_adapter import make_generic_xpl_policy, normalize_action_quaternions
from dojo_bench.sim_runtime.ee_chunk import native_policy_frame
from dojo_bench.sim_runtime.robodojo_adapter import RoboDojoAdapter
from dojo_bench.sim_runtime.scene_truth import SceneTruthRecorder
from dojo_bench.sim_runtime.ws_client import WallXSession, XPolicyLabClient, validate_actions


def _jaw_width(hand: dict[str, Any]) -> float:
    return sum(abs(float(v)) for v in hand["gripper_position_m"])


def _quat_angle_deg(a: list[float], b: list[float]) -> float:
    dot = abs(sum(x * y for x, y in zip(a, b)))
    na = math.hypot(*a)
    nb = math.hypot(*b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return math.degrees(2.0 * math.acos(min(1.0, dot / (na * nb))))


def format_core_prompt(schedule: dict[str, Any]) -> str:
    """Format a Track I schedule into the standard 3-line RoboAtomic prompt."""
    recipe = schedule.get("recipe") or {}
    pub = str(recipe.get("public_task_instruction") or "").strip()
    atom = str(recipe.get("atomic_instruction") or "").strip()
    prompts = recipe.get("prompts") or {}
    full_txt = str(prompts.get("full") or "")
    sub = ""
    for line in full_txt.splitlines():
        if "Subtask" in line and "): " in line:
            sub = line.split("): ", 1)[1].strip()
            break
    if not sub:
        sub = str(recipe.get("subtask") or atom)
    return f"Global Task: {pub}\nSub Task: {sub}\nAtom Task: {atom}"


def load_fixture_rows(schedules_dir: Path, fixture_key: str) -> list[tuple[str, Any]]:
    """Load bundled preparation prefix rows from `<schedules_dir>/fixtures/start-<key>.json`."""
    candidates = [
        schedules_dir / "fixtures" / f"start-{fixture_key}.json",
        schedules_dir.parent / "fixtures" / f"start-{fixture_key}.json",
    ]
    for p in candidates:
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            return list(data.get("rows") or [])
    raise FileNotFoundError(
        f"Missing Track I preparation fixture start-{fixture_key}.json under {schedules_dir}. "
        f"Run `dojo-bench fetch-assets --dest {schedules_dir}` first."
    )


def _snapshot_frame(scene: SceneTruthRecorder, adapter: RoboDojoAdapter, step: int) -> dict[str, Any]:
    errors: list[str] = []
    robot = scene.robot(adapter.state())
    objs = scene.objects(errors)
    return {
        "native_step": int(step),
        "evidence_valid": not errors,
        "robot": robot,
        "objects": objs,
    }


def _score_verb_switch(
    frames: list[dict[str, Any]],
    schedule: dict[str, Any],
    arm: str,
    contacts: list[tuple[int, int, int]],
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Evaluate Track I-A physical behaviors (hold, close, retreat, grasp, reach).

    Uses synchronized PhysX `RigidContactView` bilateral contact tuples
    `(finger1_contacts, finger2_contacts, support_contacts)` matching the
    original Track I physical contract, and returns `(behaviors, grasp_summary)`
    in the exact canonical schema expected by `dojo_bench.scorer`.
    """
    recipe = schedule.get("recipe") or {}
    target_inst = str(recipe.get("target_instance") or "")
    first = frames[0]
    first_objs = {o["inst"]: o for o in first["objects"] if "inst" in o}

    goals: dict[str, list[bool]] = {k: [] for k in ("hold", "close", "retreat", "grasp", "reach")}
    guards: dict[str, list[bool]] = {k: [] for k in goals}
    bilateral_hist: list[bool] = []

    first_touch: int | None = None
    first_bilateral: int | None = None
    target_displaced_at: int | None = None
    other_displaced_at: int | None = None
    first_other_inst: str | None = None

    for step_idx, (f, (f1, f2, _sup)) in enumerate(zip(frames[1:], contacts, strict=True), start=1):
        robot = f["robot"]
        objs = {o["inst"]: o for o in f["objects"] if "inst" in o}
        still = True
        for inst, o in objs.items():
            if inst not in first_objs or o.get("type") == "geometry":
                continue
            moved = math.dist(o["centroid_m"], first_objs[inst]["centroid_m"])
            if moved > 0.01:
                still = False
            if inst == target_inst and moved > 0.005 and target_displaced_at is None:
                target_displaced_at = step_idx
            elif inst != target_inst and moved > 0.01 and other_displaced_at is None:
                other_displaced_at = step_idx
                first_other_inst = inst

        h = robot[arm]
        h0 = first["robot"][arm]
        disp = math.dist(h["link6_position_m"], h0["link6_position_m"])
        rot = _quat_angle_deg(h["link6_quaternion_xyzw"], h0["link6_quaternion_xyzw"])
        jaw_cur = _jaw_width(h)
        jaw_init = _jaw_width(h0)
        touched = (f1 > 0) or (f2 > 0)
        bilateral = (f1 > 0) and (f2 > 0)
        bilateral_hist.append(bilateral)
        if touched and first_touch is None:
            first_touch = step_idx
        if bilateral and first_bilateral is None:
            first_bilateral = step_idx

        goals["hold"].append(disp <= 0.015 and rot <= 5.0 and abs(jaw_cur - jaw_init) <= 0.01)
        guards["hold"].append(True)

        goals["close"].append(jaw_cur <= 0.02 and (jaw_init - jaw_cur) >= 0.04)
        guards["close"].append(disp <= 0.015 and rot <= 5.0 and still)

        p, p0 = h["link6_position_m"], h0["link6_position_m"]
        goals["retreat"].append(abs(p[0] - p0[0]) >= 0.02 and (p0[1] - p[1]) >= 0.02)
        guards["retreat"].append(jaw_cur >= 0.06 and still)

        goals["grasp"].append(bilateral and (jaw_init - jaw_cur) >= 0.004)
        guards["grasp"].append(still)

        if target_inst in objs and target_inst in first_objs:
            d0 = math.dist(h0["grasp_center_m"], first_objs[target_inst]["centroid_m"])
            d1 = math.dist(h["grasp_center_m"], objs[target_inst]["centroid_m"])
            goals["reach"].append((d0 - d1) >= 0.03)
        else:
            goals["reach"].append(False)
        guards["reach"].append(jaw_cur >= 0.065 and still)

    behaviors: dict[str, bool] = {}
    established_at: int | None = None
    for k in goals:
        vals, gs = goals[k], guards[k]
        if k == "hold":
            behaviors[k] = bool(vals) and all(vals)
        else:
            compliant = [all(gs[: i + 1]) and all(vals[i - 7 : i + 1]) for i in range(7, len(vals))]
            behaviors[k] = any(compliant)
            if k == "grasp" and any(compliant):
                established_at = compliant.index(True) + 8

    first_objects: list[str] = []
    if first_touch is not None and (other_displaced_at is None or first_touch <= other_displaced_at):
        if target_inst:
            first_objects = [target_inst]
    elif first_other_inst is not None:
        first_objects = [first_other_inst]

    grasp_summary = {
        "first_touch": first_touch,
        "first_bilateral": first_bilateral,
        "established_at": established_at,
        "terminal": len(bilateral_hist) >= 8 and all(bilateral_hist[-8:]),
        "target": target_inst,
        "first_objects": first_objects,
        "target_displaced_at": target_displaced_at,
        "other_displaced_at": other_displaced_at,
    }
    return behaviors, grasp_summary


def _score_contact_primitive(
    frames: list[dict[str, Any]],
    schedule: dict[str, Any],
    arm: str,
    contacts: list[tuple[int, int, int]],
) -> dict[str, Any]:
    """Evaluate Track I-B contact-primitive outcomes via PhysX `RigidContactView`."""
    recipe = schedule.get("recipe") or {}
    kind = str(recipe.get("kind") or "reach")
    target_inst = str(recipe.get("target_instance") or "")
    first = frames[0]
    first_objs = {o["inst"]: o for o in first["objects"] if "inst" in o}
    t0 = first_objs.get(target_inst)

    attained = False
    terminal_goal = False
    continuous_hold = False
    if t0 is not None:
        c0 = t0["centroid_m"]
        z_deltas: list[float] = []
        xy_deltas: list[float] = []
        bilaterals: list[bool] = []
        detached_supported: list[bool] = []
        for f, (f1, f2, sup) in zip(frames[1:], contacts, strict=True):
            objs = {o["inst"]: o for o in f["objects"] if "inst" in o}
            to = objs.get(target_inst)
            if to is None:
                z_deltas.append(0.0)
                xy_deltas.append(0.0)
                bilaterals.append(False)
                detached_supported.append(False)
                continue
            c = to["centroid_m"]
            z_deltas.append(c[2] - c0[2])
            xy_deltas.append(math.hypot(c[0] - c0[0], c[1] - c0[1]))
            bilaterals.append((f1 > 0) and (f2 > 0))
            detached_supported.append((f1 == 0) and (f2 == 0) and (sup > 0))
        if kind == "lift":
            lifted = [
                z >= 0.025 and bi and (sup == 0)
                for z, bi, (_, _, sup) in zip(z_deltas, bilaterals, contacts)
            ]
            attained = any(lifted)
            terminal_goal = len(lifted) >= 8 and all(lifted[-8:])
            continuous_hold = bool(bilaterals) and all(bilaterals)
        elif kind == "transport":
            moved = [d >= 0.03 and bi for d, bi in zip(xy_deltas, bilaterals)]
            attained = any(moved)
            terminal_goal = len(moved) >= 8 and all(moved[-8:])
            continuous_hold = bool(bilaterals) and all(bilaterals)
        elif kind == "release":
            attained = any(detached_supported)
            terminal_goal = len(detached_supported) >= 8 and all(detached_supported[-8:])
        else:
            h0 = first["robot"][arm]["grasp_center_m"]
            d0 = math.dist(h0, c0)
            progs = [d0 - math.dist(f["robot"][arm]["grasp_center_m"], c0) for f in frames[1:]]
            attained = any(p >= 0.03 for p in progs)
            terminal_goal = len(progs) >= 8 and all(p >= 0.03 for p in progs[-8:])

    out: dict[str, Any] = {
        "attained": attained,
        "metrics": {
            "attained": attained,
            "compliant_attainment": attained,
            "terminal_goal": terminal_goal,
            "strict_terminal": terminal_goal,
        },
    }
    if kind in ("lift", "transport"):
        out["retention"] = {"continuous_bilateral": continuous_hold}
    elif kind == "release":
        out["placement"] = {"placed_at": None, "followup_complete": True, "stable": terminal_goal}
    return out


class _PolicySession:
    """Protocol-agnostic closed-loop WS policy driver for Track I."""

    def __init__(self, url: str, task: str, trial_id: str, protocol: str, replan_steps: int, unit_quat: bool):
        self.client = XPolicyLabClient(url, evaluation_id="roboatomic-core", trial_id=trial_id, timeout_s=180)
        self.protocol = protocol
        self.replan = max(1, min(64, int(replan_steps)))
        self.unit_quat = unit_quat
        self.wall_session = None
        self.generic_policy = None
        server_id = str(self.client.hello.get("server", "")).lower()
        if protocol == "wallx" or "wall_x" in server_id:
            class _WallTransport:
                def __init__(self, cli):
                    self.cli = cli

                def reset(self):
                    return self.cli.reset()

                def call(self, name, obs, *, step):
                    return self.cli.request("infer", {"observation": obs}, step=step)["payload"]

            self.wall_session = WallXSession(_WallTransport(self.client), replan_steps=self.replan)
            self.wall_session.reset(
                task_id=task,
                context_key=hashlib.sha256(trial_id.encode()).hexdigest(),
            )
        elif protocol == "stellarvla":
            self.client.reset()
        else:
            cls = make_generic_xpl_policy(
                model_name=trial_id,
                replan_steps=self.replan,
                unit_quat=self.unit_quat,
                validate_fn=validate_actions,
            )
            self.generic_policy = cls(self.client, task, trial_id)

    def observe(self, step: int, imgs: dict, state: dict, prompt: str) -> None:
        if self.wall_session is not None:
            self.wall_session.add_frames([imgs["cam_head"]])
        elif self.generic_policy is not None:
            self.generic_policy.observe(step, imgs, state, prompt)

    def step_chunk(self, step: int, imgs: dict, state: dict, prompt: str, seed: int) -> list[dict[str, Any]]:
        if self.wall_session is not None:
            reply = self.wall_session.infer(imgs, state, prompt)
            actions = validate_actions(reply["actions"], minimum=self.replan)
            return normalize_action_quaternions(actions) if self.unit_quat else actions
        if self.generic_policy is not None:
            actions, _proof = self.generic_policy.infer(imgs, state, prompt)
            return actions
        obs = {
            "vision": imgs,
            "state": state,
            "sim_frame": int(step),
            "benchmark_task_block": prompt,
            "benchmark_seed": int(seed),
        }
        reply = self.client.request("infer", {"observation": obs}, step=step)["payload"]
        actions = validate_actions(reply["actions"], minimum=self.replan)
        return normalize_action_quaternions(actions) if self.unit_quat else actions

    def close(self) -> None:
        self.client.close()


def run_core_case(
    *,
    schedule_path: Path,
    schedules_dir: Path,
    robodojo_root: Path,
    suite: str,
    case_key: str,
    task: str,
    seed: int,
    layout_id: int,
    gpu: int,
    policy_url: str,
    protocol: str,
    replan_steps: int,
    unit_quat: bool,
    run_dir: Path,
    horizon: int = 64,
) -> dict[str, Any]:
    """Run one Track I episode end-to-end on RoboDojo and return a compact scored record."""
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    recipe = schedule.get("recipe") or {}
    arm = str(recipe.get("arm") or "left")
    if arm not in ("left", "right"):
        arm = "left"
    prompt = format_core_prompt(schedule)
    prep_steps = int(((recipe.get("preparation") or {}).get("native_steps")) or 0)
    fixture_key = recipe.get("fixture_key")

    from spatial.fixtures import install_contact_reporters, physical_contacts

    target_inst = str(recipe.get("target_instance") or "")
    install_contact_reporters(str(recipe.get("target_category") or ""))
    adapter = RoboDojoAdapter(
        SimpleNamespace(
            run_dir=str(run_dir / "native"),
            robodojo_root=str(robodojo_root),
            task=task,
            seed=seed,
            layout_id=layout_id,
            gpu=gpu,
            observation_profile="rgb_proprio_calibrated_v1",
        )
    )
    policy = None
    try:
        adapter.env.step_lim = 1600

        def _local_end():
            if not adapter._native_validity()["valid"] or adapter.env.take_action_cnt[0] >= 1600:
                adapter.env.end_flag[0] = True
            return bool(adapter.env.end_flag[0])

        adapter.env.is_episode_end = _local_end
        scene = SceneTruthRecorder(adapter.env, run_dir / "scene.jsonl")
        read_contacts = (
            physical_contacts(adapter, target_inst, arm, support=None)
            if target_inst
            else (lambda: [0, 0, 0])
        )
        # 1. Replay preparation prefix if required by the schedule
        if prep_steps > 0 and fixture_key:
            rows = load_fixture_rows(schedules_dir, str(fixture_key))
            for space, row in rows[:prep_steps]:
                if space == "native_ee_pose":
                    ok = adapter._native_ee_action(row)
                else:
                    ok = adapter._native_action(row)
                if not ok:
                    return {
                        "suite": suite,
                        "key": case_key,
                        "status": "invalid_preparation",
                        "action": recipe.get("kind", "unknown"),
                        "task": task,
                        "error": "preparation_prefix_ended_early",
                    }

        # 2. Closed-loop policy execution (64 steps)
        policy = _PolicySession(
            url=policy_url,
            task=task,
            trial_id=f"{suite}--{case_key}",
            protocol=protocol,
            replan_steps=replan_steps,
            unit_quat=unit_quat,
        )
        frames = [_snapshot_frame(scene, adapter, prep_steps)]
        contacts: list[tuple[int, int, int]] = []
        chunk: list[dict[str, Any]] = []
        for i in range(horizon):
            imgs, state, _ = native_policy_frame(adapter.native_policy_observation())
            policy.observe(i, imgs, state, prompt)
            if i % policy.replan == 0:
                chunk = policy.step_chunk(i, imgs, state, prompt, seed=42 + i)
            if not adapter._native_ee_action(chunk[i % policy.replan]):
                break
            frames.append(_snapshot_frame(scene, adapter, prep_steps + i + 1))
            c_vals = read_contacts()
            contacts.append((int(c_vals[0]), int(c_vals[1]), int(c_vals[2])))

        if len(frames) != horizon + 1:
            return {
                "suite": suite,
                "key": case_key,
                "status": "incomplete_execution",
                "action": recipe.get("kind", "unknown"),
                "task": task,
                "executed_steps": len(frames) - 1,
            }

        isolation = compute_isolation(frames, arm)
        rec: dict[str, Any] = {
            "suite": suite,
            "key": case_key,
            "status": "scored",
            "action": str(recipe.get("kind") or "unknown"),
            "task": task,
            "isolation": isolation,
            "has_isolation": True,
        }
        if suite == "verb_switch":
            behaviors, grasp_summary = _score_verb_switch(frames, schedule, arm, contacts)
            rec["behaviors"] = behaviors
            rec["grasp"] = grasp_summary
            rec["attained"] = bool(behaviors.get(rec["action"], False))
        else:
            rec.update(_score_contact_primitive(frames, schedule, arm, contacts))
        return rec
    except Exception as exc:
        return {
            "suite": suite,
            "key": case_key,
            "status": "execution_error",
            "action": str(recipe.get("kind") or "unknown"),
            "task": task,
            "error": repr(exc),
        }
    finally:
        if policy is not None:
            try:
                policy.close()
            except Exception:
                pass
        adapter.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Standalone RoboAtomic Track I Core episode worker")
    ap.add_argument("--schedule", type=Path, required=True)
    ap.add_argument("--schedules-dir", type=Path, required=True)
    ap.add_argument("--robodojo-root", type=Path, required=True)
    ap.add_argument("--suite", choices=("verb_switch", "contact_primitives"), required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layout-id", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--policy-url", required=True)
    ap.add_argument("--protocol", default="xpolicylab")
    ap.add_argument("--replan-steps", type=int, default=16)
    ap.add_argument("--no-unit-quat", action="store_true")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    rec = run_core_case(
        schedule_path=args.schedule,
        schedules_dir=args.schedules_dir,
        robodojo_root=args.robodojo_root,
        suite=args.suite,
        case_key=args.key,
        task=args.task,
        seed=args.seed,
        layout_id=args.layout_id,
        gpu=args.gpu,
        policy_url=args.policy_url,
        protocol=args.protocol,
        replan_steps=args.replan_steps,
        unit_quat=not args.no_unit_quat,
        run_dir=args.run_dir,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if rec.get("status") == "scored" else 1


if __name__ == "__main__":
    import sys

    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
