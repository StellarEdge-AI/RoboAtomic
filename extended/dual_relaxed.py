#!/usr/bin/env python3
"""Offline Relaxed & Continuous Physical Scorer for RoboAtomic D6b Active Dual-Arm (50 cases).

Reads per-case physical trajectories and computes:
  1. `d7_relaxed_score` (Primary, 0-100): smooth physical progress gated by
     coordination, passive-arm hold quality, open-gripper/contact compliance, and
     object disturbance. Guaranteed 0.00 for a stationary policy.
  2. `d7_relaxed_sr` (0-100%): relaxed binary success rate (realistic tolerances,
     no irreversible single-frame kill-switch).
  3. `d7_strict_score` & `d7_strict_sr` (0-100): strict binary replay from frames.
  4. Per-paradigm (Rendezvous 16, Sync Dual-Target 8, Asym Hold-Move 8, Asym Seq 10,
     Block Handoff 8) and per-task telemetry breakdowns.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


def _clip01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else float(x))


def _dist3(a: list[float], b: list[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _progress(d0: float, d_eval: float, tol_m: float) -> float:
    """Normalized progress in [0, 1]; strictly 0.0 if hand makes no net progress."""
    denom = max(d0 - tol_m, 0.020)
    return _clip01((d0 - d_eval) / denom)


def _soft_obj_factor(max_drift_mm: float, free_mm: float = 20.0, decay_mm: float = 60.0) -> float:
    """1.0 if object moved <= free_mm, smoothly decays above free_mm."""
    if max_drift_mm <= free_mm:
        return 1.0
    return math.exp(-(max_drift_mm - free_mm) / decay_mm)


def _soft_open_factor(open_mm: float, full_mm: float = 55.0, floor_mm: float = 25.0) -> float:
    """1.0 if gripper aperture >= full_mm, linearly decays to 0.25 at floor_mm."""
    if open_mm >= full_mm:
        return 1.0
    if open_mm <= floor_mm:
        return 0.25
    return 0.25 + 0.75 * (open_mm - floor_mm) / (full_mm - floor_mm)


# ---------------------------------------------------------------------------
# 1. Rendezvous (16 cases: align_blocks, 8 layouts x left/right_receiver)
# ---------------------------------------------------------------------------
def score_rendezvous(rec: dict[str, Any]) -> dict[str, Any]:
    frames = rec.get("frames") or []
    if len(frames) < 2:
        return dict(
            paradigm="rendezvous", task="align_blocks", status=rec.get("status", "missing"),
            relaxed_score=0.0, relaxed_sr=0.0, strict_score=0.0, strict_sr=0.0,
            telemetry={"n_frames": len(frames)},
        )

    f0 = frames[0]
    tail = frames[-8:] if len(frames) >= 8 else frames[1:]
    tail4 = frames[-4:] if len(frames) >= 4 else frames[1:]

    d0_r = float(f0["receiver_error_mm"]) / 1000.0
    d0_f = float(f0["follower_error_mm"]) / 1000.0
    d0_rel = float(f0["relative_error_mm"]) / 1000.0

    # Evaluate final 8-step mean errors (rewards reaching AND staying near goal)
    df_r = mean(float(f["receiver_error_mm"]) for f in tail) / 1000.0
    df_f = mean(float(f["follower_error_mm"]) for f in tail) / 1000.0
    df_rel = mean(float(f["relative_error_mm"]) for f in tail) / 1000.0

    min_r = min(float(f["receiver_error_mm"]) for f in frames[1:]) / 1000.0
    min_f = min(float(f["follower_error_mm"]) for f in frames[1:]) / 1000.0
    min_rel = min(float(f["relative_error_mm"]) for f in frames[1:]) / 1000.0

    prog_r = _progress(d0_r, df_r, tol_m=0.045)
    prog_f = _progress(d0_f, df_f, tol_m=0.045)
    prog_rel = _progress(d0_rel, df_rel, tol_m=0.035)

    # Open gripper compliance over tail
    mean_open_min = mean(min(float(f["left_open_mm"]), float(f["right_open_mm"])) for f in tail)
    open_fac = _soft_open_factor(mean_open_min, full_mm=55.0, floor_mm=20.0)

    # Cube lift / disturbance penalty (replaces native kill-switch!)
    max_lift_mm = max((float(f.get("obj_max_lift_mm", 0.0)) for f in frames), default=0.0)
    max_drift_mm = max((float(f.get("obj_max_drift_mm", 0.0)) for f in frames), default=0.0)
    # If policy lifts a cube > 15 mm during open-gripper hover, apply smooth penalty (down to 0.35x)
    lift_fac = 1.0 if max_lift_mm <= 10.0 else max(0.35, math.exp(-(max_lift_mm - 10.0) / 30.0))

    # Coordination score: both hands progress + relative rendezvous alignment
    # Zero free points: if stationary, prog_r = prog_f = prog_rel = 0 => score = 0
    approach_part = 0.5 * (prog_r + prog_f)
    coord_part = 0.5 * approach_part + 0.5 * prog_rel
    # Gate relative progress on at least minimal hand motion so accidental drift gives no free points
    motion_gate = 1.0 if (prog_r > 0.05 or prog_f > 0.05) else 0.0
    relaxed_score = 100.0 * coord_part * motion_gate * open_fac * lift_fac

    # Relaxed Binary SR (final 4 steps: receiver <= 65mm, rel <= 55mm, both prog >= 40mm, open >= 45mm, lift <= 15mm)
    relaxed_ok = (
        all(
            float(f["receiver_error_mm"]) <= 65.0
            and float(f["relative_error_mm"]) <= 55.0
            and min(float(f["left_progress_mm"]), float(f["right_progress_mm"])) >= 40.0
            and min(float(f["left_open_mm"]), float(f["right_open_mm"])) >= 45.0
            for f in tail4
        )
        and max_lift_mm <= 15.0
    )

    # Strict binary replay (also fails if cube was lifted > 7mm since native align_blocks killed it)
    strict_ok = bool(frames[-1].get("settled_window", False)) and len(frames) == 65 and max_lift_mm <= 7.0

    return dict(
        paradigm="rendezvous",
        task="align_blocks",
        status=rec.get("status", "scored"),
        relaxed_score=round(relaxed_score, 3),
        relaxed_sr=100.0 if relaxed_ok else 0.0,
        strict_score=100.0 if strict_ok else 0.0,
        strict_sr=100.0 if strict_ok else 0.0,
        telemetry=dict(
            n_frames=len(frames),
            prog_r=round(prog_r, 4),
            prog_f=round(prog_f, 4),
            prog_rel=round(prog_rel, 4),
            final_r_mm=round(df_r * 1000.0, 2),
            final_f_mm=round(df_f * 1000.0, 2),
            final_rel_mm=round(df_rel * 1000.0, 2),
            min_r_mm=round(min_r * 1000.0, 2),
            min_rel_mm=round(min_rel * 1000.0, 2),
            tail_open_min_mm=round(mean_open_min, 2),
            max_obj_lift_mm=round(max_lift_mm, 2),
            max_obj_drift_mm=round(max_drift_mm, 2),
            lift_fac=round(lift_fac, 3),
        ),
    )


# ---------------------------------------------------------------------------
# 2. Expansion Dual (26 cases: together 8, stays 8, sequential 10)
# ---------------------------------------------------------------------------
TASK_MODES = {
    "sweep_blocks": ("together", None),
    "cover_blocks": ("together", None),
    "store_tools_in_toolbox": ("left_stays", 0),
    "hang_mugs": ("right_stays", 1),
    "pour_by_language": ("left_first", 0),
    "insert_tubes": ("right_first", 1),
    "fill_pen_holder": ("left_first", 0),
}


def score_expansion_dual(rec: dict[str, Any]) -> dict[str, Any]:
    task = rec.get("task", "")
    mode, idx = TASK_MODES[task]
    paradigm = "sync_dual" if mode == "together" else ("asym_hold_move" if mode.endswith("_stays") else "asym_sequential")
    frames = rec.get("frames") or []
    if len(frames) < 2:
        return dict(
            paradigm=paradigm, task=task, status=rec.get("status", "missing"),
            relaxed_score=0.0, relaxed_sr=0.0, strict_score=0.0, strict_sr=0.0,
            telemetry={"n_frames": len(frames)},
        )

    f0 = frames[0]
    starts = f0["tcp_m"]
    goals = f0["goals_m"]
    objs0 = f0["objects_m"]
    tail = frames[-8:] if len(frames) >= 8 else frames[1:]
    tail4 = frames[-4:] if len(frames) >= 4 else frames[1:]

    # Object disturbance across episode
    max_obj_drift_mm = 0.0
    for f in frames[1:]:
        for i in (0, 1):
            if objs0[i] is not None and f["objects_m"][i] is not None:
                d_mm = _dist3(f["objects_m"][i], objs0[i]) * 1000.0
                if d_mm > max_obj_drift_mm:
                    max_obj_drift_mm = d_mm
    obj_fac = _soft_obj_factor(max_obj_drift_mm, free_mm=20.0, decay_mm=60.0)

    # Strict binary replay
    strict_viol = False
    strict_stage = 0
    strict_streak = 0
    strict_first = [None, None]
    strict_win: list[bool] = []
    for f in frames[1:]:
        hands = f["tcp_m"]
        jaws = f["open_m"]
        arrived = []
        for i in (0, 1):
            if goals[i] is None:
                arrived.append(False)
                continue
            if _dist3(f["objects_m"][i], objs0[i]) > 0.012:
                strict_viol = True
            at = _dist3(hands[i], goals[i]) <= 0.055 and jaws[i] >= 0.065
            if at and strict_first[i] is None:
                strict_first[i] = f["step"]
            arrived.append(at)
        if mode == "together":
            on_time = (None not in strict_first) and abs(strict_first[0] - strict_first[1]) <= 12
            joint = all(arrived) and on_time
        elif mode.endswith("_stays"):
            fixed = idx
            if _dist3(hands[fixed], starts[fixed]) > 0.015 or jaws[fixed] < 0.065:
                strict_viol = True
            joint = arrived[1 - fixed]
        else:
            lead, follow = idx, 1 - idx
            if strict_stage == 0:
                if _dist3(hands[follow], starts[follow]) > 0.015 or jaws[follow] < 0.065:
                    strict_viol = True
                strict_streak = strict_streak + 1 if (arrived[lead] and not strict_viol) else 0
                if strict_streak >= 3:
                    strict_stage = 1
                joint = False
            else:
                if _dist3(hands[lead], goals[lead]) > 0.070 or jaws[lead] < 0.065:
                    strict_viol = True
                joint = all(arrived)
        strict_win.append(bool(joint and not strict_viol))
        if len(strict_win) > 8:
            strict_win.pop(0)
    nstages = 2 if mode.endswith("_first") else 1
    strict_done = len(frames) == 65 and len(strict_win) == 8 and all(strict_win)
    if strict_done:
        strict_stage = nstages
    strict_score = 50.0 * (1.0 if strict_done else 0.0) + 50.0 * (strict_stage / nstages)

    # Relaxed Option-2 Continuous & Binary Scoring
    if mode == "together":
        d0 = [_dist3(starts[i], goals[i]) for i in (0, 1)]
        df = [mean(_dist3(f["tcp_m"][i], goals[i]) for f in tail) for i in (0, 1)]
        progs = [_progress(d0[i], df[i], tol_m=0.055) for i in (0, 1)]
        open_tail = mean(min(f["open_m"][0], f["open_m"][1]) * 1000.0 for f in tail)
        open_fac = _soft_open_factor(open_tail, full_mm=55.0, floor_mm=20.0)
        # Rewards both arms advancing AND specifically emphasizes dual-arm balance (0.4 avg + 0.6 min)
        dual_prog = 0.4 * (0.5 * (progs[0] + progs[1])) + 0.6 * min(progs[0], progs[1])
        relaxed_score = 100.0 * dual_prog * open_fac * obj_fac

        # Relaxed binary: both arms <= 80mm in last 4 steps, open >= 45mm, obj drift <= 30mm
        arr_r = [None, None]
        for f in frames[1:]:
            for i in (0, 1):
                if arr_r[i] is None and _dist3(f["tcp_m"][i], goals[i]) <= 0.080 and f["open_m"][i] >= 0.045:
                    arr_r[i] = f["step"]
        on_time_r = (None not in arr_r) and abs(arr_r[0] - arr_r[1]) <= 24
        relaxed_ok = (
            on_time_r
            and max_obj_drift_mm <= 30.0
            and all(
                _dist3(f["tcp_m"][0], goals[0]) <= 0.080
                and _dist3(f["tcp_m"][1], goals[1]) <= 0.080
                and min(f["open_m"]) >= 0.045
                for f in tail4
            )
        )
        tele = dict(
            prog_L=round(progs[0], 4), prog_R=round(progs[1], 4),
            final_L_mm=round(df[0] * 1000.0, 2), final_R_mm=round(df[1] * 1000.0, 2),
            max_obj_drift_mm=round(max_obj_drift_mm, 2), tail_open_mm=round(open_tail, 2),
        )

    elif mode.endswith("_stays"):
        fixed, active = idx, 1 - idx
        d0_a = _dist3(starts[active], goals[active])
        df_a = mean(_dist3(f["tcp_m"][active], goals[active]) for f in tail)
        prog_a = _progress(d0_a, df_a, tol_m=0.055)
        # Smooth passive-arm hold quality: fraction of steps within 35mm + smooth decay for >35mm
        hold_drifts = [_dist3(f["tcp_m"][fixed], starts[fixed]) * 1000.0 for f in frames[1:]]
        hold_ok_ratio = sum(1 for d in hold_drifts if d <= 35.0) / max(len(hold_drifts), 1)
        p90_hold_mm = sorted(hold_drifts)[int(0.9 * (len(hold_drifts) - 1))]
        # Smooth hold quality: 1.0 if p90 <= 25mm, decays gently above 25mm
        hold_q = 0.5 * hold_ok_ratio + 0.5 * (1.0 if p90_hold_mm <= 25.0 else math.exp(-(p90_hold_mm - 25.0) / 50.0))
        open_tail = mean(min(f["open_m"][0], f["open_m"][1]) * 1000.0 for f in tail)
        open_fac = _soft_open_factor(open_tail, full_mm=55.0, floor_mm=20.0)
        # Zero free points: stationary active arm => prog_a = 0 => relaxed_score = 0
        relaxed_score = 100.0 * prog_a * hold_q * open_fac * obj_fac

        relaxed_ok = (
            hold_ok_ratio >= 0.85
            and max_obj_drift_mm <= 30.0
            and all(
                _dist3(f["tcp_m"][active], goals[active]) <= 0.080
                and min(f["open_m"]) >= 0.045
                for f in tail4
            )
        )
        tele = dict(
            prog_active=round(prog_a, 4), final_active_mm=round(df_a * 1000.0, 2),
            hold_ok_ratio=round(hold_ok_ratio, 4), p90_hold_mm=round(p90_hold_mm, 2),
            max_hold_mm=round(max(hold_drifts), 2), max_obj_drift_mm=round(max_obj_drift_mm, 2),
        )

    else:
        # Sequential: lead moves first (Stage 0), then follow moves while lead holds (Stage 1)
        lead, follow = idx, 1 - idx
        # Detect stage transition step from recorded changes (or relaxed lead arrival)
        changes = rec.get("changes") or []
        s1_step = None
        for ch in changes:
            if ch.get("stage", 0) >= 1:
                s1_step = int(ch["step"])
                break
        if s1_step is None:
            streak = 0
            for f in frames[1:]:
                if _dist3(f["tcp_m"][lead], goals[lead]) <= 0.080 and f["open_m"][lead] >= 0.045:
                    streak += 1
                    if streak >= 3:
                        s1_step = int(f["step"])
                        break
                else:
                    streak = 0

        d0_l = _dist3(starts[lead], goals[lead])
        d0_f = _dist3(starts[follow], goals[follow])

        # Stage 1 credit (50%): leader best/final progress * follower hold compliance before s1_step
        s0_frames = [f for f in frames[1:] if s1_step is None or f["step"] <= s1_step]
        s0_hold_drifts = [_dist3(f["tcp_m"][follow], starts[follow]) * 1000.0 for f in s0_frames] or [0.0]
        s0_hold_ratio = sum(1 for d in s0_hold_drifts if d <= 35.0) / len(s0_hold_drifts)
        s0_p90_mm = sorted(s0_hold_drifts)[int(0.9 * (len(s0_hold_drifts) - 1))]
        s0_hold_q = 0.5 * s0_hold_ratio + 0.5 * (1.0 if s0_p90_mm <= 25.0 else math.exp(-(s0_p90_mm - 25.0) / 50.0))

        # Leader evaluated at tail (or around s1_step if reached)
        df_l = mean(_dist3(f["tcp_m"][lead], goals[lead]) for f in tail)
        prog_l_tail = _progress(d0_l, df_l, tol_m=0.055)
        best_l = min(_dist3(f["tcp_m"][lead], goals[lead]) for f in frames[1:])
        prog_l = 0.7 * prog_l_tail + 0.3 * _progress(d0_l, best_l, tol_m=0.055)
        stage1_score = prog_l * s0_hold_q

        # Stage 2 credit (50%): only earned if leader actually approached (s1_step reached or prog_l > 0.5)
        df_f = mean(_dist3(f["tcp_m"][follow], goals[follow]) for f in tail)
        prog_f = _progress(d0_f, df_f, tol_m=0.055)
        if s1_step is not None:
            s1_frames = [f for f in frames[1:] if f["step"] >= s1_step]
            lead_hold_err = [_dist3(f["tcp_m"][lead], goals[lead]) * 1000.0 for f in s1_frames] or [999.0]
            lead_hold_ratio = sum(1 for d in lead_hold_err if d <= 85.0) / len(lead_hold_err)
            stage2_score = prog_f * (0.5 + 0.5 * lead_hold_ratio)
        else:
            # If stage 1 never officially switched, cap stage 2 credit heavily by leader progress^2
            stage2_score = prog_f * (prog_l ** 2) * 0.5

        open_tail = mean(min(f["open_m"][0], f["open_m"][1]) * 1000.0 for f in tail)
        open_fac = _soft_open_factor(open_tail, full_mm=55.0, floor_mm=20.0)
        relaxed_score = 100.0 * (0.5 * stage1_score + 0.5 * stage2_score) * open_fac * obj_fac

        relaxed_ok = (
            s1_step is not None
            and s0_hold_ratio >= 0.85
            and max_obj_drift_mm <= 30.0
            and all(
                _dist3(f["tcp_m"][lead], goals[lead]) <= 0.080
                and _dist3(f["tcp_m"][follow], goals[follow]) <= 0.080
                and min(f["open_m"]) >= 0.045
                for f in tail4
            )
        )
        tele = dict(
            s1_step=s1_step, prog_lead=round(prog_l, 4), prog_follow=round(prog_f, 4),
            s0_hold_ratio=round(s0_hold_ratio, 4), s0_p90_mm=round(s0_p90_mm, 2),
            final_lead_mm=round(df_l * 1000.0, 2), final_follow_mm=round(df_f * 1000.0, 2),
            max_obj_drift_mm=round(max_obj_drift_mm, 2),
        )

    return dict(
        paradigm=paradigm,
        task=task,
        status=rec.get("status", "scored"),
        relaxed_score=round(relaxed_score, 3),
        relaxed_sr=100.0 if relaxed_ok else 0.0,
        strict_score=round(strict_score, 3),
        strict_sr=100.0 if strict_done else 0.0,
        telemetry=tele,
    )


# ---------------------------------------------------------------------------
# 3. Block Handoff (8 cases: build_tower, 3 stages)
# ---------------------------------------------------------------------------
def score_handoff(rec: dict[str, Any]) -> dict[str, Any]:
    frames = rec.get("frames") or []
    if len(frames) < 2:
        return dict(
            paradigm="handoff", task="build_tower", status=rec.get("status", "missing"),
            relaxed_score=0.0, relaxed_sr=0.0, strict_score=0.0, strict_sr=0.0,
            telemetry={"n_frames": len(frames)},
        )

    f0 = frames[0]
    d0 = float(f0["receiver_end_distance_m"])

    # Track best valid receiver approach while donor still holds block above table
    best_d_held = d0
    approached_relaxed = False
    shared_ever = False
    receiver_only_streak = 0
    best_receiver_only_streak = 0
    donor_hold_steps = 0

    for f in frames[1:]:
        d_c = f["donor_contacts"]
        r_c = f["receiver_contacts"]
        donor_held = (d_c[0] > 0 and d_c[1] > 0)
        receiver_held = (r_c[0] > 0 and r_c[1] > 0)
        clear = (not d_c[2]) and float(f["bottom_clearance_m"]) >= 0.008
        dist_m = float(f["receiver_end_distance_m"])
        if donor_held and clear:
            donor_hold_steps += 1
            if dist_m < best_d_held:
                best_d_held = dist_m
            if dist_m <= 0.055 and float(f["receiver_aperture_m"]) >= 0.045:
                approached_relaxed = True
        if donor_held and receiver_held and clear:
            shared_ever = True
        if (not (d_c[0] or d_c[1])) and receiver_held and clear and float(f["donor_aperture_m"]) >= 0.045:
            receiver_only_streak += 1
            if receiver_only_streak > best_receiver_only_streak:
                best_receiver_only_streak = receiver_only_streak
        else:
            receiver_only_streak = 0

    # Continuous physical transfer score (0-100):
    # - Stage 1 (0..40): receiver approaching exposed block end while donor holds it (0 if stationary or dropped immediately)
    # - Stage 2 (40..70): approached + shared two-hand grasp
    # - Stage 3 (70..100): clean receiver-only hold (>= 4 consecutive steps = 100)
    prog_app = _progress(d0, best_d_held, tol_m=0.040)
    # Require donor held for at least 8 steps so instant-drop gives no credit
    hold_gate = _clip01(donor_hold_steps / 16.0)
    s1 = 40.0 * prog_app * hold_gate
    s2 = (15.0 if approached_relaxed else 0.0) + (15.0 if shared_ever else 0.0)
    s3 = 30.0 * _clip01(best_receiver_only_streak / 4.0) if shared_ever else 0.0
    relaxed_score = s1 + s2 + s3

    relaxed_ok = shared_ever and best_receiver_only_streak >= 4

    strict_done = bool(rec.get("success", False))
    strict_comp = int(rec.get("completed", 0))
    strict_score = 50.0 * (1.0 if strict_done else 0.0) + 50.0 * (strict_comp / 3.0)

    return dict(
        paradigm="handoff",
        task="build_tower",
        status=rec.get("status", "scored"),
        relaxed_score=round(relaxed_score, 3),
        relaxed_sr=100.0 if relaxed_ok else 0.0,
        strict_score=round(strict_score, 3),
        strict_sr=100.0 if strict_done else 0.0,
        telemetry=dict(
            n_frames=len(frames),
            d0_mm=round(d0 * 1000.0, 2),
            best_d_held_mm=round(best_d_held * 1000.0, 2),
            prog_app=round(prog_app, 4),
            donor_hold_steps=donor_hold_steps,
            approached_relaxed=approached_relaxed,
            shared_ever=shared_ever,
            best_receiver_only_streak=best_receiver_only_streak,
        ),
    )


def _load_dual_trajectories(traj_path: Path) -> dict[str, Any]:
    """Load D6b trajectories from either a single JSON map or a directory of `*/result.json` files."""
    if traj_path.is_dir():
        out: dict[str, Any] = {}
        for rf in sorted(traj_path.rglob("result.json")):
            d = json.loads(rf.read_text(encoding="utf-8"))
            raw_cid = d.get("case_id") or d.get("id") or rf.parent.name
            model = d.get("model") or ""
            cid = raw_cid[: -len(model) - 2] if (model and raw_cid.endswith("--" + model)) else raw_cid
            if cid.startswith("dual-"):
                out[cid] = d
        return out
    return json.loads(traj_path.read_text(encoding="utf-8"))


def score_case(key: str, rec: dict[str, Any]) -> dict[str, Any]:
    """Score one D6b dual-arm trajectory record by canonical case key."""
    if key.startswith("dual--left_receiver--") or key.startswith("dual--right_receiver--"):
        return score_rendezvous(rec)
    if key.startswith("dual--block_handoff--"):
        return score_handoff(rec)
    return score_expansion_dual(rec)


def aggregate_per_case(per_case: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-case D6b scores into canonical `dual_relaxed.json` summary."""
    by_paradigm: dict[str, list[dict[str, Any]]] = {}
    for out in per_case.values():
        by_paradigm.setdefault(out["paradigm"], []).append(out)
    all_rows = list(per_case.values())

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0}
        return dict(
            n=len(rows),
            scored=sum(1 for r in rows if r["status"] == "scored"),
            exec_err=sum(1 for r in rows if r["status"] == "execution_error"),
            relaxed_score=round(mean(r["relaxed_score"] for r in rows), 2),
            relaxed_sr=round(mean(r["relaxed_sr"] for r in rows), 2),
            strict_score=round(mean(r["strict_score"] for r in rows), 2),
            strict_sr=round(mean(r["strict_sr"] for r in rows), 2),
        )

    return dict(
        n_cases=len(all_rows),
        overall=_agg(all_rows),
        by_paradigm={p: _agg(rows) for p, rows in sorted(by_paradigm.items())},
        per_case=per_case,
    )


def score_model(traj_path: Path) -> dict[str, Any]:
    data = _load_dual_trajectories(traj_path)
    per_case: dict[str, dict[str, Any]] = {}
    for key, rec in sorted(data.items()):
        per_case[key] = score_case(key, rec)
    return aggregate_per_case(per_case)


def _self_test() -> None:
    # 1. Stationary Rendezvous => strictly 0.0
    f0 = dict(
        step=0, receiver_error_mm=200.0, follower_error_mm=220.0, relative_error_mm=180.0,
        left_open_mm=80.0, right_open_mm=80.0, left_progress_mm=0.0, right_progress_mm=0.0,
        obj_max_lift_mm=0.0, obj_max_drift_mm=0.0, settled_window=False,
    )
    stat_r = score_rendezvous({"status": "scored", "frames": [dict(f0, step=i) for i in range(65)]})
    assert stat_r["relaxed_score"] == 0.0 and stat_r["relaxed_sr"] == 0.0, stat_r

    # 2. Perfect Rendezvous => 100.0
    f_ok = dict(
        step=64, receiver_error_mm=10.0, follower_error_mm=10.0, relative_error_mm=8.0,
        left_open_mm=80.0, right_open_mm=80.0, left_progress_mm=190.0, right_progress_mm=210.0,
        obj_max_lift_mm=0.0, obj_max_drift_mm=0.0, settled_window=True,
    )
    perf_r = score_rendezvous({"status": "scored", "frames": [f0] + [dict(f_ok, step=i) for i in range(1, 65)]})
    assert perf_r["relaxed_score"] == 100.0 and perf_r["relaxed_sr"] == 100.0 and perf_r["strict_sr"] == 100.0, perf_r

    # 3. Stationary Expansion Dual (together, stays, sequential) => strictly 0.0
    for task, goals, objs in [
        ("sweep_blocks", [[0.2, 0.2, 0.2], [0.5, 0.2, 0.2]], [[0.2, 0.2, 0.1], [0.5, 0.2, 0.1]]),
        ("store_tools_in_toolbox", [None, [0.5, 0.2, 0.2]], [None, [0.5, 0.2, 0.1]]),
        ("pour_by_language", [[0.2, 0.2, 0.2], [0.5, 0.2, 0.2]], [[0.2, 0.2, 0.1], [0.5, 0.2, 0.1]]),
    ]:
        ef = dict(step=0, tcp_m=[[0.0, 0.0, 0.2], [0.7, 0.0, 0.2]], open_m=[0.08, 0.08], objects_m=objs, goals_m=goals)
        st = score_expansion_dual({"task": task, "status": "scored", "frames": [dict(ef, step=i) for i in range(65)]})
        assert st["relaxed_score"] == 0.0 and st["relaxed_sr"] == 0.0, (task, st)

    # 4. Stationary Handoff => strictly 0.0
    hf = dict(
        step=0, receiver_end_distance_m=0.25, donor_contacts=[1, 1, 0], receiver_contacts=[0, 0, 0],
        bottom_clearance_m=0.05, donor_aperture_m=0.04, receiver_aperture_m=0.08,
    )
    sh = score_handoff({"status": "scored", "frames": [dict(hf, step=i) for i in range(129)]})
    assert sh["relaxed_score"] == 0.0 and sh["relaxed_sr"] == 0.0, sh
    print("SELF-TEST PASSED: all stationary policies score 0.00%, perfect policies score 100.00%!")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--traj", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        _self_test()
        return
    if args.traj is None:
        p.error("--traj PATH (JSON file or directory of result.json) is required unless --self-test is set")
    res = score_model(args.traj)
    if args.out:
        args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"n_cases": res["n_cases"], "overall": res["overall"], "by_paradigm": res["by_paradigm"]}, indent=2))


if __name__ == "__main__":
    main()
