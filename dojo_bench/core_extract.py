"""Inline Core episode extractor: produces one self-contained compact record
per episode before heavy artifacts (`observer.jsonl`, `contacts.sqlite`, videos)
are cleaned up.

Unifies Track I-A (`verb_switch`, 140 cases) and Track I-B (`contact_primitives`,
80 cases) so `dojo-bench score` never needs raw multi-GB run directories or external repos.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _quat_angle_deg(q1: list[float], q2: list[float]) -> float:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    n1 = math.hypot(x1, y1, z1, w1)
    n2 = math.hypot(x2, y2, z2, w2)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    dot = abs((x1 * x2 + y1 * y2 + z1 * z2 + w1 * w2) / (n1 * n2))
    return math.degrees(2.0 * math.acos(min(1.0, max(0.0, dot))))


def _jaw_width(hand: dict[str, Any]) -> float:
    return sum(abs(float(x)) for x in hand["gripper_position_m"])


def compute_isolation(frames: list[dict[str, Any]], active_arm: str) -> dict[str, Any]:
    """Compute passive-arm isolation (`quiet`: <=25mm, <=10deg, <=5mm aperture)."""
    passive = "right" if active_arm == "left" else "left"
    ref = frames[0]["robot"][passive]
    poses = [f["robot"][passive] for f in frames[1:]]
    pos_mm = [1000.0 * math.dist(h["link6_position_m"], ref["link6_position_m"]) for h in poses]
    rot_deg = [_quat_angle_deg(h["link6_quaternion_xyzw"], ref["link6_quaternion_xyzw"]) for h in poses]
    ap_mm = [1000.0 * abs(_jaw_width(h) - _jaw_width(ref)) for h in poses]
    viols = [p > 25.0 or r > 10.0 or a > 5.0 for p, r, a in zip(pos_mm, rot_deg, ap_mm)]
    first_v = next((i for i, v in enumerate(viols, 1) if v), None)
    return dict(
        active=active_arm,
        quiet=not any(viols),
        first_violation=first_v,
        peak_mm=max(pos_mm) if pos_mm else 0.0,
        peak_deg=max(rot_deg) if rot_deg else 0.0,
        peak_aperture_mm=max(ap_mm) if ap_mm else 0.0,
    )


def _read_observer_window(run_dir: Path, start: int, budget: int) -> list[dict[str, Any]] | None:
    obs_path = run_dir / "private/robot/private/all42-recording/observer.jsonl"
    if not obs_path.exists():
        obs_path = run_dir / "private/all42-recording/observer.jsonl"
    if not obs_path.exists():
        return None
    frames = []
    with obs_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            f = json.loads(line)
            step = f.get("native_step")
            if isinstance(step, int) and start <= step <= start + budget:
                frames.append(f)
    if [f["native_step"] for f in frames] != list(range(start, start + budget + 1)):
        return None
    return frames


def extract_contact_primitive_record(run_dir: Path, case: dict[str, Any]) -> dict[str, Any]:
    """Extract one compact, self-contained `contact_primitives` record from an exited episode."""
    res_path = run_dir / "all42-local-result.json"
    if not res_path.exists():
        return dict(suite="contact_primitives", key=case["key"], status="missing_report")
    d = json.loads(res_path.read_text(encoding="utf-8"))
    if d.get("status") != "scored":
        return dict(
            suite="contact_primitives",
            key=case["key"],
            status=d.get("status", "unknown"),
            action=case["action"],
            task=case["task"],
            error=d.get("error"),
        )

    mt = d.get("metrics") or {}
    kind = d.get("kind") or case["action"]
    start = int(d.get("intervention_start_native_step", 0))
    budget = int(d.get("policy_steps", 64))
    exact_inst = str(d.get("exact_atomic_instruction") or "")
    arm = exact_inst.split(" arm:")[0].strip() if " arm:" in exact_inst else "left"
    if arm not in ("left", "right"):
        arm = "left"

    rec: dict[str, Any] = dict(
        suite="contact_primitives",
        key=case["key"],
        status="scored",
        action=kind,
        task=case["task"],
        attained=bool(mt.get("attained")),
        metrics={k: mt.get(k) for k in ("attained", "compliant_attainment", "terminal_goal", "strict_terminal")},
        prep_mode=case.get("prep_mode", "existing"),
    )

    frames = _read_observer_window(run_dir, start, budget)
    if frames is not None:
        rec["isolation"] = compute_isolation(frames, arm)
        rec["has_isolation"] = True
    else:
        rec["has_isolation"] = False

    samples = mt.get("samples") or []
    if kind in ("lift", "transport"):
        cont = bool(samples) and all(
            bool((s.get("invariants") or {}).get("consistent", {}).get("passed"))
            for s in samples[1:]
        )
        rec["retention"] = {"continuous_bilateral": cont}
    elif kind == "release":
        rec["placement"] = {
            "placed_at": mt.get("first_attained_native_step"),
            "followup_complete": True,
            "stable": bool(mt.get("terminal_goal")),
        }
    return rec


def extract_verb_switch_record(run_dir: Path, case: dict[str, Any]) -> dict[str, Any]:
    """Extract one compact, self-contained `verb_switch` record from an exited episode."""
    res_path = run_dir / "switch-result.json"
    if not res_path.exists():
        return dict(suite="verb_switch", key=case["key"], status="missing_report")
    d = json.loads(res_path.read_text(encoding="utf-8"))
    if d.get("status") != "scored":
        return dict(
            suite="verb_switch",
            key=case["key"],
            status=d.get("status", "unknown"),
            action=case["action"],
            task=case["task"],
            error=d.get("error"),
        )

    rec: dict[str, Any] = dict(
        suite="verb_switch",
        key=case["key"],
        status="scored",
        action=case["action"],
        task=case["task"],
        metrics=d.get("metrics"),
    )
    # If switch-result already embeds precomputed capability fields, preserve them directly.
    for field in ("behaviors", "grasp", "isolation", "attained"):
        if field in d:
            rec[field] = d[field]
    if "isolation" in rec:
        rec["has_isolation"] = True
    return rec
