"""Acquire a settled rigid snapshot for cohorts that failed before any prediction."""
import hashlib
from pathlib import Path

import numpy as np

from extended import visual_batch


# Counts below are calls to the native physics step, not robot actions.
SETTLE_STEPS = 120
OBSERVED_TAIL = 12


def eligible(records, expected):
    """Only retry a complete cohort of known restore failures, once in a fresh lane."""
    keys = [(r["case_id"], r["model"]) for r in records]
    if not expected or len(keys) != len(set(keys)) or set(keys) != set(expected):
        return False
    errors = ("restore mismatch:", "raw observation does not match shared scene:")
    return all(r["status"] == "preparation_error" and not r["forwards"]
               and not any(f["step"] > 0 for f in r["frames"])
               and not r.get("partial_video_sha256") and not r.get("video_sha256")
               and any(e in r.get("error", "") for e in errors) for r in records)


def _undispatched(a):
    if (a.env.take_action_cnt != [0] or a.native_actions_dispatched != 0
            or not a.env.success[0] or a.env.end_flag[0] or not a._native_validity()["valid"]):
        raise ValueError("settling requires a valid native scene before any model action")


def make_snapshot(adapter):
    """Settle once, then check two independent native restores at unchanged tolerances.

    No joints, poses, velocities, random seeds, or solver parameters are edited during
    settling. The caller uses Snapshot.restore and check_restore for every trial.
    """
    a = adapter
    _undispatched(a)
    manager = a.env.scene_manager.layout_manager
    if any(manager.get_layout_records(0, k) for k in ("Articulation", "Garment")):
        raise ValueError("this snapshot protocol covers only rigid task bodies")
    bodies = {r["inst_name"]: manager.get_scene_object(0, r["inst_name"])
              for r in manager.get_layout_records(0, "Rigid")}
    if not bodies:
        raise ValueError("empty native rigid inventory")

    peaks = {name: {"linear": 0., "angular": 0.} for name in bodies}
    for i in range(SETTLE_STEPS):
        a.env.sim_step(render=False)
        if i >= SETTLE_STEPS - OBSERVED_TAIL:
            for name, obj in bodies.items():
                v = np.asarray(visual_batch.numbers(obj._rigid_prim_view.get_velocities()[0]), dtype=float)
                if v.shape != (6,) or not np.isfinite(v).all():
                    raise ValueError(f"invalid native twist for {name}")
                for field, part in (("linear", v[:3]), ("angular", v[3:])):
                    peaks[name][field] = max(peaks[name][field], float(np.linalg.norm(part)))
    _undispatched(a)

    snapshot = visual_batch.Snapshot(a, minimum_rigid_bodies=1)
    first = snapshot.restore()
    second = snapshot.restore()
    delta = visual_batch.check_restore(first, second)
    _undispatched(a)
    snapshot.preparation_evidence = dict(
        version="settled-rigid-v1", physics_steps_before_snapshot=SETTLE_STEPS,
        observed_tail_steps=OBSERVED_TAIL, native_actions=0, maximum_native_twist=peaks,
        preflight_restore_delta=delta, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return snapshot
