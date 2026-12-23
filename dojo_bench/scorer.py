"""Standalone, self-contained RoboAtomic Six-Dimension scorer.

Computes the unified 6-dimension capability scorecard directly from archived
case-level JSON logs on a single CPU in <1 second:

  - D1 (15%): Instruction Following         — Track I-A (verb_switch, 140)
  - D2 (20%): Spatial Precision             — Track II  (spatial, 240: Place/Stop/Orient/Insert)
  - D3 (20%): Grasp & Object Stability      — Track I+III (Core + Long-Horizon placement)
  - D4 (15%): Long-Horizon Chaining         — Track III (50 Long-Horizon x 3 seeds, mean +- std)
  - D5 (10%): Visual Robustness             — Track IV  (108 Visual Stress x 3 seeds, 4-stage Macro Joint SR)
  - D6 (20%): Bimanual Coordination         — 0.5 * D6a (Idle-Arm Isolation, 220) + 0.5 * D6b (Active Dual-Arm, 50)

Zero paired-reference dependencies, zero hardcoded model lists or host paths.
"""
from __future__ import annotations

import collections
from datetime import datetime, timezone
import json
import math
from math import fsum
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from dojo_bench import BENCH_VERSION
from dojo_bench.manifest import load_manifest

SKIP_STATUSES = frozenset({
    "invalid_preparation",
    "executed_pending_scoring",
    "not_started",
    "preparation_error",
    None,
})

DIMS: dict[str, tuple[str, int]] = {
    "D1": ("Instruction Following", 15),
    "D2": ("Spatial Precision", 20),
    "D3": ("Grasp & Object Stability", 20),
    "D4": ("Long-Horizon Chaining", 15),
    "D5": ("Visual Robustness", 10),
    "D6": ("Bimanual Coordination", 20),
}

SPATIAL_CATEGORY_LABELS = {
    "3.1": "Place — Release Pose Accuracy",
    "3.2": "Stop — Open-Gripper Positioning",
    "3.3": "Orient — Held-Object Alignment",
    "3.4": "Insert — Tight Insertion & Assembly",
}

STAGES_ORDER = ("photometric", "table_texture", "distractors", "camera_jitter")
VARIANT_TO_STAGE = {
    "exposure_dark": "photometric",
    "exposure_overexposed": "photometric",
    "color_shift_cool": "photometric",
    "table_checker_cloth": "table_texture",
    "table_busy_plaid": "table_texture",
    "distractors_dense_near": "distractors",
    "camera_jitter_mild": "camera_jitter",
    "camera_jitter_strong": "camera_jitter",
}


def spatial_continuous_score(rec: dict[str, Any] | None, item: str) -> float:
    """Physics-based continuous spatial precision score in [0, 1].

    - `status != "scored"` (e.g. model `incomplete_execution`) -> 0.0
    - 3D translation error `d3 = hypot(xy_mm, height_mm)` decays linearly over 0..100 mm
    - Item 3.2 (open-gripper stop) uses 3D translation only
    - Items 3.1/3.3/3.4 combine `0.5 * pos + 0.5 * pos * ori`, where `ori` decays
      linearly over 0..45 deg on tilt and (when applicable) yaw.
    """
    if not rec or rec.get("status") != "scored":
        return 0.0
    fin = (rec.get("metrics") or {}).get("final") or {}
    xy, h = fin.get("xy_mm"), fin.get("height_mm")
    if xy is None or h is None:
        return 0.0
    d3 = math.hypot(float(xy), float(h))
    pos = max(0.0, 1.0 - d3 / 100.0)
    if item == "3.2":
        return pos
    tilt = float(fin.get("tilt_deg") or 0.0)
    yaw = float(fin.get("yaw_deg") or 0.0)
    ori = max(0.0, 1.0 - tilt / 45.0) * (max(0.0, 1.0 - yaw / 45.0) if yaw > 0.0 else 1.0)
    return 0.5 * pos + 0.5 * pos * ori


def load_run_dir(run_dir: Path) -> dict[str, Any]:
    """Load one self-contained canonical RoboAtomic model run directory."""
    rd = Path(run_dir).resolve()
    if not rd.is_dir():
        raise FileNotFoundError(f"Run directory not found: {rd}")

    meta_p = rd / "run_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    model = str(meta.get("model_name") or rd.name)
    ckpt = str(meta.get("checkpoint") or model)

    def _read(rel: str) -> Any:
        p = rd / rel
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    core_raw = _read("core/results.json") or {}
    core: dict[tuple[str, str], dict[str, Any]] = {}
    if "verb_switch" in core_raw and isinstance(core_raw["verb_switch"], dict) and "status" not in core_raw["verb_switch"]:
        for suite in ("verb_switch", "contact_primitives"):
            for k, v in (core_raw.get(suite) or {}).items():
                core[(suite, k)] = v
    else:
        for k, v in core_raw.items():
            if "::" in k:
                suite, key = k.split("::", 1)
                core[(suite, key)] = v

    long_dual_s0 = _read("long_dual/results.json") or {}
    long_seeds: dict[int, dict[str, Any]] = {0: long_dual_s0}
    for s in (1, 2):
        sd = _read(f"long_dual/long_seed{s}.json")
        if isinstance(sd, dict):
            long_seeds[s] = sd

    dual_relaxed = _read("long_dual/dual_relaxed.json")

    vis_seeds: dict[int, Any] = {}
    for s in (0, 1, 2):
        vd = _read(f"visual_stress/seed{s}.json")
        if vd is not None:
            vis_seeds[s] = vd
    if not vis_seeds and (rd / "visual_stress").is_dir():
        raw_vis = []
        for rf in sorted((rd / "visual_stress").glob("*/result.json")):
            try:
                raw_vis.append(json.loads(rf.read_text(encoding="utf-8")))
            except Exception:
                pass
        if raw_vis:
            vis_seeds[0] = raw_vis

    return dict(
        model=model,
        checkpoint=ckpt,
        run_dir=str(rd),
        meta=meta,
        core=core,
        spatial=_read("spatial/results.json") or {},
        long_dual=long_dual_s0,
        long_seeds=long_seeds,
        dual_relaxed=dual_relaxed,
        visual_stress_seeds=vis_seeds,
    )


def _score_long_single_seed(ext_results: dict[str, Any], long_manifest_keys: list[str]) -> dict[str, Any]:
    valid_keys = [k for k in long_manifest_keys if ext_results.get(k, {}).get("status") not in SKIP_STATUSES]
    n = len(valid_keys)
    if n == 0:
        return {"n": 0, "scored": 0, "success_pct": None, "stage_pct": None, "dim_score": None}
    scored = sum(1 for k in valid_keys if ext_results.get(k, {}).get("status") == "scored")
    succ = sum(
        1.0 for k in valid_keys
        if ext_results.get(k, {}).get("status") == "scored" and bool(ext_results[k].get("success"))
    )
    stage_sum = 0.0
    for k in valid_keys:
        d = ext_results.get(k, {})
        if d.get("status") == "scored" and d.get("nstages"):
            stage_sum += float(d.get("completed") or 0) / float(d["nstages"])
    succ_pct = 100.0 * succ / n
    stage_pct = 100.0 * stage_sum / n
    return {
        "n": n,
        "scored": scored,
        "success_pct": round(succ_pct, 2),
        "stage_pct": round(stage_pct, 2),
        "dim_score": round(0.5 * (succ_pct + stage_pct), 2),
    }


def _score_visual_stress_single_seed(records_raw: Any) -> dict[str, Any]:
    records = list(records_raw.values()) if isinstance(records_raw, dict) else list(records_raw or [])
    by_group: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in records:
        spec = rec.get("spec") or {}
        group = rec.get("group") or spec.get("group") or f"vis-{rec.get('base_task', rec.get('task'))}-l{rec.get('layout')}"
        variant = rec.get("variant") or spec.get("variant")
        if not variant:
            continue
        by_group.setdefault(group, {})[variant] = rec

    def _ok(r: dict[str, Any]) -> bool:
        return r.get("status") == "scored" and bool(r.get("success"))

    pairs: list[dict[str, Any]] = []
    for group, vmap in sorted(by_group.items()):
        ctrl = vmap.get("control")
        if ctrl is None:
            continue
        ctrl_ok = _ok(ctrl)
        for variant, pert in sorted(vmap.items()):
            if variant == "control":
                continue
            st = pert.get("stage") or VARIANT_TO_STAGE.get(variant, "other")
            pert_ok = _ok(pert)
            pairs.append({
                "group": group,
                "variant": variant,
                "stage": st,
                "ctrl_success": ctrl_ok,
                "pert_success": pert_ok,
                "joint_success": bool(ctrl_ok and pert_ok),
            })

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"pairs": 0, "ctrl_sr_pct": None, "pert_sr_pct": None, "joint_sr_pct": None, "retention_pct": None}
        cp = sum(1 for p in sub if p["ctrl_success"])
        pp = sum(1 for p in sub if p["pert_success"])
        jp = sum(1 for p in sub if p["joint_success"])
        return {
            "pairs": n,
            "ctrl_sr_pct": round(100.0 * cp / n, 2),
            "pert_sr_pct": round(100.0 * pp / n, 2),
            "joint_sr_pct": round(100.0 * jp / n, 2),
            "retention_pct": round(100.0 * jp / cp, 2) if cp > 0 else None,
        }

    by_stage = {st: _agg([p for p in pairs if p["stage"] == st]) for st in STAGES_ORDER}
    overall = _agg(pairs)
    jvals = [by_stage[s]["joint_sr_pct"] for s in STAGES_ORDER if by_stage[s]["joint_sr_pct"] is not None]
    rvals = [by_stage[s]["retention_pct"] for s in STAGES_ORDER if by_stage[s]["retention_pct"] is not None]
    return {
        "total_records": len(records),
        "overall": overall,
        "macro_joint_sr": round(mean(jvals), 2) if jvals else None,
        "macro_retention": round(mean(rvals), 2) if rvals else None,
        "by_stage": by_stage,
    }


def _mean_std(vals: list[float | None]) -> dict[str, Any]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return {"mean": None, "std": None, "values": []}
    return {
        "mean": round(mean(clean), 2),
        "std": round(stdev(clean), 2) if len(clean) >= 2 else 0.0,
        "values": clean,
    }


def _score_dual_relaxed(dual_data: dict[str, Any] | None) -> dict[str, Any]:
    if not dual_data:
        return {"n": 0, "relaxed_score": None, "relaxed_sr": None, "by_paradigm": {}}
    per_case = dual_data.get("per_case") or dual_data
    rows = [v for v in per_case.values() if isinstance(v, dict) and "relaxed_score" in v]
    if not rows:
        return {"n": 0, "relaxed_score": None, "relaxed_sr": None, "by_paradigm": {}}
    by_p: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_p[str(r.get("paradigm", "other"))].append(r)
    return {
        "n": len(rows),
        "relaxed_score": round(mean(float(r["relaxed_score"]) for r in rows), 2),
        "relaxed_sr": round(mean(float(r.get("relaxed_sr", 0.0)) for r in rows), 2),
        "by_paradigm": {
            p: {
                "n": len(rs),
                "relaxed_score": round(mean(float(r["relaxed_score"]) for r in rs), 2),
                "relaxed_sr": round(mean(float(r.get("relaxed_sr", 0.0)) for r in rs), 2),
            }
            for p, rs in sorted(by_p.items())
        },
    }


def _score_models_on_manifest(
    runs: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, float | None], dict[str, Any], collections.Counter]:
    models = [r["model"] for r in runs]
    by_m = {r["model"]: r for r in runs}
    dropped: collections.Counter = collections.Counter()

    def live_statuses(sts_list: list[list[str | None]], bucket: str) -> bool:
        for sts in sts_list:
            if any(s in SKIP_STATUSES for s in sts):
                dropped[bucket, "prep"] += 1
                return False
        return True

    def core_row(m: str, suite: str, key: str) -> dict[str, Any]:
        return by_m[m]["core"].get((suite, key), {})

    def core_live(ks: list[tuple[str, str]]) -> bool:
        return live_statuses([[core_row(m, s, k).get("status") for m in models] for s, k in ks], ks[0][0])

    def core_ok(m: str, s: str, k: str) -> bool:
        return core_row(m, s, k).get("status") == "scored"

    def mean_credit(cases: list[dict[str, float]]) -> dict[str, float | None]:
        n = len(cases)
        return {m: (100.0 * fsum(float(c[m]) for c in cases) / n) if n else None for m in models}

    # --- D1: Instruction Following (Track I-A verb_switch, 140) ---
    vs_keys = [r["key"] for r in manifest["suites"]["verb_switch"]]
    groups: dict[str, dict[str, str]] = collections.defaultdict(dict)
    for k in vs_keys:
        g, a = k.rsplit("--", 1)
        groups[g][a] = k

    def contrast(x: str, y: str, fn) -> list[dict[str, float]]:
        out = []
        for g in groups.values():
            if x in g and y in g and core_live([("verb_switch", g[x]), ("verb_switch", g[y])]):
                out.append({
                    m: float(
                        core_ok(m, "verb_switch", g[x])
                        and core_ok(m, "verb_switch", g[y])
                        and fn(core_row(m, "verb_switch", g[x])["behaviors"], core_row(m, "verb_switch", g[y])["behaviors"])
                    )
                    for m in models
                })
        return out

    d1_rg = contrast("reach", "grasp", lambda r, g: r["reach"] and g["grasp"] and not r["grasp"])
    d1_cg = contrast("close", "grasp", lambda c, g: c["close"] and g["grasp"] and not c["grasp"] and not g["close"])
    grasps = [k for k in vs_keys if k.endswith("--grasp") and core_live([("verb_switch", k)])]
    d1_fc = [
        {m: float(core_ok(m, "verb_switch", k) and core_row(m, "verb_switch", k)["grasp"]["first_objects"] == [core_row(m, "verb_switch", k)["grasp"]["target"]]) for m in models}
        for k in grasps
    ]
    d1_parts = [
        ("Reach vs Grasp Exclusivity", len(d1_rg), mean_credit(d1_rg)),
        ("Close vs Grasp Exclusivity", len(d1_cg), mean_credit(d1_cg)),
        ("First-Contact Target Grounding", len(d1_fc), mean_credit(d1_fc)),
    ]
    d1_scores = {
        m: mean(p[2][m] for p in d1_parts) if all(p[2][m] is not None for p in d1_parts) else None
        for m in models
    }

    # --- D2: Spatial Precision (Track II spatial, 240: Place / Stop / Orient / Insert) ---
    sp_by_item: dict[str, list[str]] = collections.defaultdict(list)
    for r in manifest["suites"]["spatial"]:
        sp_by_item[r["item"]].append(r["key"])
    d2_parts = []
    strict_all: list[dict[str, float]] = []
    for item in ("3.1", "3.2", "3.3", "3.4"):
        cases = []
        for k in sp_by_item[item]:
            sts = [by_m[m]["spatial"].get(k, {}).get("status") for m in models]
            if not live_statuses([sts], "spatial_" + item):
                continue
            cases.append({m: spatial_continuous_score(by_m[m]["spatial"].get(k), item) for m in models})
            strict_all.append({
                m: float(
                    by_m[m]["spatial"].get(k, {}).get("status") == "scored"
                    and bool((by_m[m]["spatial"][k].get("metrics") or {}).get("terminal"))
                )
                for m in models
            })
        d2_parts.append((SPATIAL_CATEGORY_LABELS[item], len(cases), mean_credit(cases)))
    d2_scores = {
        m: mean(p[2][m] for p in d2_parts) if all(p[2][m] is not None for p in d2_parts) else None
        for m in models
    }

    # --- D3: Grasp & Object Stability ---
    cp_rows = manifest["suites"]["contact_primitives"]
    held = [r["key"] for r in cp_rows if r["action"] in ("lift", "transport") and core_live([("contact_primitives", r["key"])])]
    rel = [
        r["key"] for r in cp_rows
        if r["action"] == "release"
        and core_live([("contact_primitives", r["key"])])
        and all(
            not core_ok(m, "contact_primitives", r["key"])
            or not (core_row(m, "contact_primitives", r["key"]).get("placement") or {}).get("placed_at")
            or bool((core_row(m, "contact_primitives", r["key"]).get("placement") or {}).get("followup_complete"))
            for m in models
        )
    ]
    ld_rows = manifest["suites"]["long_dual"]
    ld_meta = {r["key"]: r for r in ld_rows}
    long_keys_all = [r["key"] for r in ld_rows if r["family"] == "long"]
    long_live_s0 = [k for k in long_keys_all if live_statuses([[by_m[m]["long_dual"].get(k, {}).get("status") for m in models]], "long")]

    d3_lift = [
        {m: float(by_m[m]["long_dual"].get(k, {}).get("status") == "scored" and bool(by_m[m]["long_dual"][k].get("grasped"))) for m in models}
        for k in long_live_s0 if ld_meta[k].get("placement_task")
    ]
    d3_term = [{m: float(core_ok(m, "verb_switch", k) and bool(core_row(m, "verb_switch", k)["grasp"]["terminal"])) for m in models} for k in grasps]
    d3_cont = [{m: float(core_ok(m, "contact_primitives", k) and bool((core_row(m, "contact_primitives", k).get("retention") or {}).get("continuous_bilateral"))) for m in models} for k in held]
    d3_stab = [{m: float(core_ok(m, "contact_primitives", k) and (core_row(m, "contact_primitives", k).get("placement") or {}).get("stable") is True) for m in models} for k in rel]
    d3_parts = [
        ("Empty-Hand Grasp & Lift", len(d3_lift), mean_credit(d3_lift)),
        ("Terminal Grasp Hold", len(d3_term), mean_credit(d3_term)),
        ("Continuous Bilateral Contact", len(d3_cont), mean_credit(d3_cont)),
        ("Stable Handover Placement", len(d3_stab), mean_credit(d3_stab)),
    ]
    d3_scores = {
        m: mean(p[2][m] for p in d3_parts) if all(p[2][m] is not None for p in d3_parts) else None
        for m in models
    }

    # --- D4: Long-Horizon Chaining (3-seed Track III Long-Horizon, 50 cases/seed) ---
    d4_scores: dict[str, float | None] = {}
    d4_details: dict[str, Any] = {}
    for m in models:
        seeds_map = by_m[m]["long_seeds"]
        per_seed = {s: _score_long_single_seed(seeds_map[s], long_keys_all) for s in sorted(seeds_map)}
        dim_agg = _mean_std([per_seed[s]["dim_score"] for s in sorted(per_seed)])
        sr_agg = _mean_std([per_seed[s]["success_pct"] for s in sorted(per_seed)])
        st_agg = _mean_std([per_seed[s]["stage_pct"] for s in sorted(per_seed)])
        d4_scores[m] = dim_agg["mean"]
        d4_details[m] = {
            "seeds": sorted(per_seed),
            "score": dim_agg,
            "full_sr": sr_agg,
            "stage_progress": st_agg,
        }

    # --- D5: Visual Robustness (3-seed Track IV Visual Stress, 108 cases/seed, Macro Joint SR) ---
    d5_scores: dict[str, float | None] = {}
    d5_details: dict[str, Any] = {}
    for m in models:
        vseeds = by_m[m]["visual_stress_seeds"]
        per_seed = {s: _score_visual_stress_single_seed(vseeds[s]) for s in sorted(vseeds)}
        mj_agg = _mean_std([per_seed[s]["macro_joint_sr"] for s in sorted(per_seed)])
        mr_agg = _mean_std([per_seed[s]["macro_retention"] for s in sorted(per_seed)])
        cc_agg = _mean_std([per_seed[s]["overall"]["ctrl_sr_pct"] for s in sorted(per_seed)])
        d5_scores[m] = mj_agg["mean"]
        d5_details[m] = {
            "seeds": sorted(per_seed),
            "macro_joint_sr": mj_agg,
            "macro_retention": mr_agg,
            "clean_control_sr": cc_agg,
            "by_stage_retention": {
                st: _mean_std([per_seed[s]["by_stage"][st]["retention_pct"] for s in sorted(per_seed)])
                for st in STAGES_ORDER
            },
        }

    # --- D6: Bimanual Coordination = 0.5 * D6a (Idle-Arm Isolation) + 0.5 * D6b (Active Dual-Arm) ---
    cp_iso = [
        r["key"] for r in cp_rows
        if r["action"] in ("lift", "transport", "release")
        and all(
            core_row(m, "contact_primitives", r["key"]).get("status") != "scored"
            or core_row(m, "contact_primitives", r["key"]).get("has_isolation", "isolation" in core_row(m, "contact_primitives", r["key"]))
            for m in models
        )
        and core_live([("contact_primitives", r["key"])])
    ]
    d6a_cp = [{m: float(core_ok(m, "contact_primitives", k) and bool((core_row(m, "contact_primitives", k).get("isolation") or {}).get("quiet")) and bool(core_row(m, "contact_primitives", k).get("attained"))) for m in models} for k in cp_iso]
    vs_iso = [k for k in vs_keys if core_live([("verb_switch", k)])]
    d6a_vs = [{m: float(core_ok(m, "verb_switch", k) and bool((core_row(m, "verb_switch", k).get("isolation") or {}).get("quiet")) and bool(core_row(m, "verb_switch", k).get("attained"))) for m in models} for k in vs_iso]
    d6a_cp_sc = mean_credit(d6a_cp)
    d6a_vs_sc = mean_credit(d6a_vs)
    d6a_scores = {
        m: mean([d6a_cp_sc[m], d6a_vs_sc[m]]) if (d6a_cp_sc[m] is not None and d6a_vs_sc[m] is not None) else None
        for m in models
    }

    d6b_scores: dict[str, float | None] = {}
    d6b_details: dict[str, Any] = {}
    for m in models:
        dr = _score_dual_relaxed(by_m[m]["dual_relaxed"])
        d6b_scores[m] = dr["relaxed_score"]
        d6b_details[m] = dr

    d6_scores = {
        m: 0.5 * (d6a_scores[m] + d6b_scores[m]) if (d6a_scores[m] is not None and d6b_scores[m] is not None) else None
        for m in models
    }

    dims = {
        "D1": {"label": DIMS["D1"][0], "weight": 15, "scores": {m: round(d1_scores[m], 2) if d1_scores[m] is not None else None for m in models}, "components": [{"label": l, "n": n, "scores": {m: round(sc[m], 2) if sc[m] is not None else None for m in models}} for l, n, sc in d1_parts]},
        "D2": {"label": DIMS["D2"][0], "weight": 20, "scores": {m: round(d2_scores[m], 2) if d2_scores[m] is not None else None for m in models}, "components": [{"label": l, "n": n, "scores": {m: round(sc[m], 2) if sc[m] is not None else None for m in models}} for l, n, sc in d2_parts], "strict_sr_ref": {m: round(v, 2) if v is not None else None for m, v in mean_credit(strict_all).items()}},
        "D3": {"label": DIMS["D3"][0], "weight": 20, "scores": {m: round(d3_scores[m], 2) if d3_scores[m] is not None else None for m in models}, "components": [{"label": l, "n": n, "scores": {m: round(sc[m], 2) if sc[m] is not None else None for m in models}} for l, n, sc in d3_parts]},
        "D4": {"label": DIMS["D4"][0], "weight": 15, "scores": d4_scores, "details": d4_details},
        "D5": {"label": DIMS["D5"][0], "weight": 10, "scores": d5_scores, "details": d5_details},
        "D6": {
            "label": DIMS["D6"][0],
            "weight": 20,
            "scores": {m: round(d6_scores[m], 2) if d6_scores[m] is not None else None for m in models},
            "d6a_isolation": {m: round(d6a_scores[m], 2) if d6a_scores[m] is not None else None for m in models},
            "d6b_dual_relaxed": d6b_scores,
            "d6b_details": d6b_details,
        },
    }

    raw_dim_vals = {"D1": d1_scores, "D2": d2_scores, "D3": d3_scores, "D4": d4_scores, "D5": d5_scores, "D6": d6_scores}
    totals: dict[str, float | None] = {}
    for m in models:
        if all(raw_dim_vals[k][m] is not None for k in DIMS):
            tot = fsum(DIMS[k][1] * float(raw_dim_vals[k][m]) / 100.0 for k in DIMS)
            totals[m] = round(tot, 2)
        else:
            totals[m] = None

    extra = {"d4_multiseed": d4_details, "d5_multiseed": d5_details, "d6b_dual_relaxed": d6b_details}
    return dims, totals, extra, dropped


def score_run_dirs(
    run_dirs: list[Path],
    *,
    mode: str = "common",
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Score 1 or N canonical RoboAtomic run directories into a Six-Dimension scorecard."""
    manifest = load_manifest(manifest_path)
    runs = [load_run_dir(Path(d)) for d in run_dirs]
    if not runs:
        raise ValueError("At least one run directory is required")
    names = [r["model"] for r in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate model names in run_dirs: {names}")

    if mode == "common" or len(runs) == 1:
        dims, total, _, dropped = _score_models_on_manifest(runs, manifest)
    elif mode == "independent":
        per = [_score_models_on_manifest([r], manifest) for r in runs]
        dims = {}
        for dk in DIMS:
            base_d = dict(per[0][0][dk])
            base_d["scores"] = {r["model"]: per[i][0][dk]["scores"][r["model"]] for i, r in enumerate(runs)}
            if "details" in base_d:
                base_d["details"] = {r["model"]: per[i][0][dk]["details"][r["model"]] for i, r in enumerate(runs)}
            if "d6a_isolation" in base_d:
                base_d["d6a_isolation"] = {r["model"]: per[i][0][dk]["d6a_isolation"][r["model"]] for i, r in enumerate(runs)}
                base_d["d6b_dual_relaxed"] = {r["model"]: per[i][0][dk]["d6b_dual_relaxed"][r["model"]] for i, r in enumerate(runs)}
                base_d["d6b_details"] = {r["model"]: per[i][0][dk]["d6b_details"][r["model"]] for i, r in enumerate(runs)}
            dims[dk] = base_d
        total = {r["model"]: per[i][1][r["model"]] for i, r in enumerate(runs)}
        dropped = collections.Counter()
        for _, _, _, dr in per:
            dropped.update(dr)
    else:
        raise ValueError(f"Unknown scoring mode: {mode!r}")

    return dict(
        version=BENCH_VERSION,
        manifest_version=manifest["version"],
        scoring_mode=mode,
        snapshot_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        checkpoints={r["model"]: r["checkpoint"] for r in runs},
        dropped={f"{a}/{b}": n for (a, b), n in sorted(dropped.items())},
        dimensions=dims,
        total=total,
    )


def format_table(scorecard: dict[str, Any], *, markdown: bool = False) -> str:
    """Format a RoboAtomic 6-dimension scorecard as aligned plain-text or Markdown table."""
    totals = scorecard["total"]
    dims = scorecard["dimensions"]
    ordered = sorted(totals.keys(), key=lambda m: -(totals[m] if totals[m] is not None else -1.0))

    fmt = lambda v: "   N/A" if v is None else f"{v:6.2f}"
    dkeys = ("D1", "D2", "D3", "D4", "D5", "D6")

    if markdown:
        lines = [
            "| Rank | Model | Weighted Total | D1 Instruction (15%) | D2 Spatial (20%) | D3 Stability (20%) | D4 Long-Horizon (15%) | D5 Visual (10%) | D6 Bimanual (20%) | D6a Isolation | D6b Dual-Arm |",
            "| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
        ]
        for rk, m in enumerate(ordered, 1):
            ds = " | ".join(fmt(dims[k]["scores"][m]).strip() for k in dkeys)
            d6a = fmt(dims["D6"]["d6a_isolation"][m]).strip()
            d6b = fmt(dims["D6"]["d6b_dual_relaxed"][m]).strip()
            lines.append(f"| {rk} | `{m}` | **{fmt(totals[m]).strip()}** | {ds} | {d6a} | {d6b} |")
        return "\n".join(lines)

    hdr = f"{'#':>2s}  {'Model':16s}  {'Total':>6s}  {'D1(15%)':>7s}  {'D2(20%)':>7s}  {'D3(20%)':>7s}  {'D4(15%)':>7s}  {'D5(10%)':>7s}  {'D6(20%)':>7s}  {'D6a':>6s}  {'D6b':>6s}"
    sep = "-" * len(hdr)
    lines = [hdr, sep]
    for rk, m in enumerate(ordered, 1):
        ds = "  ".join(f"{fmt(dims[k]['scores'][m]):>7s}" for k in dkeys)
        d6a = fmt(dims["D6"]["d6a_isolation"][m])
        d6b = fmt(dims["D6"]["d6b_dual_relaxed"][m])
        lines.append(f"{rk:2d}  {m:16s}  {fmt(totals[m])}  {ds}  {d6a}  {d6b}")
    return "\n".join(lines)
