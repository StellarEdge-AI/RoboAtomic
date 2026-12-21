"""Unified multi-suite high-concurrency runner (`dojo-bench run`).

Executes any subset of RoboAtomic (`all`, `core`, `verb_switch`,
`contact_primitives`, `spatial`, `long_dual`, `visual_stress`) against any
policy WebSocket server URL(s) with:
- automatic protocol & replan_steps detection (zero per-model code edits),
- VRAM-aware multi-GPU scheduling & round-robin policy load balancing,
- lossless resume, automatic D6b relaxed dual-arm scoring, and heavy-artifact compaction,
- canonical self-contained output layout consumable directly by `dojo-bench score`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time
from typing import Any
from urllib.parse import urlparse

from dojo_bench import __version__
from dojo_bench.config import RuntimeConfig
from dojo_bench.core_extract import extract_contact_primitive_record, extract_verb_switch_record
from dojo_bench.gpu_pool import GpuPool
from dojo_bench.manifest import iter_cases, load_manifest
from dojo_bench.policy_adapter import PolicySpec, policy_env_vars, probe_policy_server


PLACEMENT_TASKS = ("stack_blocks_by_language", "put_bottles_into_dustbin", "arrange_largest_number")


def _check_ws_reachable(url: str, timeout_s: float = 30.0) -> None:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "wss" else 80)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=2):
                return
        except OSError:
            time.sleep(1.0)
    raise RuntimeError(f"Policy server {url} not reachable within {timeout_s:.0f}s")


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_visual_done(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        rows = raw.values() if isinstance(raw, dict) else raw
        return {r["case_id"]: r for r in rows if isinstance(r, dict) and r.get("case_id")}
    except Exception:
        return {}


def build_jobs(
    cases: list[dict[str, Any]],
    *,
    core_done: dict[str, Any],
    spatial_done: dict[str, Any],
    extended_done: dict[str, Any],
    visual_done: dict[str, Any] | None = None,
    seed: int = 0,
) -> list[tuple[str, str, Any]]:
    """Convert manifest cases into deduplicated runnable jobs, skipping scored cases."""
    jobs: list[tuple[str, str, Any]] = []
    vis_done = visual_done or {}

    # 1. Core (verb_switch + contact_primitives)
    for c in cases:
        if c["suite"] not in ("verb_switch", "contact_primitives"):
            continue
        ck = f"{c['suite']}::{c['key']}"
        if core_done.get(ck, {}).get("status") == "scored":
            continue
        jobs.append(("core", ck, c))

    # 2. Spatial (group >=2 levels on same layout into one Isaac Sim launch!)
    sp_by_layout: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for c in cases:
        if c["suite"] != "spatial":
            continue
        if spatial_done.get(c["key"], {}).get("status") == "scored":
            continue
        sp_by_layout.setdefault((c["item"], c["object"], int(c["layout"])), []).append(c)
    for (item, obj, lay), grp in sorted(sp_by_layout.items()):
        if len(grp) >= 2:
            jobs.append(("spatial", f"{item}--{obj}--{lay}", (item, obj, lay, None, [x["key"] for x in grp])))
        else:
            x = grp[0]
            jobs.append(("spatial", x["key"], (item, obj, lay, x["level"], [x["key"]])))

    # 3. Long-Horizon & Dual-Arm (group shared-layout base runners)
    ext_cmds: dict[str, dict[str, Any]] = {}
    for c in cases:
        if c["suite"] != "long_dual":
            continue
        if seed > 0 and c.get("family") != "long":
            continue
        if extended_done.get(c["key"], {}).get("status") == "scored":
            continue
        runner = c["runner"]
        lay = int(c["layout"])
        if runner == "expansion":
            jk = f"exp:{c['family']}:{c['task']}:{lay}"
            cmd = ["extended.expansion_batch", "--family", c["family"], "--task", c["task"], "--layout", str(lay), "--lane", "extra"]
        elif runner == "base_rendezvous":
            jk = f"base:rendezvous:{lay}"
            cmd = ["extended.rendezvous_batch", "--out", "{BASE_OUT}", "--layout", str(lay)]
        elif runner == "base_handoff":
            jk = f"base:handoff:{lay}"
            cmd = ["extended.worker", "--family", "dual", "--out", "{BASE_OUT}", "--layout", str(lay)]
        elif runner == "base_pickup":
            jk = f"base:pickup:{lay}"
            cmd = ["extended.worker", "--family", "long", "--module", "pickup", "--out", "{BASE_OUT}", "--layout", str(lay)]
        elif runner == "base_held":
            jk = f"base:held:{lay}"
            cmd = ["extended.worker", "--family", "long", "--out", "{BASE_OUT}", "--layout", str(lay)]
        elif runner == "base_visual":
            jk = f"base:visual:{lay}"
            cmd = ["extended.visual_batch", "--out", "{BASE_OUT}", "--layout", str(lay)]
        else:
            raise ValueError(f"Unknown extended runner {runner!r} for {c['key']}")
        ext_cmds.setdefault(jk, {"cmd": cmd, "keys": []})["keys"].append(c["key"])

    for jk, spec in sorted(ext_cmds.items()):
        jobs.append(("extended", jk, spec))

    # 4. Visual Stress (Track IV: group variants per (task, layout) into one Isaac Sim launch)
    vis_by_scene: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for c in cases:
        if c["suite"] != "visual_stress":
            continue
        if vis_done.get(c["key"], {}).get("status") == "scored":
            continue
        vis_by_scene.setdefault((c["task"], int(c["layout"])), []).append(c)
    for (task, lay), grp in sorted(vis_by_scene.items()):
        variants = [x["variant"] for x in grp]
        keys = [x["key"] for x in grp]
        jobs.append(("visual_stress", f"vis:{task}:{lay}", {"task": task, "layout": lay, "variants": variants, "keys": keys}))

    return jobs


def run_benchmark(
    *,
    out_dir: Path,
    model_name: str,
    policy_urls: list[str],
    suite: str = "all",
    seed: int = 0,
    protocol: str = "auto",
    replan_steps: int | None = None,
    unit_quat: bool = True,
    ckpt_tag: str | None = None,
    gpus: list[int] | None = None,
    per_gpu: int = 4,
    max_retries: int = 2,
    timeout_s: int = 900,
    substr: str | None = None,
    manifest_path: Path | None = None,
    runtime: RuntimeConfig | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute RoboAtomic suites and write canonical `<out_dir>/{core,spatial,long_dual,visual_stress}/...`."""
    manifest = load_manifest(manifest_path)
    cases = iter_cases(manifest, suite=suite, substr=substr)
    rt = runtime or RuntimeConfig.from_env_and_args()

    out_dir = out_dir.resolve()
    core_path = out_dir / "core" / "results.json"
    spatial_path = out_dir / "spatial" / "results.json"
    extended_path = (
        out_dir / "long_dual" / "results.json"
        if seed == 0
        else out_dir / "long_dual" / f"long_seed{seed}.json"
    )
    dual_relaxed_path = out_dir / "long_dual" / "dual_relaxed.json"
    visual_path = out_dir / "visual_stress" / f"seed{seed}.json"

    core_done = _load_json_dict(core_path)
    spatial_done = _load_json_dict(spatial_path)
    extended_done = _load_json_dict(extended_path)
    dual_relaxed_raw = _load_json_dict(dual_relaxed_path)
    dual_relaxed_cases: dict[str, dict[str, Any]] = dict(dual_relaxed_raw.get("per_case") or {})
    visual_done = _load_visual_done(visual_path)

    jobs = build_jobs(
        cases,
        core_done=core_done,
        spatial_done=spatial_done,
        extended_done=extended_done,
        visual_done=visual_done,
        seed=seed,
    )
    counts = {
        "total_selected": len(cases),
        "pending_jobs": len(jobs),
        "core_jobs": sum(1 for j in jobs if j[0] == "core"),
        "spatial_jobs": sum(1 for j in jobs if j[0] == "spatial"),
        "extended_jobs": sum(1 for j in jobs if j[0] == "extended"),
        "visual_jobs": sum(1 for j in jobs if j[0] == "visual_stress"),
    }

    if dry_run:
        print(f"[DRY-RUN] model={model_name} suite={suite} urls={policy_urls} plan={counts}")
        for kind, jk, _ in jobs[:15]:
            print(f"  {kind:8s} {jk}")
        if len(jobs) > 15:
            print(f"  ... ({len(jobs) - 15} more jobs)")
        return counts

    for url in policy_urls:
        _check_ws_reachable(url)

    if protocol == "auto" or replan_steps is None:
        detected_proto, detected_replan, probe_info = probe_policy_server(
            policy_urls[0], requested_protocol=protocol, requested_replan=replan_steps
        )
    else:
        detected_proto, detected_replan, probe_info = protocol, int(replan_steps), {}

    spec = PolicySpec(
        name=model_name,
        urls=tuple(policy_urls),
        protocol=detected_proto,
        replan_steps=detected_replan,
        unit_quat=unit_quat,
        ckpt_tag=ckpt_tag,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / ".scratch"
    logs_dir = out_dir / "logs"
    for d in (scratch / "core", scratch / "spatial", scratch / "extended", scratch / "visual", logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    meta = dict(
        bench_version=__version__,
        manifest_version=manifest["version"],
        model_name=spec.name,
        checkpoint=spec.ckpt_tag or spec.name,
        protocol=spec.protocol,
        replan_steps=spec.replan_steps,
        unit_quat=spec.unit_quat,
        policy_urls=list(spec.urls),
        suite=suite,
        started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        probe=probe_info,
    )
    _save_json_atomic(out_dir / "run_meta.json", meta)

    if not jobs:
        print(f"[DONE] All selected cases ({len(cases)}) already scored in {out_dir}")
        return counts

    # Prepare per-URL extended endpoint directories
    ext_dirs: dict[str, Path] = {}
    for idx, url in enumerate(spec.urls):
        ed = scratch / "extended" / f"u{idx}"
        ed.mkdir(parents=True, exist_ok=True)
        ep_payload = json.dumps({spec.name: url})
        (ed / "endpoints.json").write_text(ep_payload, encoding="utf-8")
        (ed / "urls.json").write_text(ep_payload, encoding="utf-8")
        ext_dirs[url] = ed

    sim_gpus = list(gpus) if gpus else [0]
    pool = GpuPool(sim_gpus, per_gpu=per_gpu)
    pol_env = policy_env_vars(spec)

    qlock = threading.Lock()
    slock = threading.Lock()
    pending = [(j, 0) for j in jobs]
    url_idx = [0]
    done_cnt = [0]
    total_jobs = len(pending)
    t0 = time.monotonic()

    print(
        f"=== dojo-bench run: model={spec.name} proto={spec.protocol} replan={spec.replan_steps} "
        f"urls={list(spec.urls)} gpus={sim_gpus}x{per_gpu} jobs={total_jobs} ===",
        flush=True,
    )

    def next_url() -> str:
        with qlock:
            u = spec.urls[url_idx[0] % len(spec.urls)]
            url_idx[0] += 1
            return u

    def _sim_pythonpath() -> str:
        py_entries = [
            str(rt.repo_root),
            str(rt.robodojo_root),
            str(rt.robodojo_root / "XPolicyLab"),
            *(str(p) for p in rt.extra_pythonpath),
        ]
        return os.pathsep.join(py_entries)

    def _run_core(ck: str, case: dict[str, Any], gpu: int, url: str) -> tuple[bool, str]:
        safe = ck.replace("::", "__")
        work = scratch / "core" / ("w_" + safe)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        rd = work / case["run_id"]
        rec_out = work / "record.json"
        sched_path = rt.resolve_schedule(case["schedule"])
        cmd = [
            str(rt.robodojo_python), "-u", "-m", "dojo_bench.sim_runtime.core_worker",
            "--schedule", str(sched_path),
            "--schedules-dir", str(rt.schedules_dir),
            "--robodojo-root", str(rt.robodojo_root),
            "--suite", str(case["suite"]),
            "--key", str(case["key"]),
            "--task", str(case["task"]),
            "--seed", str(case["seed"]),
            "--layout-id", str(case["layout_id"]),
            "--gpu", str(gpu),
            "--policy-url", str(url),
            "--protocol", str(spec.protocol),
            "--replan-steps", str(spec.replan_steps),
            "--run-dir", str(rd),
            "--out", str(rec_out),
        ]
        if not spec.unit_quat:
            cmd.append("--no-unit-quat")
        env = dict(
            os.environ,
            **pol_env,
            CUDA_VISIBLE_DEVICES=str(gpu),
            ROBODOJO_RENDER_GPU=str(gpu),
            PYTHONPATH=_sim_pythonpath(),
            ACCEPT_EULA="Y",
            OMNI_KIT_ACCEPT_EULA="YES",
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="2",
        )
        log_p = logs_dir / f"core-{safe}.log"
        with log_p.open("wb") as lf:
            rc = subprocess.run(
                cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(rt.robodojo_root), timeout=timeout_s
            ).returncode
        if rec_out.exists():
            rec = json.loads(rec_out.read_text(encoding="utf-8"))
        else:
            rec = (
                extract_contact_primitive_record(rd, case)
                if case["suite"] == "contact_primitives"
                else extract_verb_switch_record(rd, case)
            )
        shutil.rmtree(work, ignore_errors=True)
        with slock:
            if ck not in core_done or rec.get("status") == "scored":
                core_done[ck] = rec
                _save_json_atomic(core_path, core_done)
        ok = rec.get("status") == "scored"
        return ok, f"{rec.get('status')}(rc={rc})"

    def _run_spatial(jname: str, payload: Any, gpu: int, url: str) -> tuple[bool, str]:
        item, obj, lay, lvl, keys = payload
        sp_out = scratch / "spatial"
        for k in keys:
            rf = sp_out / spec.name / k / "result.json"
            if rf.exists():
                try:
                    if json.loads(rf.read_text(encoding="utf-8")).get("status") != "scored":
                        rf.unlink()
                except Exception:
                    rf.unlink(missing_ok=True)
        cmd = [
            str(rt.robodojo_python), "-u", "-m", "spatial.worker",
            "--gpu", str(gpu), "--item", item, "--object", obj,
            "--layout", str(lay), "--model-url", f"{spec.name}={url}",
            "--out", str(sp_out),
        ]
        if lvl is not None:
            cmd.extend(["--level", lvl])
        env = dict(
            os.environ,
            **pol_env,
            CUDA_VISIBLE_DEVICES=str(gpu),
            ROBODOJO_RENDER_GPU=str(gpu),
            ACCEPT_EULA="Y",
            OMNI_KIT_ACCEPT_EULA="YES",
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="2",
            PYTHONPATH=_sim_pythonpath(),
        )
        log_p = logs_dir / f"sp-{jname}.log"
        with log_p.open("wb") as lf:
            rc = subprocess.run(
                cmd, env=env, cwd=str(rt.robodojo_root), stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s
            ).returncode
        ok_n = 0
        with slock:
            for k in keys:
                cdir = sp_out / spec.name / k
                rf = cdir / "result.json"
                if rf.exists():
                    d = json.loads(rf.read_text(encoding="utf-8"))
                    compact = {fk: fv for fk, fv in d.items() if fk not in ("frames", "trajectory", "observations")}
                    if k not in spatial_done or compact.get("status") == "scored":
                        spatial_done[k] = compact
                    if compact.get("status") == "scored":
                        ok_n += 1
                    shutil.rmtree(cdir, ignore_errors=True)
            _save_json_atomic(spatial_path, spatial_done)
        return ok_n == len(keys), f"scored={ok_n}/{len(keys)}(rc={rc})"

    def _run_extended(jname: str, job_spec: dict[str, Any], gpu: int, url: str) -> tuple[bool, str]:
        ed = ext_dirs[url]
        cmd_args = [str(ed / "base") if x == "{BASE_OUT}" else x for x in job_spec["cmd"]]
        cmd = [str(rt.robodojo_python), "-u", "-m", *cmd_args, "--root", str(ed), "--gpu", str(gpu)]
        env = dict(
            os.environ,
            **pol_env,
            CUDA_VISIBLE_DEVICES=str(gpu),
            ROBODOJO_RENDER_GPU=str(gpu),
            ACCEPT_EULA="Y",
            OMNI_KIT_ACCEPT_EULA="YES",
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="2",
            PYTHONPATH=_sim_pythonpath(),
        )
        log_p = logs_dir / f"ext-{jname.replace(':', '-')}.log"
        with log_p.open("wb") as lf:
            rc = subprocess.run(
                cmd, env=env, cwd=str(rt.robodojo_root), stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s
            ).returncode
        with slock:
            dual_updated = False
            for rf in sorted(ed.rglob("result.json")):
                try:
                    d = json.loads(rf.read_text(encoding="utf-8"))
                    raw_cid = d.get("case_id") or d.get("id") or rf.parent.name
                    cid = raw_cid[: -len(spec.name) - 2] if raw_cid.endswith("--" + spec.name) else raw_cid
                    rec = dict(
                        status=d.get("status"),
                        success=bool(d.get("success")),
                        completed=d.get("completed"),
                        nstages=len(d.get("stages") or []),
                        task=d.get("task"),
                        placement_task=d.get("task") in PLACEMENT_TASKS,
                        grasped=((d.get("completed") or 0) >= 2)
                        if (d.get("status") == "scored" and d.get("task") in PLACEMENT_TASKS and cid.startswith("long"))
                        else None,
                    )
                    if cid not in extended_done or rec.get("status") == "scored":
                        extended_done[cid] = rec
                    if seed == 0 and cid.startswith("dual-"):
                        from extended.dual_relaxed import aggregate_per_case, score_case
                        scored_d6b = score_case(cid, d)
                        if cid not in dual_relaxed_cases or d.get("status") == "scored":
                            dual_relaxed_cases[cid] = scored_d6b
                            dual_updated = True
                    shutil.rmtree(rf.parent, ignore_errors=True)
                except Exception:
                    pass
            _save_json_atomic(extended_path, extended_done)
            if dual_updated:
                from extended.dual_relaxed import aggregate_per_case
                _save_json_atomic(dual_relaxed_path, aggregate_per_case(dual_relaxed_cases))
        return rc == 0, f"rc={rc}"

    def _run_visual_stress(jname: str, job_spec: dict[str, Any], gpu: int, url: str) -> tuple[bool, str]:
        ed = ext_dirs[url]
        vis_work = scratch / "visual" / jname.replace(":", "_")
        shutil.rmtree(vis_work, ignore_errors=True)
        vis_work.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(rt.robodojo_python), "-u", "-m", "extended.visual_v2_batch",
            "--task", str(job_spec["task"]),
            "--layout", str(job_spec["layout"]),
            "--gpu", str(gpu),
            "--out", str(vis_work),
            "--urls", str(ed / "urls.json"),
            "--variants", *list(job_spec["variants"]),
        ]
        env = dict(
            os.environ,
            **pol_env,
            CUDA_VISIBLE_DEVICES=str(gpu),
            ROBODOJO_RENDER_GPU=str(gpu),
            ACCEPT_EULA="Y",
            OMNI_KIT_ACCEPT_EULA="YES",
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="2",
            PYTHONPATH=_sim_pythonpath(),
        )
        log_p = logs_dir / f"vis-{jname.replace(':', '-')}.log"
        with log_p.open("wb") as lf:
            rc = subprocess.run(
                cmd, env=env, cwd=str(rt.robodojo_root), stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s
            ).returncode
        ok_n = 0
        with slock:
            for rf in sorted(vis_work.glob("*/result.json")):
                try:
                    d = json.loads(rf.read_text(encoding="utf-8"))
                    cid = d.get("case_id") or rf.parent.name
                    spec_d = d.get("spec") or {}
                    compact = {
                        "case_id": cid,
                        "group": spec_d.get("group") or f"vis2-{str(d.get('base_task', d.get('task'))).replace('_', '-')}-l{d.get('layout')}",
                        "task": d.get("base_task") or d.get("task"),
                        "layout": d.get("layout"),
                        "variant": d.get("variant"),
                        "stage": d.get("perturbation_stage") or spec_d.get("perturbation_stage"),
                        "status": d.get("status"),
                        "success": bool(d.get("success")),
                        "completed": d.get("completed"),
                        "nstages": len(d.get("stages") or []),
                    }
                    if cid not in visual_done or compact.get("status") == "scored":
                        visual_done[cid] = compact
                    if compact.get("status") == "scored":
                        ok_n += 1
                except Exception:
                    pass
            _save_json_atomic(visual_path, [visual_done[k] for k in sorted(visual_done)])
        shutil.rmtree(vis_work, ignore_errors=True)
        return ok_n == len(job_spec["keys"]), f"scored={ok_n}/{len(job_spec['keys'])}(rc={rc})"

    def worker() -> None:
        while True:
            with qlock:
                if not pending:
                    return
                (kind, jname, payload), attempt = pending.pop(0)
            gpu = pool.acquire(kind)
            url = next_url()
            ts = time.monotonic()
            try:
                if kind == "core":
                    ok, info = _run_core(jname, payload, gpu, url)
                elif kind == "spatial":
                    ok, info = _run_spatial(jname, payload, gpu, url)
                elif kind == "visual_stress":
                    ok, info = _run_visual_stress(jname, payload, gpu, url)
                else:
                    ok, info = _run_extended(jname, payload, gpu, url)
            except Exception as exc:
                ok, info = False, f"EXC:{exc!r}"
            finally:
                pool.release(gpu, kind)
            dt = time.monotonic() - ts
            if not ok and attempt < max_retries:
                with qlock:
                    pending.append(((kind, jname, payload), attempt + 1))
                print(f"[RETRY] {spec.name} {kind}:{jname} g={gpu} ({dt:.0f}s) {info}", flush=True)
            else:
                with qlock:
                    done_cnt[0] += 1
                    dc = done_cnt[0]
                print(f"[DONE {dc:3d}/{total_jobs}] {spec.name} {kind}:{jname} g={gpu} ({dt:.0f}s) ok={ok} {info}", flush=True)

    n_workers = min(len(sim_gpus) * per_gpu, max(1, total_jobs))
    threads = [threading.Thread(target=worker, daemon=False) for _ in range(n_workers)]
    for t in threads:
        t.start()
        time.sleep(0.5)
    for t in threads:
        t.join()

    shutil.rmtree(scratch, ignore_errors=True)
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta["elapsed_min"] = round((time.monotonic() - t0) / 60.0, 2)
    _save_json_atomic(out_dir / "run_meta.json", meta)
    print(f"=== dojo-bench run COMPLETE {spec.name} in {meta['elapsed_min']}m -> {out_dir} ===", flush=True)
    return meta
