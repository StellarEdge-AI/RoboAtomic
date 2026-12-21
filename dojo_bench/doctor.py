"""Self-contained environment doctor & asset fetcher for `dojo-bench`.

- `dojo-bench fetch-assets`: extract the bundled Track I Core schedules archive
  and verify all 220 Core schedule files referenced by `roboatomic_718.json`.
- `dojo-bench doctor`: 10-second end-to-end health check of manifest, schedules,
  and live Policy WebSocket server (handshake, schema, finite actions, unit
  quaternions, and inference latency) with zero Isaac Sim startup required.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tarfile
import tempfile
import time
from typing import Any
import urllib.request
import uuid

from dojo_bench.config import PACKAGE_DIR
from dojo_bench.manifest import load_manifest, validate_manifest
from dojo_bench.policy_adapter import infer_protocol_and_replan

DEFAULT_ASSETS_BUNDLE = PACKAGE_DIR / "assets" / "core_schedules.tar.gz"


def _check_schedules(schedules_dir: Path, manifest: dict[str, Any]) -> tuple[int, int, list[str]]:
    expected = 0
    found = 0
    missing: list[str] = []
    for suite in ("verb_switch", "contact_primitives"):
        for row in manifest["suites"][suite]:
            expected += 1
            fp = schedules_dir / row["schedule"]
            if fp.is_file():
                found += 1
            else:
                missing.append(row["schedule"])
    return found, expected, missing


def fetch_assets(source: str | None, dest: Path, *, manifest_path: Path | None = None) -> dict[str, Any]:
    """Extract the bundled Track I Core schedules archive from local path or URL."""
    dest = Path(dest).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path)

    src = source or str(DEFAULT_ASSETS_BUNDLE)
    if src.startswith(("http://", "https://")):
        with tempfile.TemporaryDirectory() as td:
            archive_path = Path(td) / "core_schedules.tar.gz"
            urllib.request.urlretrieve(src, archive_path)
            _safe_extract(archive_path, dest)
    else:
        archive_path = Path(src).expanduser().resolve()
        if not archive_path.is_file():
            raise FileNotFoundError(f"Asset archive not found: {archive_path}")
        _safe_extract(archive_path, dest)

    sched_root = dest / "schedules" if (dest / "schedules").is_dir() else dest
    found, expected, missing = _check_schedules(sched_root, manifest)
    return {
        "dest": str(dest),
        "schedules_dir": str(sched_root),
        "schedules_found": found,
        "schedules_expected": expected,
        "missing": missing[:10],
        "ok": found == expected,
    }


def _safe_extract(archive: Path, dest: Path) -> None:
    dest_res = dest.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_res / member.name).resolve()
            if not str(target).startswith(str(dest_res)):
                raise ValueError(f"Refusing unsafe tar member: {member.name}")
        try:
            tf.extractall(dest_res, filter="data")
        except TypeError:
            tf.extractall(dest_res)


def probe_live_policy_ws(
    url: str,
    *,
    requested_protocol: str = "auto",
    requested_replan: int | None = None,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Zero-dependency standalone WS round-trip verification against a live policy server."""
    import msgpack
    import numpy as np
    from websockets.sync.client import connect

    def _enc(obj):
        if isinstance(obj, np.ndarray):
            return {b"nd": True, b"type": obj.dtype.str, b"kind": b"", b"shape": obj.shape, b"data": obj.tobytes()}
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return obj

    def _dec(obj):
        if isinstance(obj, dict) and (obj.get(b"nd") is True or obj.get("nd") is True):
            dt = obj.get(b"type", obj.get("type"))
            if isinstance(dt, bytes):
                dt = dt.decode("ascii")
            return np.frombuffer(obj.get(b"data", obj.get("data")), dtype=np.dtype(dt)).reshape(
                tuple(obj.get(b"shape", obj.get("shape")))
            ).copy()
        return obj

    def send_recv(ws, mtype: str, payload: dict[str, Any], step: int = 0) -> dict[str, Any]:
        frame = {
            "message_type": mtype,
            "message_id": uuid.uuid4().hex,
            "evaluation_id": "dojo-bench-doctor",
            "action_case_id": "doctor-smoke",
            "trial_id": "doctor-trial-0",
            "repeat_index": 0,
            "step": step,
            "sent_at": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
        }
        ws.send(msgpack.packb(frame, default=_enc, use_bin_type=True))
        reply = msgpack.unpackb(ws.recv(timeout=timeout_s), object_hook=_dec, raw=False)
        if reply.get("message_type") == "error":
            err = reply.get("payload") or {}
            raise RuntimeError(f"Server error ({err.get('code')}): {err.get('message')}")
        return reply

    cid = f"doctor-{uuid.uuid4().hex[:6]}"
    tag = {"_client_id": cid, "_sana_client_id": cid, "_vpp2_client_id": cid}
    warnings: list[str] = []

    with connect(url, open_timeout=timeout_s, close_timeout=5, max_size=32 << 20) as ws:
        hello = send_recv(ws, "hello", {"client": "dojo-bench-doctor"}).get("payload") or {}

        identity: dict[str, Any] = {}
        try:
            r_id = send_recv(ws, "call", {"func_name": "benchmark_identity", "obs": tag})
            if isinstance((r_id.get("payload") or {}).get("result"), dict):
                identity = r_id["payload"]["result"]
        except Exception:
            pass

        proto, replan = infer_protocol_and_replan(
            hello, identity, requested_protocol=requested_protocol, requested_replan=requested_replan
        )

        # Single-episode dry-run: reset_client -> update_obs -> get_action
        send_recv(ws, "call", {"func_name": "reset_client", "obs": tag}, step=0)
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        state = {
            "left_ee_pose": np.array([-0.30, -0.20, 0.92, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "left_ee_joint_state": np.array([0.088], dtype=np.float32),
            "right_ee_pose": np.array([0.30, -0.20, 0.92, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "right_ee_joint_state": np.array([0.088], dtype=np.float32),
        }
        obs = dict(
            tag,
            vision={"cam_head": {"color": img}, "cam_left_wrist": {"color": img}, "cam_right_wrist": {"color": img}},
            state=state,
            instruction="left arm: Lift the bowl straight up.",
        )
        t0 = time.monotonic()
        send_recv(ws, "call", {"func_name": "update_obs", "obs": obs}, step=0)
        act_reply = send_recv(ws, "call", {"func_name": "get_action", "obs": tag}, step=0)
        latency_ms = (time.monotonic() - t0) * 1000.0

        actions = (act_reply.get("payload") or {}).get("result")
        if not isinstance(actions, list) or len(actions) < replan:
            raise ValueError(f"Expected >= {replan} actions, got {type(actions).__name__} len={len(actions) if isinstance(actions, list) else 'N/A'}")

        req_keys = ("left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state")
        max_quat_err = 0.0
        for idx, row in enumerate(actions[:replan]):
            if not isinstance(row, dict):
                raise ValueError(f"Action[{idx}] is not a dict")
            for k in req_keys:
                if k not in row:
                    raise ValueError(f"Action[{idx}] missing key {k!r}")
                arr = np.asarray(row[k], dtype=np.float64).reshape(-1)
                expected_len = 7 if k.endswith("_pose") else 1
                if arr.shape != (expected_len,) or not np.isfinite(arr).all():
                    raise ValueError(f"Action[{idx}][{k}] invalid shape/values: {arr.shape}")
                if expected_len == 7:
                    qnorm = math.sqrt(float(np.sum(arr[3:7] ** 2)))
                    max_quat_err = max(max_quat_err, abs(qnorm - 1.0))

        if max_quat_err > 1e-3:
            warnings.append(
                f"Predicted quaternions deviate from unit norm by {max_quat_err:.4f} "
                "(dojo-bench run normalizes automatically by default)."
            )

        try:
            send_recv(ws, "call", {"func_name": "close_client", "obs": tag}, step=0)
        except Exception:
            pass

    return {
        "ok": True,
        "url": url,
        "server": hello.get("server"),
        "detected_protocol": proto,
        "detected_replan_steps": replan,
        "returned_chunk_len": len(actions),
        "roundtrip_ms": round(latency_ms, 1),
        "max_quat_norm_err": round(max_quat_err, 6),
        "warnings": warnings,
    }


def run_doctor(
    *,
    policy_url: str | None = None,
    protocol: str = "auto",
    replan_steps: int | None = None,
    schedules_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Run all requested onboarding checks and return `(all_ok, report)`."""
    report: dict[str, Any] = {"ok": True, "checks": {}}
    manifest = load_manifest(manifest_path)
    m_errs = validate_manifest(manifest)
    report["checks"]["manifest"] = {"ok": not m_errs, "counts": manifest.get("counts"), "errors": m_errs}
    if m_errs:
        report["ok"] = False

    if schedules_dir is not None:
        sd = Path(schedules_dir).expanduser().resolve()
        if (sd / "schedules").is_dir() and not (sd / "verb_switch").is_dir():
            sd = sd / "schedules"
        found, expected, missing = _check_schedules(sd, manifest)
        report["checks"]["schedules"] = {
            "ok": found == expected,
            "dir": str(sd),
            "found": found,
            "expected": expected,
            "missing_sample": missing[:5],
        }
        if found != expected:
            report["ok"] = False

    if policy_url:
        try:
            p_res = probe_live_policy_ws(
                policy_url, requested_protocol=protocol, requested_replan=replan_steps
            )
            report["checks"]["policy_ws"] = p_res
        except Exception as exc:
            report["checks"]["policy_ws"] = {"ok": False, "url": policy_url, "error": f"{type(exc).__name__}: {exc}"}
            report["ok"] = False

    return report["ok"], report
