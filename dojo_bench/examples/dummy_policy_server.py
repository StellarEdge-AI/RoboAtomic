"""Minimal reference XPolicyLab WebSocket Policy Server (CPU-only, zero GPU).

Use this 120-line template to verify your `dojo-bench` installation in <2 minutes
or as the starting skeleton for wrapping any new VLA / world-model policy.

Quickstart:
    python dojo_bench/examples/dummy_policy_server.py --port 19950 --replan-steps 16
    python -m dojo_bench doctor --policy ws://127.0.0.1:19950
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import threading
import uuid

import msgpack
import numpy as np
from websockets.sync.server import serve


# --- Minimal msgpack-numpy wire codec (matches XPolicyLab client_server/ws) ---
def _encode_np(obj):
    if isinstance(obj, np.ndarray):
        return {
            b"nd": True,
            b"type": obj.dtype.str,
            b"kind": b"",
            b"shape": obj.shape,
            b"data": obj.tobytes(),
        }
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _decode_np(obj):
    if isinstance(obj, dict) and (obj.get(b"nd") is True or obj.get("nd") is True):
        dtype = obj.get(b"type", obj.get("type"))
        if isinstance(dtype, bytes):
            dtype = dtype.decode("ascii")
        shape = tuple(obj.get(b"shape", obj.get("shape")))
        data = obj.get(b"data", obj.get("data"))
        return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape).copy()
    return obj


def pack_frame(frame: dict) -> bytes:
    return msgpack.packb(frame, default=_encode_np, use_bin_type=True)


def unpack_frame(raw: bytes) -> dict:
    return msgpack.unpackb(raw, object_hook=_decode_np, raw=False)


# --- Reference multi-session policy (holds current EE pose cleanly) ---
class HoldPosePolicy:
    """Thread-safe multi-session reference policy returning valid unit-quat EE16 actions."""

    def __init__(self, replan_steps: int = 16):
        self.replan_steps = int(replan_steps)
        self._lock = threading.RLock()
        self._sessions: dict[str, dict] = {}

    @staticmethod
    def _cid(payload) -> str:
        if isinstance(payload, dict):
            for key in ("_client_id", "_sana_client_id", "_vpp2_client_id"):
                if payload.get(key):
                    return str(payload[key])
        return "__default__"

    def reset_client(self, payload=None):
        with self._lock:
            cid = self._cid(payload)
            self._sessions[cid] = {"state": None, "instruction": "", "primed": 0}
            return {"ok": True, "client_id": cid}

    def close_client(self, payload=None):
        with self._lock:
            cid = self._cid(payload)
            self._sessions.pop(cid, None)
            return {"ok": True, "client_id": cid}

    def prime_rgb(self, obs: dict):
        with self._lock:
            sess = self._sessions.setdefault(self._cid(obs), {"state": None, "instruction": "", "primed": 0})
            sess["primed"] += 1
            return {"primed": sess["primed"]}

    def observe_rgb(self, obs: dict):
        with self._lock:
            sess = self._sessions.setdefault(self._cid(obs), {"state": None, "instruction": "", "primed": 0})
            return {"ok": True, "primed": sess["primed"]}

    def update_obs(self, obs: dict):
        with self._lock:
            sess = self._sessions.setdefault(self._cid(obs), {"state": None, "instruction": "", "primed": 0})
            sess["state"] = obs.get("state") or {}
            sess["instruction"] = str(obs.get("instruction") or "")
            return {"ok": True}

    def get_action(self, payload=None):
        """Return `replan_steps` EE16 rows holding the latest observed arm poses."""
        with self._lock:
            sess = self._sessions.get(self._cid(payload)) or {}
            st = sess.get("state") or {}
            left_pose = np.asarray(st.get("left_ee_pose", [-0.30, -0.20, 0.92, 1.0, 0.0, 0.0, 0.0]), dtype=np.float32).reshape(7)
            right_pose = np.asarray(st.get("right_ee_pose", [0.30, -0.20, 0.92, 1.0, 0.0, 0.0, 0.0]), dtype=np.float32).reshape(7)
            left_jaw = np.asarray(st.get("left_ee_joint_state", [0.088]), dtype=np.float32).reshape(1)
            right_jaw = np.asarray(st.get("right_ee_joint_state", [0.088]), dtype=np.float32).reshape(1)
            # Ensure strictly normalized [qw, qx, qy, qz]
            for pose in (left_pose, right_pose):
                n = float(np.linalg.norm(pose[3:7]))
                pose[3:7] = (pose[3:7] / n) if n > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            row = {
                "left_ee_pose": left_pose,
                "left_ee_joint_state": left_jaw,
                "right_ee_pose": right_pose,
                "right_ee_joint_state": right_jaw,
            }
            return [dict(row) for _ in range(self.replan_steps)]

    def benchmark_identity(self, payload=None):
        return {
            "checkpoint": "dummy-hold-pose-v1",
            "replan_steps": self.replan_steps,
            "multi_session": True,
        }


def make_handler(policy: HoldPosePolicy):
    instance_id = f"dummy-{uuid.uuid4().hex[:8]}"

    def handle(conn):
        for raw in conn:
            frame = unpack_frame(raw)
            mtype = frame.get("message_type")
            mid = frame.get("message_id")
            payload = frame.get("payload") or {}
            now = datetime.now(timezone.utc).isoformat()
            try:
                if mtype == "hello":
                    resp_type = "hello_ack"
                    resp_payload = {
                        "server": "dojo-bench-dummy",
                        "server_instance_id": instance_id,
                        "replan_steps": policy.replan_steps,
                    }
                elif mtype == "reset":
                    resp_type = "reset_result"
                    resp_payload = {"result": policy.reset_client(payload)}
                elif mtype == "call":
                    fn = payload["func_name"]
                    obs = payload.get("obs")
                    method = getattr(policy, fn, None)
                    if method is None:
                        raise ValueError(f"Unsupported RPC method: {fn}")
                    resp_type = "call_result"
                    resp_payload = {"result": method(obs)}
                elif mtype == "trial_end":
                    resp_type = "trial_end_ack"
                    resp_payload = {"ok": True}
                else:
                    raise ValueError(f"Unsupported message_type: {mtype}")
            except Exception as exc:
                resp_type = "error"
                resp_payload = {"code": "CALL_FAILED", "message": str(exc), "details": {}}

            conn.send(pack_frame({
                "message_type": resp_type,
                "message_id": mid,
                "sent_at": now,
                "payload": resp_payload,
            }))

    return handle


def main():
    ap = argparse.ArgumentParser(description="Run CPU-only reference XPolicyLab WS policy server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=19950)
    ap.add_argument("--replan-steps", type=int, default=16)
    args = ap.parse_args()

    policy = HoldPosePolicy(replan_steps=args.replan_steps)
    print(f"[dummy-policy] listening on ws://{args.host}:{args.port} (replan_steps={args.replan_steps})", flush=True)
    with serve(make_handler(policy), args.host, args.port, max_size=32 << 20) as srv:
        srv.serve_forever()


if __name__ == "__main__":
    main()
