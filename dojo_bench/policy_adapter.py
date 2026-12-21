"""Protocol-agnostic WebSocket policy adapter supporting arbitrary replan_steps.

Eliminates the need to register each new model in `official_policy.py`:
any new model server implementing the XPolicyLab WS, WallX WS, VPP2 WS, or
StellarVLA WS protocol can be evaluated directly via `--policy ws://host:port`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from typing import Any


PROTOCOLS = ("auto", "xpolicylab", "wallx", "vpp2", "stellarvla")


@dataclass(frozen=True)
class PolicySpec:
    name: str
    urls: tuple[str, ...]
    protocol: str
    replan_steps: int
    unit_quat: bool = True
    ckpt_tag: str | None = None


def normalize_action_quaternions(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Unit-normalize `[qw, qx, qy, qz]` in `left_ee_pose` and `right_ee_pose`."""
    out: list[dict[str, Any]] = []
    for row in actions:
        copy = dict(row)
        for key in ("left_ee_pose", "right_ee_pose"):
            if key not in copy or copy[key] is None:
                continue
            p7 = [float(x) for x in copy[key]]
            if len(p7) == 7:
                norm = math.sqrt(sum(x * x for x in p7[3:7]))
                if norm > 1e-8:
                    p7[3:7] = [x / norm for x in p7[3:7]]
                else:
                    p7[3:7] = [1.0, 0.0, 0.0, 0.0]
            copy[key] = p7
        out.append(copy)
    return out


def infer_protocol_and_replan(
    hello: dict[str, Any],
    identity: dict[str, Any] | None = None,
    *,
    requested_protocol: str = "auto",
    requested_replan: int | None = None,
) -> tuple[str, int]:
    """Infer `(protocol, replan_steps)` from WS `hello` and optional `benchmark_identity`."""
    server_id = str((hello or {}).get("server") or "").lower()
    ident = identity or {}

    if requested_protocol != "auto":
        proto = requested_protocol
    elif "wall_x" in server_id or "wall-oss" in server_id:
        proto = "wallx"
    elif "vpp2" in server_id:
        proto = "vpp2"
    elif "stellarvla" in server_id:
        proto = "stellarvla"
    else:
        proto = "xpolicylab"

    if requested_replan is not None:
        if requested_replan < 1 or requested_replan > 64:
            raise ValueError(f"replan_steps must be in 1..64, got {requested_replan}")
        return proto, int(requested_replan)

    for src in (ident, hello or {}):
        for key in ("replan_steps", "exc_action_size", "n_action_steps", "action_length", "exec_chunk_size"):
            val = src.get(key)
            if isinstance(val, int) and 1 <= val <= 64:
                return proto, int(val)

    defaults = {"wallx": 16, "vpp2": 24, "stellarvla": 24, "xpolicylab": 16}
    return proto, defaults[proto]


def probe_policy_server(
    url: str,
    *,
    requested_protocol: str = "auto",
    requested_replan: int | None = None,
    timeout_s: float = 15.0,
) -> tuple[str, int, dict[str, Any]]:
    """Handshake with a live policy WS server and auto-detect protocol & replan_steps."""
    from dojo_bench.sim_runtime.ws_client import XPolicyLabClient

    client = XPolicyLabClient(url, evaluation_id="dojo-bench-probe", trial_id="probe", timeout_s=timeout_s)
    try:
        hello = dict(client.hello or {})
        identity: dict[str, Any] = {}
        try:
            res = client.call("benchmark_identity", {"_client_id": "probe"})
            if isinstance(res, dict):
                identity = res
        except Exception:
            pass
        proto, replan = infer_protocol_and_replan(
            hello, identity, requested_protocol=requested_protocol, requested_replan=requested_replan
        )
        return proto, replan, {"hello": hello, "identity": identity}
    finally:
        client.close()


def make_generic_xpl_policy(
    model_name: str,
    replan_steps: int,
    *,
    unit_quat: bool = True,
    validate_fn=None,
):
    """Build a multi-session XPolicyLab policy class for ANY `replan_steps`."""
    if replan_steps < 1 or replan_steps > 64:
        raise ValueError(f"invalid replan_steps={replan_steps}")

    class GenericXPLPolicy:
        replan = int(replan_steps)

        def __init__(self, client, task, trial):
            self.client = client
            self.tag = {
                "_sana_client_id": trial,
                "_vpp2_client_id": trial,
                "_client_id": trial,
            }
            self.step = -1
            self.client.call("reset_client", self.tag)

        def observe(self, step, images, state, prompt):
            if step != self.step + 1:
                raise ValueError(f"missing native frame in {model_name} history: got {step} after {self.step}")
            self.client.call(
                "update_obs",
                dict(
                    self.tag,
                    vision={k: {"color": v} for k, v in images.items()},
                    state=state,
                    instruction=prompt,
                ),
                step=step,
            )
            self.step = step

        def infer(self, images, state, prompt):
            result = self.client.call("get_action", self.tag, step=self.step)
            if validate_fn is not None:
                actions = validate_fn(result, minimum=self.replan)
            else:
                actions = list(result)
            if len(actions) < self.replan:
                raise ValueError(f"{model_name} returned short chunk {len(actions)} < {self.replan}")
            chunk = actions[: self.replan]
            if unit_quat:
                chunk = normalize_action_quaternions(chunk)
            return chunk, dict(
                task_block_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                sim_frame=self.step,
                replan_steps=self.replan,
            )

    GenericXPLPolicy.__name__ = f"GenericXPLPolicy_{replan_steps}"
    return GenericXPLPolicy


def policy_env_vars(spec: PolicySpec) -> dict[str, str]:
    """Environment variables injected into Core/Spatial/Extended worker subprocesses."""
    env = {
        "DOJO_BENCH_POLICY_NAME": spec.name,
        "DOJO_BENCH_POLICY_PROTOCOL": spec.protocol,
        "DOJO_BENCH_REPLAN_STEPS": str(spec.replan_steps),
        "DOJO_BENCH_UNIT_QUAT": "1" if spec.unit_quat else "0",
        "BENCH_POLICY_MODEL": "stellarvla" if spec.protocol == "stellarvla" else spec.name,
        "BENCH_CKPT_TAG": spec.ckpt_tag or spec.name,
    }
    return env


def env_policy_overrides() -> tuple[str | None, str | None, int | None, bool]:
    """Read dynamic policy config injected by `dojo-bench run` inside workers."""
    name = os.environ.get("DOJO_BENCH_POLICY_NAME") or None
    proto = os.environ.get("DOJO_BENCH_POLICY_PROTOCOL") or None
    raw_rp = os.environ.get("DOJO_BENCH_REPLAN_STEPS")
    replan = int(raw_rp) if raw_rp and raw_rp.isdigit() else None
    unit_quat = os.environ.get("DOJO_BENCH_UNIT_QUAT", "1") != "0"
    return name, proto, replan, unit_quat
