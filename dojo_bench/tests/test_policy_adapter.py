"""Tests for generic WS policy adapter, arbitrary replan_steps, and worker hook."""
import math
import pytest

from dojo_bench.policy_adapter import (
    PolicySpec,
    infer_protocol_and_replan,
    make_generic_xpl_policy,
    normalize_action_quaternions,
    policy_env_vars,
)
from dojo_bench.worker_hook import resolve_policy_class


class _FakeClient:
    def __init__(self, chunk_len):
        self.chunk_len = chunk_len
        self.calls = []

    def call(self, fn, payload, step=None):
        self.calls.append((fn, payload, step))
        if fn == "get_action":
            return [
                {
                    "left_ee_pose": [0.1, 0.2, 0.3, 2.0, 0.0, 0.0, 0.0],
                    "right_ee_pose": [-0.1, 0.2, 0.3, 0.0, 3.0, 4.0, 0.0],
                    "left_ee_joint_state": [0.05],
                    "right_ee_joint_state": [0.05],
                }
                for _ in range(self.chunk_len)
            ]
        return {"ok": True}


@pytest.mark.parametrize("replan", [8, 10, 15, 16, 24, 30])
def test_generic_xpl_policy_arbitrary_replan_and_unit_quat(replan):
    cls = make_generic_xpl_policy("custom-policy", replan, unit_quat=True)
    client = _FakeClient(chunk_len=max(replan, 32))
    pol = cls(client, "stack_bowls", "trial-42")
    assert client.calls[0][0] == "reset_client"
    assert client.calls[0][1]["_sana_client_id"] == "trial-42"
    assert client.calls[0][1]["_vpp2_client_id"] == "trial-42"
    assert client.calls[0][1]["_client_id"] == "trial-42"

    pol.observe(0, {"cam_head": [0]}, {"left_ee_pose": [0] * 7}, "pick up bowl")
    actions, diag = pol.infer({"cam_head": [0]}, {"left_ee_pose": [0] * 7}, "pick up bowl")
    assert len(actions) == replan
    assert diag["replan_steps"] == replan
    # Quaternions must be strictly unit-normalized
    for row in actions:
        for k in ("left_ee_pose", "right_ee_pose"):
            q = row[k][3:7]
            assert math.isclose(math.sqrt(sum(x * x for x in q)), 1.0, abs_tol=1e-6)


def test_infer_protocol_and_replan_auto():
    assert infer_protocol_and_replan({"server": "wall_x"}) == ("wallx", 16)
    assert infer_protocol_and_replan({"server": "vpp2-joint2b-s100000"}) == ("vpp2", 24)
    assert infer_protocol_and_replan({"server": "xpl"}, {"exc_action_size": 10}) == ("xpolicylab", 10)
    assert infer_protocol_and_replan({"server": "xpl"}, {"action_length": 15}) == ("xpolicylab", 15)
    assert infer_protocol_and_replan({"server": "xpl"}, {"replan_steps": 30}) == ("xpolicylab", 30)
    assert infer_protocol_and_replan({"server": "xpl"}, {"replan_steps": 30}, requested_replan=12) == ("xpolicylab", 12)


def test_worker_hook_resolves_unregistered_model(monkeypatch):
    spec = PolicySpec(name="brand-new-vla-99", urls=("ws://127.0.0.1:19999",), protocol="xpolicylab", replan_steps=13)
    for k, v in policy_env_vars(spec).items():
        monkeypatch.setenv(k, v)
    cls = resolve_policy_class("brand-new-vla-99", existing_registry={})
    assert cls.replan == 13


def test_normalize_zero_quaternion_fallback():
    out = normalize_action_quaternions([{"left_ee_pose": [0, 0, 0, 0, 0, 0, 0]}])
    assert out[0]["left_ee_pose"][3:7] == [1.0, 0.0, 0.0, 0.0]


def test_official_registry_resolves_custom_policy_without_env(monkeypatch):
    from spatial.official_policy import OFFICIAL

    monkeypatch.delenv("DOJO_BENCH_POLICY_NAME", raising=False)
    monkeypatch.delenv("DOJO_BENCH_POLICY_PROTOCOL", raising=False)
    monkeypatch.delenv("DOJO_BENCH_REPLAN_STEPS", raising=False)

    assert "my_external_policy" in OFFICIAL
    cls = OFFICIAL["my_external_policy"]
    assert cls.replan == 16
    # Legacy paired-checkpoint keys stay isolated unless xpolicylab protocol is requested
    assert "vla50k" not in OFFICIAL
    assert "vla100k" not in OFFICIAL

    monkeypatch.setenv("DOJO_BENCH_REPLAN_STEPS", "12")
    cls12 = OFFICIAL["another_custom_policy"]
    assert cls12.replan == 12
