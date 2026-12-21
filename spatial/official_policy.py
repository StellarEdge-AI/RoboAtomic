"""Unified policy adapters for Track II Spatial evaluation."""
import hashlib
from dojo_bench.sim_runtime.ws_client import WallXSession, validate_actions

WALL = "wall-oss-1.0-lite-robodojo"
VPP = "vpp2-joint2b-s100000"


class WallTransport:
    def __init__(self, client):
        self.client = client

    def reset(self):
        return self.client.reset()

    def call(self, name, obs, *, step):
        if name != "infer":
            raise ValueError("unexpected memory client call")
        return self.client.request("infer", {"observation": obs}, step=step)["payload"]


class WallPolicy:
    replan = 16

    def __init__(self, client, task, trial):
        if client.hello.get("server") != "wall_x":
            raise ValueError("unexpected WALL-OSS endpoint")
        self.session = WallXSession(WallTransport(client), replan_steps=self.replan)
        self.session.reset(task_id=task, context_key=hashlib.sha256(trial.encode()).hexdigest())

    def observe(self, step, images, state, prompt):
        if step != self.session.frame + 1:
            raise ValueError("missing native frame in WALL-OSS history")
        self.session.add_frames([images["cam_head"]])

    def infer(self, images, state, prompt):
        reply = self.session.infer(images, state, prompt)
        if reply["chunk_length"] != 32:
            raise ValueError("unexpected WALL-OSS prediction horizon")
        return reply["actions"], dict(
            task_block_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            memory_frame_ids=reply["memory_frame_ids"],
            sim_frame=reply["sim_frame"],
            inference_seconds=reply["inference_seconds"],
        )


class VPPPolicy:
    replan = 24

    def __init__(self, client, task, trial):
        if (client.hello.get("server") != VPP or client.hello.get("weights", {}).get("action.pt") !=
                "e3c8bb0e787c6f10e38afc154c75855a0f8b90d747fc5d8767c367d2050e8933"):
            raise ValueError("unexpected VPP2 checkpoint")
        self.client = client
        self.tag = {"_vpp2_client_id": trial}
        self.step = -1
        self.client.call("reset_client", self.tag)

    def observe(self, step, images, state, prompt):
        if step != self.step + 1:
            raise ValueError("missing native frame in VPP2 history")
        self.client.call("update_obs", dict(self.tag, vision={k: {"color": v} for k, v in images.items()},
                                            state=state, instruction=prompt), step=step)
        self.step = step

    def infer(self, images, state, prompt):
        result = self.client.call("get_action", self.tag, step=self.step)
        actions = validate_actions(result, minimum=self.replan)
        if len(actions) != self.replan:
            raise ValueError("unexpected VPP2 deployment action chunk")
        return actions, dict(task_block_sha256=hashlib.sha256(prompt.encode()).hexdigest(), sim_frame=self.step)


def _make_xpl_policy(model_name, replan_steps=None):
    class MultiSessionXPLPolicy:
        replan = int(replan_steps) if replan_steps is not None else 16

        def __init__(self, client, task, trial):
            import os
            self.client = client
            self.tag = {"_sana_client_id": trial, "_vpp2_client_id": trial, "_client_id": trial}
            self.step = -1
            self.unit_quat = os.environ.get("DOJO_BENCH_UNIT_QUAT", "1") != "0"
            if replan_steps is None:
                hello_rp = (getattr(client, "hello", None) or {}).get("replan_steps")
                if isinstance(hello_rp, int) and 1 <= hello_rp <= 64:
                    self.replan = hello_rp
            self.client.call("reset_client", self.tag)

        def observe(self, step, images, state, prompt):
            if step != self.step + 1:
                raise ValueError(f"missing native frame in {model_name} history: got {step} after {self.step}")
            self.client.call(
                "update_obs",
                dict(self.tag, vision={k: {"color": v} for k, v in images.items()}, state=state, instruction=prompt),
                step=step,
            )
            self.step = step

        def infer(self, images, state, prompt):
            result = self.client.call("get_action", self.tag, step=self.step)
            actions = validate_actions(result, minimum=self.replan)
            if len(actions) < self.replan:
                raise ValueError(f"{model_name} returned short chunk {len(actions)} < {self.replan}")
            chunk = actions[:self.replan]
            if self.unit_quat:
                from dojo_bench.policy_adapter import normalize_action_quaternions
                chunk = normalize_action_quaternions(chunk)
            return chunk, dict(
                task_block_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                sim_frame=self.step,
            )

    MultiSessionXPLPolicy.__name__ = f"XPLPolicy_{model_name.replace('-', '_')}"
    return MultiSessionXPLPolicy


OFFICIAL = {
    WALL: WallPolicy,
    VPP: VPPPolicy,
    "sana-robot-ar-robodojo": _make_xpl_policy("sana-robot-ar-robodojo", 16),
    "era0-5b-robodojo": _make_xpl_policy("era0-5b-robodojo", 10),
    "hwm-0-preview-robodojo": _make_xpl_policy("hwm-0-preview-robodojo", 30),
    "worldscape-policy-2-5": _make_xpl_policy("worldscape-policy-2-5", 24),
    "gigabrain-0.8-wam": _make_xpl_policy("gigabrain-0.8-wam", 16),
    "bagel-robotics-1": _make_xpl_policy("bagel-robotics-1", 16),
    "awomo-0.5-robodojo": _make_xpl_policy("awomo-0.5-robodojo", 8),
    "rex-m1-preview": _make_xpl_policy("rex-m1-preview", 15),
    "simate-beta": _make_xpl_policy("simate-beta", 10),
}

_LEGACY_PAIRED_MODELS = frozenset({"vla50k", "vla100k"})


class _DynamicOfficialRegistry(dict):
    """Registry that resolves any custom external policy via the generic XPolicyLab adapter.

    Works both when launched via `dojo-bench run` (honoring DOJO_BENCH_POLICY_PROTOCOL and
    DOJO_BENCH_REPLAN_STEPS) AND when a worker (`spatial.worker`, `extended.worker`,
    `extended.visual_v2_batch`) is invoked directly from the command line with an arbitrary
    custom policy name.
    """

    def _is_legacy_branch(self, key: str) -> bool:
        import os
        proto = os.environ.get("DOJO_BENCH_POLICY_PROTOCOL", "").strip().lower()
        if proto == "stellarvla":
            return True
        if key in _LEGACY_PAIRED_MODELS and proto not in ("xpolicylab", "wallx", "vpp2"):
            return True
        return False

    def __contains__(self, key):
        if super().__contains__(key):
            return True
        if not isinstance(key, str) or not key or self._is_legacy_branch(key):
            return False
        return True

    def __getitem__(self, key):
        if super().__contains__(key):
            return super().__getitem__(key)
        if not isinstance(key, str) or not key or self._is_legacy_branch(key):
            raise KeyError(key)
        import os
        proto = os.environ.get("DOJO_BENCH_POLICY_PROTOCOL", "xpolicylab").strip().lower()
        if proto == "wallx":
            return WallPolicy
        if proto == "vpp2":
            return VPPPolicy
        raw_rp = os.environ.get("DOJO_BENCH_REPLAN_STEPS", "").strip()
        rp = int(raw_rp) if raw_rp.isdigit() else None
        return _make_xpl_policy(key, rp)


OFFICIAL = _DynamicOfficialRegistry(OFFICIAL)
