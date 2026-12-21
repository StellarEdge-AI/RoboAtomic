"""Drop-in dynamic policy resolver for Core / Spatial / Extended workers.

When `dojo-bench run` launches workers with `DOJO_BENCH_POLICY_NAME`,
`DOJO_BENCH_POLICY_PROTOCOL`, `DOJO_BENCH_REPLAN_STEPS`, and
`DOJO_BENCH_UNIT_QUAT`, workers can call `resolve_policy_class(name, existing)`
to obtain a protocol-compliant adapter for ANY new model with ANY `replan_steps`
without editing `official_policy.py`.
"""
from __future__ import annotations

from typing import Any

from dojo_bench.policy_adapter import env_policy_overrides, make_generic_xpl_policy


def resolve_policy_class(
    model_name: str,
    existing_registry: dict[str, Any],
    *,
    wall_cls=None,
    vpp_cls=None,
    validate_fn=None,
):
    """Return an existing registered policy class OR synthesize a generic one from env."""
    if model_name in existing_registry:
        return existing_registry[model_name]

    env_name, env_proto, env_replan, unit_quat = env_policy_overrides()
    if env_name and env_name == model_name:
        if env_proto == "wallx" and wall_cls is not None:
            return wall_cls
        if env_proto == "vpp2" and vpp_cls is not None:
            return vpp_cls
        replan = env_replan or 16
        return make_generic_xpl_policy(model_name, replan, unit_quat=unit_quat, validate_fn=validate_fn)

    raise KeyError(
        f"Unknown policy model {model_name!r}; pass --protocol/--replan-steps via `dojo-bench run` "
        f"or set DOJO_BENCH_POLICY_NAME={model_name} and DOJO_BENCH_REPLAN_STEPS=<N>."
    )
