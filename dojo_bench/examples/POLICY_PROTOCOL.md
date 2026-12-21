# Policy Server Wire Protocol & Integration Guide (`dojo-bench`)

`dojo-bench` decouples policy inference from Isaac Sim via a lightweight WebSocket + msgpack-numpy RPC protocol. Any VLA or World Action Model (WAM) can be benchmarked across all **718 RoboAtomic settings** with **zero edits to `dojo-bench`**.

## 1. 10-Minute Onboarding Checklist

```bash
# Step 1: Validate local manifest (718 settings)
python -m dojo_bench validate

# Step 2: Extract bundled Track I Core schedule assets (220 schedules)
python -m dojo_bench fetch-assets --dest ./bench_assets

# Step 3: Start the CPU-only reference server (or your own model server)
python dojo_bench/examples/dummy_policy_server.py --port 19950 --replan-steps 16

# Step 4: Run `doctor` to verify handshake, observation schema, action shapes & unit quaternions
python -m dojo_bench doctor --policy ws://127.0.0.1:19950 --schedules-dir ./bench_assets/schedules

# Step 5: Smoke-test 1 task before launching the full 718-setting suite
DOJO_BENCH_PROMPT_MODE=full python -m dojo_bench run --policy ws://127.0.0.1:19950 --name my_model \
  --suite spatial --filter 3.1--bowl--0--near --gpus 0 --out ./runs/smoke
```

## 2. Observation & Action Contract (ARX-X5 Dual-Arm, `env_origin` Frame)

### Inputs (`update_obs` payload)

| Field | Shape / Type | Convention |
| :--- | :--- | :--- |
| `vision.cam_head.color` | `(H, W, 3) uint8` | **RGB** channel order (head camera) |
| `vision.cam_left_wrist.color` | `(H, W, 3) uint8` | **RGB** channel order (left wrist) |
| `vision.cam_right_wrist.color` | `(H, W, 3) uint8` | **RGB** channel order (right wrist) |
| `state.left_ee_pose` | `(7,) float32` | `[x, y, z, qw, qx, qy, qz]` in meters (`env_origin`), **wxyz** unit quaternion |
| `state.left_ee_joint_state` | `(1,) float32` | Left gripper opening in meters (`0.0` closed .. `0.088` open) |
| `state.right_ee_pose` | `(7,) float32` | `[x, y, z, qw, qx, qy, qz]` in meters (`env_origin`), **wxyz** unit quaternion |
| `state.right_ee_joint_state` | `(1,) float32` | Right gripper opening in meters (`0.0` closed .. `0.088` open) |
| `instruction` | `str` | Natural language task / atomic instruction |
| `_client_id` / `_sana_client_id` / `_vpp2_client_id` | `str` | Unique concurrent episode ID (isolate per-episode history/KV state!) |

> **Joint-space models** (e.g., models requiring `left_arm_joint_state` / `right_arm_joint_state`): convert `*_ee_pose` -> 6-DoF ARX-X5 joint angles on the server side via IK and convert predicted joint chunks back to EE7 poses via FK before returning `get_action`.

### Outputs (`get_action` return value)

Return a `list[dict]` of length `>= replan_steps` (any `replan_steps` in `1..64` is supported, e.g., `8, 10, 15, 16, 24, 30`). Each element must contain:

```python
{
    "left_ee_pose": np.ndarray,         # shape (7,) float32, [x, y, z, qw, qx, qy, qz]
    "left_ee_joint_state": np.ndarray,  # shape (1,) float32, meters [0.0, 0.088]
    "right_ee_pose": np.ndarray,        # shape (7,) float32, [x, y, z, qw, qx, qy, qz]
    "right_ee_joint_state": np.ndarray, # shape (1,) float32, meters [0.0, 0.088]
}
```

## 3. Required RPC Methods

| RPC Method | Purpose |
| :--- | :--- |
| `hello` (WS frame) | Return `{"server": "<name>", "replan_steps": <int>}` |
| `benchmark_identity` (optional) | Return `{"checkpoint": "<id>", "replan_steps": <int>}` for automatic chunk-size detection |
| `reset_client(payload)` | Clear per-`_client_id` history / memory buffers at episode start |
| `prime_rgb(obs)` | (Core `trajectory` history) Ingest pre-handoff RGB frames with integer `native_step` |
| `observe_rgb(obs)` | (Core intermediate steps) Ingest intermediate RGB frames between replans |
| `update_obs(obs)` | Ingest current RGB + EE16 `state` + `instruction` |
| `get_action(payload)` | Return `replan_steps` EE16 actions |

## 4. Common Pitfalls Avoided Automatically by `dojo-bench`

1. **Non-unit quaternions from diffusion/flow models**: `dojo-bench run` normalizes `[qw, qx, qy, qz]` by default (disable with `--no-unit-quat`).
2. **Multi-session concurrency**: `dojo-bench` injects `_client_id`, `_sana_client_id`, and `_vpp2_client_id` into **all** calls (`reset_client`, `prime_rgb`, `observe_rgb`, `update_obs`, `get_action`). Evict idle sessions on your server if you cache GPU KV states to avoid VRAM growth.
3. **Arbitrary `replan_steps`**: advertise `replan_steps` in `hello` or `benchmark_identity`, or pass `--replan-steps <N>` on the CLI.
