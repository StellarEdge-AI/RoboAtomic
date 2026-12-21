# Contributing & Submitting a Policy to RoboAtomic

Thank you for contributing to **RoboAtomic**! Follow this checklist to evaluate a custom manipulation policy and submit results or improvements cleanly.

## 1. Implement a WebSocket Policy Endpoint

RoboAtomic is **100% model-agnostic**: you do not need to modify benchmark source code. Expose any WebSocket server implementing the wire contract in [`dojo_bench/examples/POLICY_PROTOCOL.md`](dojo_bench/examples/POLICY_PROTOCOL.md).

- Reference CPU dummy server: [`dojo_bench/examples/dummy_policy_server.py`](dojo_bench/examples/dummy_policy_server.py)
- Expected observation inputs: head RGB, left/right wrist RGB, robot proprioception, and three-line hierarchical prompt (`Global Task` / `Sub Task` / `Atom Task`).

## 2. Preflight & Closed-Loop Evaluation

First install official **Isaac Sim 5.1 + RoboDojo** following [`docs/INSTALL.md`](docs/INSTALL.md), then run:

```bash
# 1. Install CLI + simulation extras and extract bundled Track I schedules & fixtures
pip install -e .
pip install -r environment/requirements-sim.txt
dojo-bench fetch-assets --dest ./bench_assets

# 2. Verify native simulator environment & live policy WebSocket endpoint
python environment/check_native.py --robodojo-root /workspace/RoboDojo
dojo-bench doctor --policy ws://127.0.0.1:19950 --schedules-dir ./bench_assets

# 3. Execute all 4 tracks (718 settings; auto-generates D6b dual_relaxed.json and D5 seed0.json)
DOJO_BENCH_PROMPT_MODE=full dojo-bench run \
  --policy ws://127.0.0.1:19950 \
  --name my_policy \
  --out ./runs/my_policy \
  --gpus 0,1,2,3 --per-gpu 4

# 4. Multi-seed replication for D4 Long-Horizon and D5 Visual Stress (seeds 1 & 2)
for SEED in 1 2; do
  dojo-bench run --policy ws://127.0.0.1:19950 --name my_policy --out ./runs/my_policy --suite long_dual --seed "$SEED" --gpus 0,1,2,3 --per-gpu 4
  dojo-bench run --policy ws://127.0.0.1:19950 --name my_policy --out ./runs/my_policy --suite visual_stress --seed "$SEED" --gpus 0,1,2,3 --per-gpu 4
done

# 5. Recompute the joint 6-dimension scorecard on CPU (< 1s)
dojo-bench score ./runs/my_policy --runs-root results/runs --format markdown
```

## 3. Pull Request Checklist

Before opening a pull request (new policy logs, bug fix, or new diagnostic):

- [ ] `dojo-bench validate` exits `0` (`718` settings valid).
- [ ] `python -m pytest -q dojo_bench/tests/` passes.
- [ ] `python -m unittest discover -s extended -p "test_*.py"` passes (`67/67`).
- [ ] `python -m extended.dual_relaxed --self-test` passes (`stationary = 0.00%`, `perfect = 100.00%`).
- [ ] Submitted run directories under `results/runs/<model>/` contain only compact case-level JSON logs + `run_meta.json` (no large video files, checkpoints, or machine-specific local paths).
- [ ] All 6 dimensions use the shared clean denominator with execution aborts counted as `0`.
