# Tracks III & IV: Long-Horizon, Active Dual-Arm & Visual Stress (`extended`)

This package implements **Track III** (`long_dual`, 150 settings: 50 Long-Horizon × 3 seeds, 50 Active Dual-Arm, 50 Auxiliary Visual) and **Track IV** (`visual_stress`, 108 settings × 3 seeds across 4 zero-physics-drift perturbation stages).

## Modules

- **`extended/worker.py`, `extended/expansion_batch.py`, `extended/rendezvous_batch.py`**: Closed-loop Track III execution runners (`long`, `dual`, `visual`) with standardized three-line hierarchical prompts (`Global Task` / `Sub Task` / `Atom Task`) and physical stage-transition monitors.
- **`extended/dual_relaxed.py`**: Offline continuous physical scorer for **D6b Active Dual-Arm Coordination** across 5 bimanual paradigms (`Rendezvous` 16, `Sync Dual-Target` 8, `Asym Hold-Move` 8, `Asym Sequential` 10, `Block Handoff` 8). Includes built-in invariant verification (`stationary = 0.00%`, `perfect = 100.00%`).
- **`extended/visual_v2.py` & `extended/visual_v2_batch.py`**: Track IV four-stage visual robustness engine (**Stage 1** Photometric shifts, **Stage 2** 3D Tabletop texture & background swap, **Stage 3** 3D Near clutter/distractors, **Stage 4** 3D Head-camera extrinsic jitter) with strict zero-physics-drift verification.

## Usage & Verification

```bash
# Track IV visual stress evaluation (via unified CLI or standalone worker)
dojo-bench run --policy ws://127.0.0.1:19950 --name my_policy --suite visual_stress --out ./runs/my_policy --gpus 0
python -m extended.visual_v2_batch \
  --task put_bottles_into_dustbin --layout 0 --gpu 0 \
  --out ./runs/my_policy/visual_stress --urls ./urls.json

# D6b relaxed physical dual-arm scorer & invariant self-test (accepts JSON map or raw result.json directory)
python -m extended.dual_relaxed --self-test
python -m extended.dual_relaxed \
  --traj ./raw_dual_results_dir \
  --out ./runs/my_policy/long_dual/dual_relaxed.json

# Run all 67 CPU unit tests for Tracks III & IV
python -m unittest discover -s extended -p "test_*.py"
```

See [`docs/PROTOCOL.md`](../docs/PROTOCOL.md) for the exact `D4`, `D5`, and `D6b` scoring definitions.
