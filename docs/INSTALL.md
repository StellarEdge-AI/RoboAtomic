# Closed-Loop Simulation Installation Guide (Isaac Sim 5.1 + RoboDojo)

This guide covers everything needed to run **closed-loop physics evaluation** (`dojo-bench run`, Track I–IV) from scratch against any custom bimanual manipulation policy.

> **Offline Scoring Only?** You do **not** need Isaac Sim, RoboDojo, or a GPU to validate the 718-setting manifest or recompute the 12-model leaderboard (`pip install -e .` on CPU takes `< 10s`).

RoboAtomic bundles its own self-contained simulation adapters ([`dojo_bench/sim_runtime/`](../dojo_bench/sim_runtime/)) and Track I preparation fixtures ([`core_schedules.tar.gz`](../dojo_bench/assets/core_schedules.tar.gz)). The only external simulator stack you need is the official open-source **RoboDojo + NVIDIA Isaac Sim 5.1** environment.

---

## 1. System Prerequisites

| Component | Recommended Specification |
| :--- | :--- |
| **OS** | Ubuntu 22.04 LTS (Linux x86\_64) |
| **GPU** | NVIDIA RTX GPU with ≥ 16 GB VRAM (24 GB+ recommended for multi-worker parallelism) |
| **Driver & CUDA** | NVIDIA Driver 570 or 580 · CUDA 12.8 |
| **System Packages** | Vulkan runtime (`libvulkan1`, `mesa-vulkan-drivers`, `vulkan-tools`) & FFmpeg with `libx264` |
| **Disk Space** | ≥ 60 GB free (Isaac Sim 5.1 + RoboDojo USD scenes & ARX-X5 assets) |

Install Vulkan and FFmpeg on Ubuntu 22.04:

```bash
sudo apt-get update && sudo apt-get install -y \
  git git-lfs curl wget ffmpeg \
  libvulkan1 mesa-vulkan-drivers vulkan-tools \
  libglib2.0-0 libgl1-mesa-glx libsm6 libxext6 libxrender1
ffmpeg -encoders 2>/dev/null | grep libx264
```

---

## 2. Install Official RoboDojo + Isaac Sim 5.1 + Assets

Clone the official [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) repository and run its native installer, which creates the `RoboDojo` Conda environment, installs **Isaac Sim 5.1**, **Isaac Lab**, **CuRobo**, and downloads the **ARX-X5** robot URDF and **42-task USD scene assets** (also hosted on [Hugging Face (`RoboDojo-Benchmark`)](https://huggingface.co/RoboDojo-Benchmark)):

```bash
# 1. Clone official RoboDojo into /workspace/RoboDojo (recommended default path)
git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git /workspace/RoboDojo
cd /workspace/RoboDojo

# 2. Run the official installer (creates Conda env 'RoboDojo', installs Isaac Sim 5.1, Isaac Lab & assets)
bash scripts/install.sh -i

# 3. Activate the simulator environment
conda activate RoboDojo
```

### Verify Expected RoboDojo Asset Layout

After installation, confirm the following directories exist under `/workspace/RoboDojo`:

```text
/workspace/RoboDojo/
├── Assets/
│   ├── Object/RoboDojo/                      # Task object meshes & USD scenes
│   ├── Eval_Layout/RoboDojo/arx_x5/          # Seed/layout JSON definitions (layouts 0–7)
│   └── Robots/x5/                            # ARX-X5 bimanual URDF (X5A.urdf) & configs
├── env_cfg/
│   └── arx_x5.yml                            # ARX-X5 simulator environment config
├── task/RoboDojo/config/                     # Per-task YAML configs (stack_bowls.yml, ...)
└── XPolicyLab/                               # XPolicyLab base utilities
```

> If your RoboDojo checkout is located elsewhere, set `export DOJO_BENCH_ROBODOJO_ROOT=/path/to/RoboDojo`.

---

## 3. Install RoboAtomic & Simulation Dependencies

Inside the activated `RoboDojo` Conda environment:

```bash
# 1. Clone RoboAtomic
git clone https://github.com/StellarEdge-AI/RoboAtomic.git
cd RoboAtomic

# 2. Install RoboAtomic CLI and simulation-side Python extras
pip install -e .
pip install -r environment/requirements-sim.txt

# 3. Extract bundled Track I schedules (220) and preparation fixtures (14)
dojo-bench fetch-assets --dest ./bench_assets
```

---

## 4. Run the Native Environment Preflight

Verify that Isaac Sim, RoboDojo assets, ARX-X5 URDF, CUDA, `dojo_bench.sim_runtime`, and `ffmpeg/libx264` are all wired correctly:

```bash
export DOJO_BENCH_ROBODOJO_ROOT=/workspace/RoboDojo
export DOJO_BENCH_ROBODOJO_PY="$(which python)"
export DOJO_BENCH_SCHEDULES_DIR="$(pwd)/bench_assets"

python environment/check_native.py --robodojo-root "$DOJO_BENCH_ROBODOJO_ROOT"
```

Every check should print `[PASS]`.

---

## 5. Connect Any Policy Server & Launch Closed-Loop Evaluation

Your manipulation policy runs in its **own isolated process / Conda environment / GPU** and communicates with RoboAtomic strictly over WebSocket ([`POLICY_PROTOCOL.md`](../dojo_bench/examples/POLICY_PROTOCOL.md)).

### Quick Smoke Test (CPU Dummy Policy Server)

```bash
# Terminal 1: start the included reference dummy policy server
python dojo_bench/examples/dummy_policy_server.py --port 19950

# Terminal 2: run the 10-second preflight doctor
dojo-bench doctor --policy ws://127.0.0.1:19950 --schedules-dir ./bench_assets
```

### Full 718-Setting Closed-Loop Evaluation

```bash
# 1. All 4 Tracks (718 settings): Core (220) + Full-Prompt Spatial (240) +
#    Long-Horizon & Active Dual-Arm (150, auto-computes long_dual/dual_relaxed.json) +
#    Visual Stress (108, writes visual_stress/seed0.json)
DOJO_BENCH_PROMPT_MODE=full dojo-bench run \
  --policy ws://127.0.0.1:19950 \
  --name my_policy \
  --out ./runs/my_policy \
  --robodojo-root "$DOJO_BENCH_ROBODOJO_ROOT" \
  --robodojo-python "$DOJO_BENCH_ROBODOJO_PY" \
  --schedules-dir ./bench_assets \
  --gpus 0,1,2,3 --per-gpu 4

# 2. Multi-seed replication (seeds 1 & 2) for D4 Long-Horizon (50 x 2) and D5 Visual Stress (108 x 2)
for SEED in 1 2; do
  dojo-bench run \
    --policy ws://127.0.0.1:19950 --name my_policy --out ./runs/my_policy \
    --suite long_dual --seed "$SEED" \
    --robodojo-root "$DOJO_BENCH_ROBODOJO_ROOT" --robodojo-python "$DOJO_BENCH_ROBODOJO_PY" \
    --gpus 0,1,2,3 --per-gpu 4
  dojo-bench run \
    --policy ws://127.0.0.1:19950 --name my_policy --out ./runs/my_policy \
    --suite visual_stress --seed "$SEED" \
    --robodojo-root "$DOJO_BENCH_ROBODOJO_ROOT" --robodojo-python "$DOJO_BENCH_ROBODOJO_PY" \
    --gpus 0,1,2,3 --per-gpu 4
done

# 3. Score alongside all 12 published policies on one shared clean denominator (< 1s CPU)
dojo-bench score ./runs/my_policy --runs-root results/runs --format markdown
```

> **Standalone Track IV Verification (Zero Policy Server Required)**: You can verify zero-physics-drift 3D visual perturbations on any scene directly via:
> ```bash
> python -m extended.visual_v2_batch --verify-only --task bowl_pickup --layout 0 --gpu 0 --out ./vis_verify
> ```

---

## 6. Optional: Docker Container Build

A reproducible headless GPU [`Dockerfile`](../Dockerfile) is provided at the repository root. Mount your downloaded RoboDojo assets at `/workspace/RoboDojo` when launching:

```bash
docker build -t roboatomic:sim .

docker run --rm --gpus all --network host \
  -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES \
  -v /path/to/RoboDojo:/workspace/RoboDojo \
  -v "$(pwd)/runs:/workspace/runs" \
  roboatomic:sim \
  environment/check_native.py --robodojo-root /workspace/RoboDojo
```

---

## 7. Environment Variable Reference

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DOJO_BENCH_ROBODOJO_ROOT` | `/workspace/RoboDojo` | Official RoboDojo repository & assets root |
| `DOJO_BENCH_ROBODOJO_PY` | `sys.executable` | Python executable inside the `RoboDojo` / Isaac Sim env |
| `DOJO_BENCH_SCHEDULES_DIR` | `./bench_assets` | Directory extracted by `dojo-bench fetch-assets` |
| `DOJO_BENCH_PROMPT_MODE` | `full` | Track II Spatial prompt mode (`full` 3-line recommended) |
| `DOJO_BENCH_EXTRA_PYTHONPATH` | *(empty)* | Optional colon-separated extra `PYTHONPATH` entries |
