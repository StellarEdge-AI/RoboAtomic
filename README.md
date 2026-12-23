<div align="center">

<h1>
  <img src="assets/roboatomic-logo.png" alt="RoboAtomic Logo" width="54" align="absmiddle" />
  &nbsp;RoboAtomic
</h1>

<p><strong>An Atomic-Level, Physics-Verified Benchmark for Generalist Bimanual Manipulation Policies</strong></p>

<p>English | <a href="README_zh.md">简体中文</a></p>

<p>
  <a href="https://auriga.stelledge.com/roboatomic/">Project Page</a> ·
  <a href="https://auriga.stelledge.com/roboatomic/#leaderboard">Interactive Leaderboard</a> ·
  <a href="docs/INSTALL.md">Sim Setup (Isaac Sim + RoboDojo)</a> ·
  <a href="dojo_bench/examples/POLICY_PROTOCOL.md">Policy Protocol</a> ·
  <a href="docs/PROTOCOL.md">Scoring Spec</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<p>
  <a href="results/scorecard_17models.json"><img src="https://img.shields.io/badge/Suite-718%20Settings%20%7C%206%20Dims-1d3f72?style=flat-square" alt="RoboAtomic 718 Settings"/></a>
  <a href="#-benchmark-suite--six-dimension-protocol"><img src="https://img.shields.io/badge/Physics-250%20Hz%20PhysX%20%7C%2025%20Hz%20Ctrl-0f766e?style=flat-square" alt="Physics Clock"/></a>
  <a href="#-official-17-model-leaderboard"><img src="https://img.shields.io/badge/Evaluated-17%20Policies%20(9%20VLA%20%2B%208%20WAM)-2563eb?style=flat-square" alt="17 Policies"/></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-c98c32?style=flat-square" alt="MIT License"/></a>
</p>

<img src="assets/bench_statistics.png" alt="RoboAtomic Track-to-Dimension Mapping and Sample Composition (718 Settings / Policy)" width="100%" />

<p><em>RoboAtomic track-to-dimension mapping and sample composition: 6 capability dimensions (D1–D6), 4 evaluation tracks, 14 task sub-categories, 718 settings/policy (12,206+ audited trials across 17 generalist policies).</em></p>

</div>

---

## 📚 Contents

- [Overview & Highlights](#-overview--highlights)
- [Official 17-Model Leaderboard](#-official-17-model-leaderboard)
- [60-Second Offline Reproduction (CPU Only)](#-60-second-offline-reproduction-cpu-only)
- [10-Minute External Policy Onboarding](#-10-minute-external-policy-onboarding)
- [Benchmark Suite & Six-Dimension Protocol](#-benchmark-suite--six-dimension-protocol)
- [Repository Structure](#-repository-structure)
- [Testing & Verification](#-testing--verification)
- [Citation](#-citation)
- [License](#-license)

---

## ✨ Overview & Highlights

**RoboAtomic** evaluates generalist bimanual manipulation policies in closed-loop Isaac Sim / RoboDojo physics (**250 Hz PhysX, 25 Hz control**) across **718 preparation-verified settings per policy** spanning **4 evaluation tracks** and **6 unified capability dimensions (D1–D6)**. Every score is derived strictly from synchronized native contact sensors, 6-DoF rigid-body transforms, and joint telemetry—with **zero LLM judges** and **zero reference-model pairing dependencies**.

- **Unified Six-Dimension Taxonomy (`D1–D6`)**: Balances Instruction Following (`D1`, 15%), 6-DoF Spatial Precision (`D2`, 20%), Grasp & Object Stability (`D3`, 20%), Long-Horizon Chaining (`D4`, 15%), Visual Robustness (`D5`, 10%), and Bimanual Coordination (`D6`, 20% = `0.5·D6a + 0.5·D6b`).
- **718 Settings Across 4 Tracks**: Track I Core (`140` verb-switch + `80` contact-primitive = `220`), Track II Full-Prompt 6-DoF Spatial Precision (`240`), Track III Long-Horizon & Active Dual-Arm (`150`), and Track IV Four-Stage 3D/2D Visual Stress (`108`).
- **3-Seed Multi-Stage Replication**: Both **D4 Long-Horizon** (`50 × 3 = 150` trials/model) and **D5 Visual Stress** (`108 × 3 = 324` trials/model) report 3-seed `mean ± std`.
- **100% Standardized Full-Prompt Tracks I & II**: Three-line hierarchical prompts (`Global Task` / `Sub Task` / `Atom Task`) across Track I Core (`2,640/2,640`, zero prep drops) and Track II Spatial Precision (`DOJO_BENCH_PROMPT_MODE=full`).
- **Model-Agnostic WebSocket Hub**: Plug in any VLA or World Action Model (WAM) in 10 minutes without editing benchmark code ([`POLICY_PROTOCOL.md`](dojo_bench/examples/POLICY_PROTOCOL.md)).
- **Sub-Second CPU Reproducibility**: Complete case-level JSON logs for all 17 evaluated policies ship in [`results/runs/`](results/runs/) for `< 1s` offline verification.

---

## 🏆 Official 17-Model Leaderboard

> **Manifest**: `roboatomic-1.0` (`718 settings / policy`, `+ 3-seed D4 & D5`) · **Denominator**: Shared clean common denominator; execution aborts count as `0`.
> **Recompute offline in `< 1s` (CPU)**: `dojo-bench score --runs-root results/runs --format markdown`

| Rank | Model | Family | **Weighted Total** | D1 Instruction (15%) | D2 Spatial (20%) | D3 Stability (20%) | D4 Long-Horizon (15%) | D5 Visual (10%) | D6 Bimanual (20%) | D6a Isolation | D6b Dual-Arm |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Auriga-Atom (Ours)** (`auriga_atom`) | VLA | **45.97** | **28.57** | **31.23** | **65.21** | **43.19 ± 3.91** | **74.54 ± 4.66** | **42.34** | **48.75** | **35.93** |
| **2** | **Wall-OSS** (`wall_oss`) | VLA | **38.95** | **28.57** | 28.12 | 55.82 | 41.53 ± 3.06 | 64.93 ± 1.39 | 25.77 | 35.27 | 16.28 |
| **3** | **Rex-M1-preview** (`rex_m1`) | VLA | **32.44** | 25.00 | 19.40 | 47.23 | 34.78 ± 0.84 | 68.86 ± 4.99 | 16.29 | 26.43 | 6.15 |
| **4** | **InternW0-Delta** (`internw0_delta`) | WAM | **31.84** | 27.38 | 26.82 | 45.55 | 28.33 ± 2.00 | 48.61 ± 4.69 | 20.77 | 32.68 | 8.86 |
| **5** | **Simate-beta** (`simate_beta`) | VLA | **29.62** | 19.05 | 21.24 | 50.84 | 31.78 ± 1.88 | 44.56 ± 4.07 | 15.60 | 25.98 | 5.22 |
| **6** | **WorldScape-2.5** (`wsp25`) | WAM | **28.78** | 26.19 | 24.22 | 43.44 | 27.72 ± 1.34 | 41.78 ± 4.32 | 14.93 | 22.50 | 7.36 |
| **7** | **Meituan-Robotics-0** (`meituan_robotics_0`) | VLA | **27.41** | 21.43 | 13.14 | 43.79 | 29.28 ± 0.81 | 38.43 ± 1.78 | 22.88 | 33.93 | 11.84 |
| **8** | **VPP2** (`vpp2`) | WAM | **26.76** | 22.62 | 9.49 | 51.19 | 26.94 ± 0.20 | 37.15 ± 1.25 | 17.39 | 29.82 | 4.95 |
| **9** | **Awomo-0.5** (`awomo05`) | WAM | **26.50** | 23.81 | 20.86 | 47.27 | 22.86 ± 1.25 | 19.56 ± 2.09 | 19.59 | 31.07 | 8.10 |
| **10** | **Era0-5B** (`era0_5b`) | VLA | **26.08** | 23.81 | 20.63 | 37.73 | 25.58 ± 2.42 | 30.09 ± 2.51 | 19.94 | 29.82 | 10.05 |
| **11** | **Bagel-1** (`bagel1`) | WAM | **24.36** | 21.43 | 11.55 | 45.47 | 22.33 ± 0.88 | 29.86 ± 1.20 | 17.02 | 28.93 | 5.11 |
| **12** | **PhysBrain-1.5-VLA-3B** (`physbrain_1_5`) | VLA | **23.47** | 17.86 | 19.21 | 41.18 | 20.44 ± 1.26 | 14.47 ± 2.32 | 20.98 | 32.95 | 9.01 |
| **13** | **SANA-Robot-AR** (`sana_robot_ar`) | WAM | **23.09** | 23.81 | 21.28 | 45.46 | 15.72 ± 0.42 | 3.94 ± 3.43 | 17.08 | 29.73 | 4.42 |
| **14** | **HWM-0** (`hwm0`) | WAM | **22.96** | 20.24 | 18.54 | 39.13 | 20.08 ± 1.30 | 28.59 ± 1.00 | 12.57 | 20.27 | 4.88 |
| **15** | **GigaBrain-0.8** (`gigabrain08`) | WAM | **22.01** | 22.62 | 16.44 | 33.50 | 17.36 ± 1.46 | 22.34 ± 1.45 | 18.95 | 18.75 | 19.14 |
| **16** | **DM0.5-MEM** (`dm05_mem`) | VLA | **21.66** | 15.48 | 11.32 | 37.06 | 25.69 ± 0.76 | 22.34 ± 4.28 | 17.85 | 31.34 | 4.37 |
| **17** | **Pi0.5 (RoboDojo)** (`pi05_robodojo_60k`) | VLA | **21.65** | 14.29 | 12.13 | 42.39 | 23.47 ± 1.76 | 20.60 ± 2.44 | 15.10 | 22.05 | 8.15 |

> *Notes*: All 17 policies are scored on `220/220` Track I Core trials (zero prep drops), `238/240` Track II Full-Prompt Spatial trials, `3 × 50` Track III Long-Horizon trials, `50` Relaxed Dual-Arm trials, and `3 × 108` Track IV Visual Stress trials.

<details>
<summary><b>📊 View 12-Model Scorecard & Capability Profile Figure</b></summary>
<br/>
<img src="assets/overall_scorecard.png" alt="Overall 12-model scorecard and six-dimension capability profiles" width="100%" />
</details>

<details>
<summary><b>📷 View Four-Stage 3D/2D Visual Generalization & Camera-Jitter Cliff (D5)</b></summary>
<br/>
<img src="assets/visual_stress.png" alt="Four-stage 3D/2D visual generalization across all 12 models" width="100%" />
</details>

---

## ⚡ 60-Second Offline Reproduction (CPU Only)

Zero GPU, simulator, network access, or policy server is needed to validate the 718-setting manifest or recompute the complete leaderboard from [`results/runs/`](results/runs/).

```bash
# 1. Clone the repository
git clone https://github.com/StellarEdge-AI/RoboAtomic.git
cd RoboAtomic

# 2. Install the lightweight unified CLI (stdlib-only for offline scoring)
pip install -e .

# 3. Validate the 718-setting RoboAtomic manifest
dojo-bench validate
# -> [OK] roboatomic-1.0 valid: {'verb_switch': 140, 'contact_primitives': 80, 'spatial': 240, 'long_dual': 150, 'visual_stress': 108, 'total': 718}

# 4. Recompute the complete 17-model Six-Dimension leaderboard (< 1s)
dojo-bench score --runs-root results/runs --format markdown

# 5. Score any single policy independently (zero reference model required)
dojo-bench score results/runs/auriga_atom --mode independent --format table
```

> **Without `pip install -e .`**, run directly via `PYTHONPATH=. python -m dojo_bench ...`.

---

## 🔌 10-Minute External Policy Onboarding

Evaluate **any** custom bimanual manipulation policy without modifying benchmark source code or depending on any private harness repository (see [`docs/INSTALL.md`](docs/INSTALL.md) for official **Isaac Sim 5.1 + RoboDojo** setup and [`CONTRIBUTING.md`](CONTRIBUTING.md) for the PR checklist):

1. **Start a WebSocket policy server** implementing [`dojo_bench/examples/POLICY_PROTOCOL.md`](dojo_bench/examples/POLICY_PROTOCOL.md) (CPU reference server: [`dojo_bench/examples/dummy_policy_server.py`](dojo_bench/examples/dummy_policy_server.py)).
2. **Extract bundled Core schedule assets and run the 10-second preflight doctor**:
   ```bash
   dojo-bench fetch-assets --dest ./bench_assets
   dojo-bench doctor --policy ws://127.0.0.1:19950 --schedules-dir ./bench_assets
   ```
3. **Run closed-loop tracks and score jointly**:
   ```bash
   # All 4 Tracks (718 settings: Core + Spatial + Long-Horizon/Dual-Arm + Visual Stress)
   # Automatically computes long_dual/dual_relaxed.json (D6b) and visual_stress/seed0.json (D5)
   DOJO_BENCH_PROMPT_MODE=full dojo-bench run \
     --policy ws://127.0.0.1:19950 \
     --name my_policy \
     --out ./runs/my_policy \
     --gpus 0,1,2,3 --per-gpu 4

   # Optional: 3-seed replications for D4 Long-Horizon and D5 Visual Stress
   for SEED in 1 2; do
     dojo-bench run --policy ws://127.0.0.1:19950 --name my_policy --out ./runs/my_policy \
       --suite long_dual --seed "$SEED" --gpus 0,1,2,3 --per-gpu 4
     dojo-bench run --policy ws://127.0.0.1:19950 --name my_policy --out ./runs/my_policy \
       --suite visual_stress --seed "$SEED" --gpus 0,1,2,3 --per-gpu 4
   done

   # Score alongside all 12 published policies on one shared denominator (< 1s CPU)
   dojo-bench score ./runs/my_policy --runs-root results/runs --format table
   ```

---

## 📐 Benchmark Suite & Six-Dimension Protocol

### Four Evaluation Tracks ([`roboatomic_718.json`](dojo_bench/manifests/roboatomic_718.json))

| Track | Suite | Settings / Policy | Replications | Target Dimensions |
| :---: | :--- | :---: | :---: | :--- |
| **Track I** | Core (`verb_switch` 140 + `contact_primitives` 80) | 220 | 1 | `D1` Instruction, `D3` Stability, `D6a` Isolation |
| **Track II** | Spatial Precision (Full-Prompt: `Place`, `Stop`, `Orient`, `Insert`) | 240 | 1 | `D2` Spatial Precision |
| **Track III** | Long-Horizon (`50`) + Active Dual-Arm (`50`) + Auxiliary Visual (`50`) | 150 | 3 seeds (`Long`) | `D4` Long-Horizon, `D6b` Active Dual-Arm, `D3` Lift |
| **Track IV** | Visual Stress (4 stages × 3 tasks × 4 layouts × 9 conds) | 108 | 3 seeds | `D5` Visual Robustness |
| **Total** | **RoboAtomic** | **718** | — | **D1–D6 (100% Weight)** |

### Six Capability Dimensions

| Dimension | Weight | Physical Metric Definition |
| :--- | :---: | :--- |
| **D1 · Instruction Following** | 15% | Mean of `Reach vs. Grasp` exclusivity, `Close vs. Grasp` exclusivity, and `First-Contact Target` grounding on Track I-A (`verb_switch`). |
| **D2 · Spatial Precision** | 20% | Mean continuous 6-DoF precision across `Place`, `Stop`, `Orient`, and `Insert` (100% Full-Prompt): $s_{\text{pos}} = \max(0, 1 - d_{3\text{D}}/100\text{ mm})$, with orientation gating $0.5 s_{\text{pos}} + 0.5 s_{\text{pos}} s_{\text{ori}}$ over $0\text{--}45^\circ$. |
| **D3 · Grasp & Object Stability** | 20% | Mean of `Empty-Hand Grasp & Lift`, `Terminal Grasp Hold`, `Continuous Bilateral Contact`, and `Stable Handover Placement`. |
| **D4 · Long-Horizon Chaining** | 15% | 3-seed mean of $0.5 \times \text{Full Chain SR} + 0.5 \times \text{Stage Progress}$ across 50 multi-stage tasks (`150` trials/model). |
| **D5 · Visual Robustness** | 10% | 3-seed mean of 4-stage **Macro Joint SR** ($P(\text{clean} \land \text{perturbed})$) across Photometric, 3D Table Texture, 3D Near Clutter, and 3D Head-Camera Extrinsic Jitter (`324` trials/model). |
| **D6 · Bimanual Coordination** | 20% | Equal blend $0.5 \times \text{D6a} + 0.5 \times \text{D6b}$: passive idle-arm isolation (`≤ 25 mm` drift) + relaxed continuous active dual-arm coordination across 50 cases (`Asym Hold-Move`, `Asym Sequential`, `Handoff`, `Rendezvous`, `Sync Dual`; [`extended/dual_relaxed.py`](extended/dual_relaxed.py)). |

For exact formulas, tolerances, and canonical JSON schemas, see [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

<details>
<summary><b>🖼️ View Annotated Closed-Loop Visual Task Gallery Across All Six Dimensions (D1–D6)</b></summary>
<br/>
<img src="assets/task_gallery.png" alt="Annotated Closed-Loop Visual Gallery Across All Six RoboAtomic Dimensions" width="100%" />
</details>

<details>
<summary><b>🏗️ View Four-Track Closed-Loop Evaluation Framework Diagram</b></summary>
<br/>
<img src="assets/bench_pipeline.png" alt="RoboAtomic Four-Track Closed-Loop Evaluation Framework" width="100%" />
</details>

---

## 📁 Repository Structure

```text
RoboAtomic/
├── assets/                          # Logo & high-DPI benchmark overview / analysis figures
├── docs/
│   ├── INSTALL.md                   # Official Isaac Sim 5.1 + RoboDojo setup & Docker guide
│   └── PROTOCOL.md                  # Complete 4-track & 6-dimension physical grading specification
├── dojo_bench/
│   ├── cli.py                       # Unified CLI (list, validate, fetch-assets, doctor, run, score)
│   ├── manifest.py                  # RoboAtomic 718-setting manifest loader & validator
│   ├── manifests/roboatomic_718.json # Canonical 718-setting manifest (zero host paths)
│   ├── scorer.py                    # Self-contained 6-dimension offline scorer (CPU < 1s)
│   ├── runner.py                    # Multi-GPU & multi-endpoint WebSocket orchestrator
│   ├── sim_runtime/                 # Self-contained RoboDojo / Isaac Sim adapters & Track I worker
│   ├── doctor.py                    # 10-second preflight check & schedule/fixture extractor
│   ├── assets/core_schedules.tar.gz # Bundled Track I Core schedules (220) & fixtures (14)
│   ├── examples/                    # CPU dummy WebSocket server + wire protocol spec
│   └── tests/                       # CPU unit & offline-parity tests
├── environment/
│   ├── requirements-sim.txt         # Simulation-side Python extras for RoboDojo env
│   └── check_native.py              # Native Isaac Sim / RoboDojo / CUDA / FFmpeg preflight check
├── spatial/                         # Track II 6-DoF spatial precision suite
├── extended/
│   ├── visual_v2.py                 # Track IV 4-stage 3D/2D visual stress engine (zero physics drift)
│   ├── dual_relaxed.py              # Track III D6b relaxed physical dual-arm scorer + self-test
│   └── test_*.py                    # 67 CPU unit tests for Tracks III & IV
├── scoring/
│   └── placement.py                 # Placement task definitions shared by Track III
├── results/
│   ├── scorecard_17models.json      # Generated 17-model 6-dimension scorecard JSON
│   └── runs/                        # Complete case-level JSON logs for all 17 evaluated policies
├── Dockerfile                       # Headless GPU container recipe (Isaac Sim 5.1 + RoboAtomic)
├── .github/workflows/ci.yml         # Automated CPU CI (manifest, scorer, unit tests)
├── CONTRIBUTING.md                  # External policy onboarding & PR checklist
├── CITATION.bib                     # BibTeX entry
├── LICENSE                          # MIT License
└── pyproject.toml                   # Python package metadata & dojo-bench entrypoint
```

---

## ✅ Testing & Verification

```bash
# 1. Validate manifest & recompute 17-model scorecard
dojo-bench validate
dojo-bench score --runs-root results/runs --format markdown

# 2. Manifest, doctor, adapter & offline scorer tests
python -m pytest -q dojo_bench/tests/

# 3. Track III & IV physics and visual-perturbation unit tests (67 tests)
python -m unittest discover -s extended -p "test_*.py"

# 4. D6b relaxed scorer invariant self-test (stationary = 0.00%, perfect = 100.00%)
python -m extended.dual_relaxed --self-test
```

---

## 📝 Citation

If you find **RoboAtomic** or **Auriga-Atom** useful in your research, please cite our technical report (also provided in [`CITATION.bib`](CITATION.bib)):

```bibtex
@misc{aurigaatom2026,
  title  = {Auriga-Atom: Hierarchical Composition of Deliberative Planners and Action Models for Bimanual Manipulation},
  author = {StellarEdge AI Technical Team},
  year   = {2026}
}
```

---

## 📄 License

Benchmark evaluation code, manifests, and archived result logs are released under the **MIT License** ([`LICENSE`](LICENSE)). Third-party ecosystem notices appear in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
