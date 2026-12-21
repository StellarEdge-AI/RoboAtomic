# RoboAtomic Evaluation Protocol & Physical Grading Specification

This document specifies the four closed-loop evaluation tracks, the six unified capability dimensions (`D1–D6`), and the physics-grounded grading formulas implemented in [`dojo_bench/scorer.py`](../dojo_bench/scorer.py) and [`extended/dual_relaxed.py`](../extended/dual_relaxed.py).

Every metric is computed purely from synchronized 250 Hz PhysX contact sensors, 6-DoF rigid-body transforms, and joint telemetry (25 Hz policy control) — with **zero LLM judges** and **zero reference-model pairing dependencies**.

---

## 1. Four Evaluation Tracks (`roboatomic_718.json`)

| Track | Suite Key | Settings / Policy | Replications | Primary Dimensions |
| :---: | :--- | :---: | :---: | :--- |
| **Track I-A** | `verb_switch` | 140 | 1 | `D1` Instruction Following, `D3` Stability, `D6a` Isolation |
| **Track I-B** | `contact_primitives` | 80 | 1 | `D3` Stability, `D6a` Isolation |
| **Track II** | `spatial` | 240 | 1 | `D2` 6-DoF Spatial Precision |
| **Track III** | `long_dual` | 150 (`50 Long + 50 Dual + 50 Aux`) | 3 seeds (`Long`) | `D4` Long-Horizon, `D6b` Active Dual-Arm, `D3` Lift |
| **Track IV** | `visual_stress` | 108 (`4 stages × 3 tasks × 4 layouts × 9 conds`) | 3 seeds | `D5` Visual Robustness |
| **Total** | **RoboAtomic** | **718** | — | **D1–D6 (100% Weight)** |

All episodes in Tracks I and II use the standardized three-line hierarchical prompt:

```text
Global Task: <episode-level objective>
Sub Task: <current stage sub-goal>
Atom Task: <left|right> arm: <atomic manipulation instruction>
```

---

## 2. Six Capability Dimensions & Aggregation Weights

The overall **Weighted Total** (0–100) is the weighted average of `D1–D6`:

$$\text{Total} = 0.15\,\text{D1} + 0.20\,\text{D2} + 0.20\,\text{D3} + 0.15\,\text{D4} + 0.10\,\text{D5} + 0.20\,\text{D6}$$

When scoring multiple models together (`dojo-bench score --runs-root results/runs`), every dimension uses the **shared clean common denominator** across all evaluated policies (excluding only preparation-invalid scenes; policy runtime aborts count as `0.0`).

### D1 · Instruction Following (15%)

Computed over Track I-A (`verb_switch`, 140 settings) as the equal-weight mean of three physical exclusivity checks:

1. **Reach vs. Grasp Exclusivity**: Approaching the target with an open gripper under a `reach` verb must not trigger a grasp, while a `grasp` verb must achieve bilateral contact.
2. **Close vs. Grasp Exclusivity**: Closing the gripper in free space (`close`) must not touch or displace objects, contrasting against target-directed `grasp`.
3. **First-Contact Target Grounding**: Under multi-object tabletop scenes, the first physical contact made by the commanded arm must be with the language-specified target object rather than any distractor.

### D2 · 6-DoF Spatial Precision (20%)

Computed over Track II (`spatial`, 240 settings across 4 sub-categories, 3 difficulty levels `near / offset / offset_rotated`, and 8 layouts) using a continuous physics score $s \in [0, 1]$ per episode:

$$d_{3\text{D}} = \sqrt{\Delta x^2 + \Delta y^2 + \Delta z^2}, \qquad s_{\text{pos}} = \max\!\left(0,\; 1 - \frac{d_{3\text{D}}}{100\,\text{mm}}\right)$$

- **Place (`3.1`)**, **Orient (`3.3`)**, and **Insert (`3.4`)**:
  $$s_{\text{ori}} = \max\!\left(0,\; 1 - \frac{\theta_{\text{tilt}}}{45^\circ}\right) \cdot \max\!\left(0,\; 1 - \frac{\theta_{\text{yaw}}}{45^\circ}\right), \qquad s = 0.5\,s_{\text{pos}} + 0.5\,s_{\text{pos}}\,s_{\text{ori}}$$
- **Stop (`3.2`, open-gripper positioning)**: $s = s_{\text{pos}}$ (translation-only).
- Incomplete executions or aborts receive $s = 0$.

### D3 · Grasp & Object Stability (20%)

Equal-weight mean of four contact-verified stability sub-metrics across Tracks I and III:

1. **Empty-Hand Grasp & Lift**: Successful grasp initiation and vertical lift from rest (`long_dual` placement tasks + `verb_switch` grasp tasks).
2. **Terminal Grasp Hold**: Maintained bilateral finger contact at the end of the `verb_switch` grasp horizon.
3. **Continuous Bilateral Contact**: Unbroken bilateral contact throughout `contact_primitives` `lift` and `transport` windows.
4. **Stable Handover Placement**: Target settles upright and undisturbed after `contact_primitives` `release` detachment.

### D4 · Long-Horizon Chaining (15%)

Evaluated on 50 multi-stage tasks in Track III across **3 independent seeds** (`150` rollouts/policy). For each seed $k \in \{0, 1, 2\}$:

$$\text{D4}_k = 50 \cdot \text{FullChainSR}_k + 50 \cdot \text{MeanStageProgress}_k$$

Reported as the 3-seed `mean ± std`.

### D5 · Visual Robustness (10%)

Evaluated on Track IV (`visual_stress`, 108 settings per seed × 3 seeds = `324` rollouts/policy) across 3 high-baseline manipulation tasks, 4 layouts, and 4 zero-physics-drift perturbation stages:

| Stage | Perturbation Family | Variants |
| :---: | :--- | :--- |
| **Stage 1** | 2D Photometric Shift | `exposure_dark`, `exposure_overexposed`, `color_shift_cool` |
| **Stage 2** | 3D Tabletop Texture & Background | `table_checker_cloth`, `table_busy_plaid` |
| **Stage 3** | 3D Near Clutter / Distractors | `distractors_dense_near` |
| **Stage 4** | 3D Head-Camera Extrinsic Jitter | `camera_jitter_mild`, `camera_jitter_strong` |

For each seed and stage, we compute the **Joint Success Rate** $P(\text{clean} \land \text{perturbed})$, average equally across the 4 stages (**Macro Joint SR**), and report the 3-seed `mean ± std`. All 3D perturbations are verified with zero physics, contact, or joint-state drift (`extended/visual_v2.py`).

### D6 · Bimanual Coordination (20%)

Equal blend $\text{D6} = 0.5\,\text{D6a} + 0.5\,\text{D6b}$:

- **D6a · Passive Idle-Arm Isolation**: Over all 220 Track I single-arm episodes (`verb_switch` + `contact_primitives`), the non-commanded arm must stay within `≤ 25 mm` position drift, `≤ 10°` orientation drift, and `≤ 5 mm` gripper aperture change across every native step.
- **D6b · Active Dual-Arm Coordination**: Continuous physical coordination score (`0–100`) over 50 active dual-arm episodes spanning 5 bimanual paradigms (`Rendezvous` 16, `Sync Dual-Target` 8, `Asym Hold-Move` 8, `Asym Sequential` 10, `Block Handoff` 8), computed offline from synchronized trajectory logs by [`extended/dual_relaxed.py`](../extended/dual_relaxed.py). Guaranteed `0.00` for a stationary policy and `100.00` for an ideal trajectory (`python -m extended.dual_relaxed --self-test`).

---

## 3. Canonical Run Layout

Each policy run directory under `results/runs/<model>/` is completely self-contained and compact:

```text
results/runs/<model>/
├── run_meta.json                 # Model identifier, checkpoint tag, protocol metadata
├── core/results.json             # Track I: 140 verb_switch + 80 contact_primitives records
├── spatial/results.json          # Track II: 240 Full-Prompt 6-DoF spatial records
├── long_dual/
│   ├── results.json              # Track III: Seed 0 (Long + Dual + Aux)
│   ├── long_seed1.json           # Track III: Seed 1 Long-Horizon replication
│   ├── long_seed2.json           # Track III: Seed 2 Long-Horizon replication
│   └── dual_relaxed.json         # Track III: D6b relaxed physical dual-arm breakdown
└── visual_stress/
    └── seed{0,1,2}.json          # Track IV: 3-seed 4-stage visual stress logs
```
