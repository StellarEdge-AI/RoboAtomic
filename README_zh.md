<div align="center">

<h1>
  <img src="assets/roboatomic-logo.png" alt="RoboAtomic Logo" width="54" align="absmiddle" />
  &nbsp;RoboAtomic
</h1>

<p><strong>面向通用双臂操作策略的原子级六维纯物理评测基准</strong></p>

<p><a href="README.md">English</a> | 简体中文</p>

<p>
  <a href="https://auriga.stelledge.com/roboatomic/">项目主页</a> ·
  <a href="https://auriga.stelledge.com/roboatomic/#leaderboard">在线交互榜单</a> ·
  <a href="docs/INSTALL.md">仿真环境安装指南</a> ·
  <a href="dojo_bench/examples/POLICY_PROTOCOL.md">WebSocket 协议</a> ·
  <a href="docs/PROTOCOL.md">物理评分细则</a> ·
  <a href="CONTRIBUTING.md">提交指南</a>
</p>

<p>
  <a href="results/scorecard_17models.json"><img src="https://img.shields.io/badge/Suite-718%20Settings%20%7C%206%20Dims-1d3f72?style=flat-square" alt="RoboAtomic 718 Settings"/></a>
  <a href="#-评测轨道与六维评分体系"><img src="https://img.shields.io/badge/Physics-250%20Hz%20PhysX%20%7C%2025%20Hz%20Ctrl-0f766e?style=flat-square" alt="Physics Clock"/></a>
  <a href="#-官方-17-模型六维总榜"><img src="https://img.shields.io/badge/Evaluated-17%20Policies%20(9%20VLA%20%2B%208%20WAM)-2563eb?style=flat-square" alt="17 Policies"/></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-c98c32?style=flat-square" alt="MIT License"/></a>
</p>

<img src="assets/bench_statistics.png" alt="RoboAtomic 四轨道与六维能力映射及 718 样本构成" width="100%" />

<p><em>RoboAtomic 四轨道与六大能力维度（D1–D6）映射及 14 类子任务样本构成：每策略 718 个设置（17 个通用策略共 12,206+ 局审计轨迹）、250 Hz 双臂 PhysX 仿真与零 LLM 纯物理评分。</em></p>

</div>

---

## 📚 目录

- [简介与核心亮点](#-简介与核心亮点)
- [官方 17 模型六维总榜](#-官方-17-模型六维总榜)
- [60 秒纯 CPU 离线复现](#-60-秒纯-cpu-离线复现)
- [10 分钟接入外部策略](#-10-分钟接入外部策略)
- [评测轨道与六维评分体系](#-评测轨道与六维评分体系)
- [测试与完整性校验](#-测试与完整性校验)
- [引用与开源协议](#-引用与开源协议)

---

## ✨ 简介与核心亮点

**RoboAtomic** 在 Isaac Sim / RoboDojo 物理引擎（**250 Hz PhysX，25 Hz 控制频率**）中进行闭环评测，覆盖 **4 个评测轨道（Track I–IV）**、**718 个准备态验证设置 / 模型** 与 **6 大统一能力维度（D1–D6）**。全部评测指标直接由同步原生接触传感器、6-DoF 刚体位姿与关节遥测计算，**零 LLM 裁判、零参考模型配对依赖**。

- **统一六维能力体系（`D1–D6`）**：指令遵循（`D1`，15%）、6-DoF 空间精度（`D2`，20%）、抓取与物体稳定性（`D3`，20%）、长程阶段衔接（`D4`，15%）、视觉扰动鲁棒性（`D5`，10%）、双臂协调（`D6`，20% = `0.5·D6a + 0.5·D6b`）。
- **718 设置全覆盖**：Track I 核心原子能力（`verb_switch` 140 + `contact_primitives` 80 = `220`）+ Track II 全量三行提示空间精度（`240`）+ Track III 长程与主动双臂（`150`）+ Track IV 四阶段 3D/2D 视觉压力测试（`108`）。
- **多随机种子复测（3 Seeds）**：**D4 长程**（`50 × 3 = 150` 局/模型）与 **D5 视觉鲁棒性**（`108 × 3 = 324` 局/模型）均完成 3 种子复测并报告 `均值 ± 标准差`。
- **100% 统一三行 Full-Prompt 轨道 I & II**：Track I Core（`2,640/2,640` 零准备剔除）与 Track II 空间精度全部统一采用标准三行层次化指令（`Global Task` / `Sub Task` / `Atom Task`）。
- **1 秒单 CPU 离线完全复现**：全部 17 个模型（`Auriga-Atom` + 16 个外部 VLA/WAM 基线）的逐局 JSON 日志归档于 [`results/runs/`](results/runs/)，开箱即复算。

---

## 🏆 官方 17 模型六维总榜

> **离线 1 秒一键复算本表**：`dojo-bench score --runs-root results/runs --format markdown`

| 排名 | 模型 | 类型 | **加权总分** | D1 指令 (15%) | D2 空间 (20%) | D3 稳定 (20%) | D4 长程 (15%) | D5 视觉 (10%) | D6 双臂 (20%) | D6a 隔离 | D6b 协作 |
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

> *说明*：全部 17 个模型均在 `220/220` Track I 核心（零准备剔除）、`238/240` Track II Full-Prompt 空间精度、`3 × 50` Track III 长程、`50` 放松版主动双臂与 `3 × 108` Track IV 视觉压力测试的共同清洁分母上评分。

<details>
<summary><b>📊 展开查看 12 模型六维能力雷达与总榜可视化</b></summary>
<br/>
<img src="assets/overall_scorecard.png" alt="12 模型六维总榜与能力画像" width="100%" />
</details>

<details>
<summary><b>📷 展开查看四阶段 3D/2D 视觉压力测试与视角悬崖（D5）</b></summary>
<br/>
<img src="assets/visual_stress.png" alt="四阶段 3D/2D 视觉泛化对比" width="100%" />
</details>

---

## ⚡ 60 秒纯 CPU 离线复现

```bash
git clone https://github.com/StellarEdge-AI/RoboAtomic.git
cd RoboAtomic
pip install -e .

# 校验 718 设置清单
dojo-bench validate

# 一键复算 17 模型六维主榜（< 1s）
dojo-bench score --runs-root results/runs --format markdown

# 单模型独立计分（无需任何参考模型）
dojo-bench score results/runs/auriga_atom --mode independent --format table
```

---

## 🔌 10 分钟接入外部策略

仓库已内嵌自包含的仿真适配层（[`dojo_bench/sim_runtime/`](dojo_bench/sim_runtime/)）与 Track I 准备态固件，**不依赖任何私有内部代码**；仅需按 [`docs/INSTALL.md`](docs/INSTALL.md) 安装官方 **Isaac Sim 5.1 + RoboDojo 资产**，并提供符合 [`dojo_bench/examples/POLICY_PROTOCOL.md`](dojo_bench/examples/POLICY_PROTOCOL.md) 的 WebSocket 策略服务（附纯 CPU 参考服务端 [`dummy_policy_server.py`](dojo_bench/examples/dummy_policy_server.py)，完整 PR 清单见 [`CONTRIBUTING.md`](CONTRIBUTING.md)）：

```bash
# 1. 解压内置 Core 调度资产并做 10 秒连通性体检
dojo-bench fetch-assets --dest ./bench_assets
dojo-bench doctor --policy ws://127.0.0.1:19950 --schedules-dir ./bench_assets

# 2. 一键执行全量 4 轨道闭环评测（718 设置，自动产出 D6b dual_relaxed.json 与 D5 seed0.json）
DOJO_BENCH_PROMPT_MODE=full dojo-bench run \
  --policy ws://127.0.0.1:19950 --name my_policy --out ./runs/my_policy --gpus 0,1,2,3 --per-gpu 4

# 3. 可选：D4 长程与 D5 视觉鲁棒性 3 种子复测（seed 1 & 2）
for SEED in 1 2; do
  dojo-bench run --policy ws://127.0.0.1:19950 --name my_policy --out ./runs/my_policy --suite long_dual --seed "$SEED" --gpus 0,1,2,3 --per-gpu 4
  dojo-bench run --policy ws://127.0.0.1:19950 --name my_policy --out ./runs/my_policy --suite visual_stress --seed "$SEED" --gpus 0,1,2,3 --per-gpu 4
done

# 4. 与 12 个已发布基线在同一分母下联合计分（< 1s CPU）
dojo-bench score ./runs/my_policy --runs-root results/runs --format table
```

---

## 📐 评测轨道与六维评分体系

| 维度 | 权重 | 评测轨道与物理定义 |
| :--- | :---: | :--- |
| **D1 · 指令遵循** | 15% | Track I-A `verb_switch`（140）：接近/抓取区分、闭合/抓取区分、首次接触指定目标三项均值。 |
| **D2 · 空间精度** | 20% | Track II 空间精度（240，100% 三行 Full-Prompt）：`Place / Stop / Orient / Insert` 四类连续 3D + 姿态精度均值。 |
| **D3 · 抓取与物体稳定性** | 20% | 空手抓稳抬起、抓取末段保持、抬升/搬运持续双指接触、释放后稳定放置四项均值。 |
| **D4 · 长程阶段衔接** | 15% | Track III 50 个长程任务 × 3 种子：$0.5 \times \text{完整成功率} + 0.5 \times \text{逐例阶段进度}$。 |
| **D5 · 视觉扰动鲁棒性** | 10% | Track IV `visual_stress`（108 设置 × 3 种子）：光照/纹理/近距干扰物/头部相机外参抖动四阶段 **Macro Joint SR** 均值。 |
| **D6 · 双臂协调** | 20% | $0.5 \times \text{D6a} + 0.5 \times \text{D6b}$：非执行臂静默隔离（`≤ 25 mm` 漂移）与 50 例放松版主动双臂协作（5 大范式）等权平均。 |

> 完整物理评分细则与 JSON 日志结构见 [`docs/PROTOCOL.md`](docs/PROTOCOL.md)。

<details>
<summary><b>🖼️ 展开查看六大能力维度（D1–D6）闭环物理任务可视化总览</b></summary>
<br/>
<img src="assets/task_gallery.png" alt="RoboAtomic 六维闭环物理评测任务可视化总览（D1–D6）" width="100%" />
</details>

<details>
<summary><b>🏗️ 展开查看四轨道闭环评测框架流程图</b></summary>
<br/>
<img src="assets/bench_pipeline.png" alt="RoboAtomic 四轨道闭环物理评测框架总览" width="100%" />
</details>

---

## ✅ 测试与完整性校验

```bash
dojo-bench validate
dojo-bench score --runs-root results/runs --format markdown
python -m pytest -q dojo_bench/tests/
python -m unittest discover -s extended -p "test_*.py"
python -m extended.dual_relaxed --self-test
```

---

## 📝 引用与开源协议

如本基准对您的研究有帮助，欢迎引用 [`CITATION.bib`](CITATION.bib)：

```bibtex
@misc{aurigaatom2026,
  title  = {Auriga-Atom: Hierarchical Composition of Deliberative Planners and Action Models for Bimanual Manipulation},
  author = {StellarEdge AI Technical Team},
  year   = {2026}
}
```

本仓库代码、清单与离线日志基于 **MIT License**（[`LICENSE`](LICENSE)）发布。
