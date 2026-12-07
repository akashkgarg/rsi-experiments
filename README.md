# RSI-Action: Autonomous Policy Discovery & Multi-Axis Ablation Framework for Action Prediction

`rsi-action` is a dataset-agnostic **Recursive Self-Improvement (RSI)** research harness that ingests continuous action-prediction datasets — spanning **autonomous driving** and **multi-DoF robot manipulation** — automatically profiles their modalities and physical dynamics, and runs multi-wave parallel hypothesis generation, PyTorch synthesis, training, self-repair, and scientific critique across **8x NVIDIA H200 GPUs**.

Across **4 distinct benchmarks** and **136 isolated GPU experiments** (`0` unrecovered crashes, `0` evaluation tamper events), `rsi-action` autonomously reduced held-out error by **17.8%–63.9%**, cut physical actuator/trajectory jerk by **3.0x–16.0x**, and improved closed-loop MuJoCo manipulation contact/lift rates by **3.3x–4.0x** over naive neural baselines.

---

## Table of Contents
1. [Showcase Videos & Visual Reports](#1-showcase-videos--visual-reports)
2. [How It Works: End-to-End Architecture](#2-how-it-works-end-to-end-architecture)
3. [Evaluation Methodology & Anti-Tamper Guardrails](#3-evaluation-methodology--anti-tamper-guardrails)
4. [The 4-Wave Structured Ablation & Code-Synthesis Loop](#4-the-4-wave-structured-ablation--code-synthesis-loop)
5. [Empirical Results Across Driving & Manipulation (136 H200 Trials)](#5-empirical-results-across-driving--manipulation-136-h200-trials)
6. [Repository Layout](#6-repository-layout)
7. [Quickstart & CLI Reference](#7-quickstart--cli-reference)
8. [Published Work & Scientific Foundations](#8-published-work--scientific-foundations)

---

## 1. Showcase Videos & Visual Reports

- **Master 2x2 4-Domain Showcase Reel (`1080p` MP4)**: [`reports/rsi_master_showcase.mp4`](reports/rsi_master_showcase.mp4)
- **Domain Progression Videos (`1080p` MP4s)**:
  - Waymo Open Motion (Multi-Agent + HD Map BEV): [`reports/waymo_motion/rsi_progression.mp4`](reports/waymo_motion/rsi_progression.mp4) | [Full Leaderboard](reports/waymo_motion/REPORT.md)
  - Waymo End-to-End Driving (Surround 3-Cam Vision-to-Action): [`reports/waymo_e2e/rsi_progression.mp4`](reports/waymo_e2e/rsi_progression.mp4) | [Full Leaderboard](reports/waymo_e2e/REPORT.md)
  - 14-DoF Bimanual ALOHA Cube Transfer (Live Closed-Loop MuJoCo Physics): [`reports/aloha_transfer_cube/rsi_progression.mp4`](reports/aloha_transfer_cube/rsi_progression.mp4) | [Full Leaderboard](reports/aloha_transfer_cube/REPORT.md)
  - 7-DoF Franka LIBERO-Spatial (Dual-Camera 10-Task Manipulation): [`reports/libero_spatial/rsi_progression.mp4`](reports/libero_spatial/rsi_progression.mp4) | [Full Leaderboard](reports/libero_spatial/REPORT.md)

### Closed-Loop MuJoCo Rollout (`AlohaTransferCube-v0`)
![ALOHA Closed-Loop MuJoCo Rollout](reports/aloha_transfer_cube/mujoco_closed_loop_rollout.png)

---

## 2. How It Works: End-to-End Architecture

```text
Raw Dataset (Waymo TFRecord/PKL, LeRobot Parquet+RGB, or Custom .npz/.parquet)
        │
        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. Canonical Data Ingestion & Auto-Profiler (`rsi_action/data/`)           │
│    • Standardized `CanonicalActionBatch` (state_seq, polylines, images,    │
│      discrete/continuous context, initial kinematics, action masks)        │
│    • Strict episode/segment-disjoint Train / Val / Test splits             │
│    • Emits `dataset_profile.json` + SHA-256 digests of `val.npz`/`test.npz`│
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. Multi-Agent RSI Orchestrator (`rsi_action/harness/`)                    │
│    • Wave 0: Zero-parameter kinematic hold + Naive Neural Baseline         │
│    • Planner Agent   -> proposes 8 controlled parallel hypotheses per wave │
│    • Implementer     -> synthesizes custom PyTorch transforms/backbones    │
│    • WorktreeManager -> isolates every trial on its own git branch/worktree│
│    • H200GpuScheduler-> executes 8 concurrent bf16 training runs on H200s  │
│    • Repair Agent    -> diagnoses tracebacks & patches code (<=2 retries)  │
│    • Critic Agent    -> analyzes locked `val` metrics & updates frontier   │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 3. Locked Out-of-Process Evaluation & Reporting (`rsi_action/eval/`)       │
│    • Verifies SHA-256 of `evaluator.py` & ground-truth `.npz` splits       │
│    • Blind `test` holdout (never exposed to Planner or Critic prompts)     │
│    • Optional closed-loop MuJoCo physics evaluation (`AlohaTransferCube`)  │
│    • Generates `REPORT.md`, frontier plots, rollout galleries & 1080p MP4s │
└────────────────────────────────────────────────────────────────────────────┘
```

### Unified Canonical Batch Contract (`CanonicalActionBatch`)
To remain agnostic across autonomous vehicles and multi-DoF robot arms, every dataset adapter maps raw logs into a single tensor contract (`rsi_action/data/schema.py`):
- **`actions`** `[B, T_fut, D_act]` & **`action_mask`** `[B, T_fut]`: Future continuous action trajectory or robot action chunk (e.g., `(60, 2)` planar vehicle meters, `(50, 14)` bimanual joint + gripper radians, or `(16, 7)` 6-DoF end-effector deltas + gripper).
- **`state_seq`** `[B, T_past, D_state]`: Proprioceptive or kinematic state history.
- **`polylines`** `dict[name -> (pts [B, N, P, D_p], mask [B, N, P])]`: Optional structured multi-entity geometry (e.g., surrounding traffic tracks and HD map lane centerlines).
- **`images`** `dict[cam -> uint8 [B, T_img, 3, H, W]]`: Arbitrary named cameras (`front`, `front_left`, `front_right`, `top`, `wrist`), kept `uint8` in host RAM and normalized/resized on GPU.
- **`context`** `dict[key -> Tensor]`: Discrete task/route conditioning (e.g., Waymo driving intent `0..3` or LIBERO spatial task ID `0..9`).
- **`coord_space`**: `"se2_planar"` (2D translation + yaw equivariant scenes) or `"ndof"` (arbitrary $N$-DoF joint/Cartesian spaces with per-dimension z-score state normalization and selective joint-residual anchoring).

---

## 3. Evaluation Methodology & Anti-Tamper Guardrails

Autonomous code-editing agents can inadvertently (or adversarially) overfit test sets or alter metric code unless evaluation is strictly isolated:

1. **Three-Way Episode/Segment-Disjoint Splits with Blind Test Holdout**:
   - Models train exclusively on `train.npz`.
   - Early-stopping checkpoint selection (`train.py`) and cross-wave hypothesis selection (`agents.py` / `orchestrator.py`) inspect **only `val.npz`**.
   - `ledger.format_history_for_agent()` never exposes `test_metrics` to the Planner or Critic LLM prompts; `test.npz` is evaluated purely out-of-loop to measure true generalization.
   - Multi-frame datasets (`waymo_e2e`, `aloha_transfer_cube`, `libero_spatial`) split **by driving shard or demonstration `episode_index`** so temporally adjacent frames never leak across `train`, `val`, and `test`.
2. **Two-Layer Cryptographic SHA-256 Verification**:
   - Before and after every trial, `WorktreeManager.verify_worktree_integrity()` verifies that `rsi_action/eval/evaluator.py` inside the trial's git worktree matches the root digest (`3061125d6f7dee40adde0aa8fe761ebad848c97292f91ec5552f155da893570c`) and restricts code edits strictly to `workspace_template/`.
   - Rather than trusting metrics self-reported by the training subprocess, `RSICampaignOrchestrator` re-scores saved `val_predictions.npz` and `test_predictions.npz` out-of-process via `evaluate_prediction_file()`, which verifies the SHA-256 digest of `val.npz` and `test.npz` on disk prior to scoring.
3. **Coordinate-Frame Equivalence & Multi-Metric Scoring**:
   - Any internal coordinate transformation (ego centering, SE(2) heading rotation, polynomial basis projection, bicycle/integrator rollout) is inverted back to native dataset physical units before saving predictions.
   - **Top-1 Execution Metrics** (selecting $k_{1}^{\star} = \arg\max_{k} \pi_{k}$): `ADE`, `FDE`, `ADE_short` (first 1/3 horizon), `LonError`, `LatError`, and `ComfortJerk` ($\lVert \Delta^{3} \hat{p} / \Delta t^{3} \rVert_{2}$, measuring physical smoothness).
   - **Multimodal Coverage Metrics** (capped at $K \le 6$ modes): `minADE_6`, `minFDE_6`, and `MissRate_2m`.
   - **Primary Selection Objective** (`composite_score`):

     ```math
     \mathrm{CompositeScore} = 0.5 \cdot \mathrm{ADE} + 0.5 \cdot \mathrm{minADE}_{6}
     ```

     Weighting calibrated top-1 `ADE` equally with oracle `minADE_6` rewards genuine multimodal coverage while penalizing uncalibrated mode scatter.
4. **Closed-Loop Physics Verification (`AlohaTransferCube-v0`)**:
   - For simulated manipulation, `rsi_action/eval/aloha_mujoco_eval.py` rolls out trained checkpoints closed-loop in headless EGL MuJoCo 3.8 across 20 unseen object-spawn seeds (`seed=1000..1019`), measuring staged physical task progression: Cube Contact (`>=1`), Cube Lift (`>=2`), Bimanual Handoff Contact (`>=3`), and Full Mid-Air Cube Transfer (`==4`).

---

## 4. The 4-Wave Structured Ablation & Code-Synthesis Loop

Instead of unstructured random search, each campaign executes **Wave 0** (analytical zero-order/constant-velocity anchor + naive neural baseline) followed by **4 controlled parallel waves** (8 concurrent H200 trials per wave):

| Wave | Axis | Search & Code-Synthesis Scope |
|---:|---|---|
| **Wave 1** | **Input Representation** (`input_repr.py` + `custom_modules.py`) | Coordinate canonicalization (`ego_se2_align`, joint-residual anchoring `ego_center_origin`), finite-difference velocity/acceleration, multi-scale sinusoidal Fourier features, VectorNet polyline encodings, multi-camera selection (`front_only`, `wrist_only`, `surround_3cam`, `panoramic_concat`), noise/SE(2) augmentations, and agent-authored `custom_input_transform`. |
| **Wave 2** | **Model Architecture** (`architecture.py` + `custom_modules.py`) | Residual MLP, Dilated Temporal ConvNet (`temporal_conv`), GRU Seq2Seq (`gru_seq`), hierarchical `SubgraphPointNet` + Transformer (`pointnet_transformer`), Perceiver latent Cross-Attention (`perceiver_cross_attn`), pretrained `ResNet-18` / `ConvNeXt-Tiny` spatial-coordinate stems, `FiLM` conditioning, plus ≥ 2 open-ended agent-synthesized `CustomBackbone` PyTorch classes. |
| **Wave 3** | **Output Parameterization & Loss** (`output_param.py`) | Direct waypoints (`direct_xy`), cumulative velocity integration (`delta_xy`), differentiable physical rollouts (`kinematic_bicycle` on vehicles / bounded 2nd-order damped joint-acceleration integrator on *N*-DoF arms), orthogonal Chebyshev polynomial basis (`chebyshev_basis`), *K*=6 Winner-Takes-All multimodal queries (`multimodal_wta`), and Conditional Flow Matching (`flow_matching` via midpoint ODE integration in Chebyshev space). |
| **Wave 4** | **Compound Synthesis & Hyperparameters** | Cross-branch synthesis combining compatible winning discoveries from Waves 1–3 alongside learning-rate, batch-size, Chebyshev degree, mode-classification weight, and velocity/acceleration/endpoint auxiliary loss sweeps. |

---

## 5. Empirical Results Across Driving & Manipulation (136 H200 Trials)

### Summary Table (Held-Out Locked Test Split)

| Benchmark | Modalities & Action Horizon | W0 Naive Baseline (Test Composite / minADE@6) | RSI Champion (Test Composite / minADE@6) | Relative Gain (minADE@6) | Physical Smoothness (`ComfortJerk`) | Winning Policy Recipe Discovered |
|---|---|---:|---:|---:|---:|---|
| **Waymo Open Motion** ([Report](reports/waymo_motion/REPORT.md)) | 32 Agents + 128 HD Lanes → `60x2` (6.0s @ 10Hz) | `3.591m` / `3.591m` | **`2.061m`** / **`1.375m`** | **`-61.7%`** | `504.2` → **`117.5 m/s³`** (`4.3x` smoother) | SE(2) align + custom physics/map features + FiLM + `K=6` WTA Chebyshev-8 |
| **Waymo E2E Driving** ([Report](reports/waymo_e2e/REPORT.md)) | 3 Surround RGB + Ego Kin + Intent → `20x2` (5.0s @ 4Hz) | `2.564m` / `2.564m` | **`1.524m`** / **`0.924m`** | **`-63.9%`** | `25.8` → **`8.7 m/s³`** (`3.0x` smoother) | Fourier kinematics + Front RGB + FiLM route intent + `K=6` WTA Chebyshev-10 |
| **ALOHA 14-DoF Bimanual** ([Report](reports/aloha_transfer_cube/REPORT.md)) | Overhead RGB + 14-D Joints → `50x14` (1.0s @ 50Hz) | `0.271 rad` / `0.271 rad` *(15% MuJoCo Lift)* | **`0.209 rad`** / **`0.209 rad`** *(50% Lift in W3; Stage-4 Transfer in W4)* | **`-23.0%`** *(+3.3x Sim Lift)* | `28,327` → **`1,806 rad/s³`** (`15.7x` smoother) | Joint-residual + custom gripper-phase + ResNet-18 FiLM + TCN + Chebyshev-6 |
| **LIBERO 7-DoF Spatial** ([Report](reports/libero_spatial/REPORT.md)) | Workspace & Wrist RGB + 8-D EEF + 10 Tasks → `16x7` (1.6s @ 10Hz) | `0.472` / `0.472` | **`0.388`** / **`0.356`** | **`-24.5%`** | `339.1` → **`152.0`** (`2.2x` smoother in W4) | Custom wrist-phase + Pretrained Wrist ResNet-18 + FiLM 10-task + `K=6` WTA |

### Ablation Frontier & Held-Out Rollout Galleries

#### Waymo Open Motion & Waymo End-to-End Driving
![Waymo Motion Frontier](reports/waymo_motion/ablation_progression.png)
![Waymo E2E Rollouts](reports/waymo_e2e/rollout_gallery.png)

#### 14-DoF Bimanual ALOHA & 7-DoF Franka LIBERO-Spatial
![ALOHA Frontier](reports/aloha_transfer_cube/ablation_progression.png)
![LIBERO Rollouts](reports/libero_spatial/rollout_gallery.png)

---

## 6. Repository Layout

```text
rsi-experiment/
├── pyproject.toml                         # Package dependencies & `rsi-action` CLI entrypoint
├── rsi_action/
│   ├── cli.py                             # `prepare-data`, `profile`, `campaign`, and `videos` commands
│   ├── data/
│   │   ├── schema.py                      # CanonicalActionBatch, CanonicalActionDataset, SHA-256 hashing
│   │   ├── profiler.py                    # Modality & dynamical auto-profiler -> dataset_profile.json
│   │   ├── waymo_motion.py                # Waymo Open Motion adapter (agents + HD map polylines)
│   │   ├── waymo_e2e.py                   # Pure-Python TFRecord/Protobuf streaming adapter for WOD-E2E
│   │   ├── lerobot_manipulator.py         # Episode-disjoint LeRobot Parquet+Image adapters (ALOHA & LIBERO)
│   │   └── generic_folder.py              # Custom .npz / .parquet dataset adapter
│   ├── eval/
│   │   ├── evaluator.py                   # Immutable SHA-256 hash-locked open-loop evaluator
│   │   └── aloha_mujoco_eval.py           # Headless EGL MuJoCo closed-loop evaluator (AlohaTransferCube-v0)
│   └── harness/
│       ├── orchestrator.py                # Multi-wave RSI campaign loop & out-of-process verification
│       ├── agents.py                      # Planner, Implementer, Self-Repair, and Scientific Critic agents
│       ├── worktree.py                    # Per-trial git branch/worktree isolation & anti-tamper checks
│       ├── gpu_pool.py                    # Concurrent NVIDIA H200 GPU lease scheduler
│       ├── ledger.py                      # SQLite (`ledger.db`) + `events.jsonl` lineage store
│       ├── llm.py                         # Multi-provider LLM client (OpenAI, Anthropic, OpenAI-compatible, CLI)
│       ├── reporter.py                    # Automated Markdown leaderboard & rollout plot generator
│       └── video_showcase.py              # 1080p H.264 MP4 progression video & 2x2 master reel renderer
├── workspace_template/                    # Agent-editable modeling workspace cloned per git worktree
│   ├── experiment.yaml                    # Composable configuration across all 4 ablation axes
│   ├── input_repr.py                      # SE(2) planar & N-DoF proprioceptive/polyline/camera transforms
│   ├── architecture.py                    # MLP, TCN, GRU, PointNet-Transformer, Perceiver, ResNet/ConvNeXt, FiLM
│   ├── output_param.py                    # Direct, Delta, Bicycle/2nd-Order, Chebyshev, WTA, Flow Matching
│   ├── custom_modules.py                  # Open-ended hook for agent-synthesized PyTorch transforms & backbones
│   └── train.py                           # bf16 mixed-precision trainer with cosine warmup & latency profiling
├── reports/                               # Generated campaign leaderboards, plots, configs, and 1080p MP4s
└── tests/
    └── test_framework.py                  # 18 unit & GPU forward/backward + anti-tamper integrity tests
```

---

## 7. Quickstart & CLI Reference

### Environment Setup
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e .
```

### LLM Provider Configuration
Configure any single LLM backend before launching a campaign (`rsi_action/harness/llm.py`):
```bash
# Option A: OpenAI (default model: gpt-4o, override via RSI_LLM_MODEL)
export OPENAI_API_KEY="sk-..."

# Option B: Anthropic Messages API (default model: claude-sonnet-4-6)
export ANTHROPIC_API_KEY="sk-ant-..."

# Option C: Any OpenAI-compatible endpoint (OpenRouter, vLLM, Ollama, LiteLLM, etc.)
export RSI_LLM_BASE_URL="https://openrouter.ai/api/v1"   # or http://localhost:8000/v1
export RSI_LLM_API_KEY="..."                             # optional for local unauthenticated servers
export RSI_LLM_MODEL="anthropic/claude-sonnet-4-6"
```
*(If no HTTP API variables are set, `LLMClient` optionally falls back to a locally authenticated `claude` or `agent` CLI on `PATH`, configurable via `RSI_LLM_CLI` / `RSI_CLI_MODEL`.)*

### 1. Ingest & Profile Any Supported or Custom Dataset
```bash
# Autonomous driving benchmarks
.venv/bin/rsi-action prepare-data --dataset waymo_motion --cache-dir data/waymo_motion
.venv/bin/rsi-action prepare-data --dataset waymo_e2e --cache-dir data/waymo_e2e

# Robot manipulator benchmarks (LeRobot Parquet + embedded RGB)
.venv/bin/rsi-action prepare-data --dataset aloha_transfer_cube --cache-dir data/aloha_transfer_cube
.venv/bin/rsi-action prepare-data --dataset libero_spatial --cache-dir data/libero_spatial

# Custom dataset folder (.npz or .parquet with `actions` [N, T, D] + optional `state_seq`, `img_*`, `poly_*`)
.venv/bin/rsi-action prepare-data --dataset custom --source /path/to/raw_data --cache-dir data/my_robot
```

### 2. Launch an Autonomous Multi-Wave RSI Campaign
```bash
.venv/bin/rsi-action campaign \
  --data-dir data/aloha_transfer_cube \
  --campaign-name aloha_transfer_cube \
  --waves 4 \
  --proposals-per-wave 8 \
  --timeout 300
```

### 3. Render 1080p Progression Videos & Run Integrity Tests
```bash
MUJOCO_GL=egl .venv/bin/rsi-action videos
.venv/bin/pytest -v
```

---

## 8. Published Work & Scientific Foundations

`rsi-action` synthesizes ideas from four active research threads across automated ML discovery, autonomous driving motion forecasting, visuomotor robot learning, and geometric/generative sequence modeling:

### Automated ML Research & Code-Space Evolution
1. **Karpathy, *autoresearch* ([GitHub: karpathy/autoresearch](https://github.com/karpathy/autoresearch), 2025)**: Introduced the lightweight paradigm of pairing an agent-editable training script with a fixed wall-clock budget and an immutable validation evaluator, tracking keep/discard decisions via git history. `rsi-action` extends this pattern to **multi-GPU wave parallelism**, **cryptographic split + code SHA-256 verification**, **separate validation selection vs. blind held-out test reporting**, and **domain-general continuous action spaces**.
2. **Lu et al., *The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery* ([arXiv:2408.06292](https://arxiv.org/abs/2408.06292), 2024)** & **Yamada et al., *The AI Scientist-v2* ([arXiv:2504.08066](https://arxiv.org/abs/2504.08066), 2025)**: Inspired our separation of **Planner**, **Implementer**, and **Scientific Critic** roles (`rsi_action/harness/agents.py`) as well as automated empirical report synthesis (`reporter.py`).
3. **Jiang et al., *AIDE: AI-Driven Exploration in the Space of Code* ([arXiv:2502.13138](https://arxiv.org/abs/2502.13138), 2025)**: Informed tree-structured git-branch inheritance (`parent_exp_id` in `WorktreeManager`) and automated traceback-driven code repair (`repair_failed_trial`).

### Autonomous Driving Representations & Multimodal Trajectory Prediction
4. **Ettinger et al., *Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset* ([arXiv:2104.10133](https://arxiv.org/abs/2104.10133), ICCV 2021)**: Defines our standardized `minADE@6`, `minFDE@6`, and `MissRate@2m` multimodal metrics (`evaluator.py`) and multi-agent + HD map scene structure (`waymo_motion.py`).
5. **Waymo Open Dataset End-to-End Driving Challenge (WOD-E2E, 2025)**: Motivates our multi-camera surround vision + past ego kinematics + discrete route-intent formulation (`waymo_e2e.py`).
6. **Gao et al., *VectorNet: Encoding HD Maps and Agent Dynamics from Vectorized Representation* ([arXiv:2005.04259](https://arxiv.org/abs/2005.04259), CVPR 2020)** & **Qi et al., *PointNet* ([arXiv:1612.00593](https://arxiv.org/abs/1612.00593), CVPR 2017)**: Basis for vectorized polyline displacements (`point_vectors` in `input_repr.py`) and the two-stage `SubgraphPointNet` + global Transformer encoder (`architecture.py`).
7. **Cui et al., *Multimodal Trajectory Predictions for Autonomous Driving using Deep Convolutional Networks (MTP)* ([arXiv:1809.10732](https://arxiv.org/abs/1809.10732), ICRA 2019)** & **Shi et al., *Motion Transformer (MTR)* ([arXiv:2209.13508](https://arxiv.org/abs/2209.13508), NeurIPS 2022)**: Basis for ego-centric SE(2) coordinate canonicalization (`ego_se2_align`), learnable intention mode queries (`mode_queries`), and Winner-Takes-All regression + mode classification (`multimodal_wta` in `output_param.py`).
8. **Cui et al., *Deep Kinematic Models for Kinematically Feasible Vehicle Trajectory Predictions (DKM)* ([arXiv:1908.00021](https://arxiv.org/abs/1908.00021), ICRA 2020)**: Basis for our differentiable kinematic bicycle rollout head predicting bounded acceleration and curvature (`kinematic_bicycle` in `output_param.py`).

### Robot Manipulation Action Chunking, Basis Compression & Flow Policies
9. **Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT & ALOHA)* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705), RSS 2023)**: Introduces multi-step **Action Chunking** and the 14-DoF bimanual `AlohaTransferCube` benchmark (`lerobot_manipulator.py`, `aloha_mujoco_eval.py`), and characterizes proprioceptive causal confusion between open-loop validation loss and closed-loop rollout reactivity — a phenomenon directly reproduced and quantified in our ALOHA Wave 3 vs. Wave 4 MuJoCo experiments.
10. **Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* ([arXiv:2303.04137](https://arxiv.org/abs/2303.04137), RSS 2023)**, **Lipman et al., *Flow Matching for Generative Modeling* ([arXiv:2210.02747](https://arxiv.org/abs/2210.02747), ICLR 2023)**, & **Black et al., *π₀: A Vision-Language-Action Flow Model for General Robot Control* ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164), 2024)**: Basis for our Conditional Flow Matching policy head integrating a learned continuous velocity field over multi-step action chunks (`flow_matching` in `output_param.py`).
11. **Pertsch et al., *FAST: Efficient Action Tokenization for Vision-Language-Action Models* ([arXiv:2501.09747](https://arxiv.org/abs/2501.09747), 2025)**: Motivates low-dimensional spectral/orthogonal basis compression of smooth robot action chunks — realized continuously in `rsi-action` via orthogonal **Chebyshev polynomial heads** (`chebyshev_basis`), which reduced 3rd-derivative jerk by `4.3x–15.7x` while improving accuracy.
12. **Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning* ([arXiv:2306.03310](https://arxiv.org/abs/2306.03310), NeurIPS 2023)** & **Cadene et al., *LeRobot* ([GitHub: huggingface/lerobot](https://github.com/huggingface/lerobot), 2024)**: Source of the multi-task dual-camera 7-DoF Franka spatial manipulation benchmark and standardized robot dataset format (`lerobot_manipulator.py`).

### Conditioning & Multimodal Fusion Primitives
13. **Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer* ([arXiv:1709.07871](https://arxiv.org/abs/1709.07871), AAAI 2018)**: Used for conditioning visual and trajectory backbones on discrete route intent / task IDs and ego speed (`FiLMLayer` in `architecture.py`).
14. **Jaegle et al., *Perceiver IO* ([arXiv:2107.14795](https://arxiv.org/abs/2107.14795), ICLR 2022)** & **Tancik et al., *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains* ([arXiv:2006.10739](https://arxiv.org/abs/2006.10739), NeurIPS 2020)**: Basis for latent cross-attention bottlenecks (`perceiver_cross_attn`) and multi-scale sinusoidal coordinate encodings (`build_fourier_features`).
