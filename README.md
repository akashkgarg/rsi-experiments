# RSI-Action: Automated experiments for action prediction

`rsi-action` takes aligned observations and future trajectories or robot commands, trains several PyTorch models, and selects one by validation score. A campaign produces a checkpoint, configuration, and evaluation report for that dataset. The driving benchmarks predict trajectories; only the ALOHA manipulation benchmark also tests the policy in closed-loop simulation.

Across four benchmarks, the validation-selected models had **17.8%–42.6% lower held-out composite prediction error** than their respective Wave 0 neural baselines (5-seed reruns: **14.1%–42.3%**). On ALOHA, the selected model lifted the cube in **14 of 20** simulator trials versus **3 of 20** for the baseline, and completed **3 of 20** full transfers versus **1 of 20**. See the [per-benchmark results](#5-benchmark-results) and [follow-up experiments](reports/next_steps/REPORT.md) for the distinction between prediction error and task success.

### Try it: prepare and profile one dataset
From a checkout with `uv` installed, run:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e .
.venv/bin/rsi-action prepare-data --dataset aloha_transfer_cube --cache-dir data/aloha_transfer_cube
```

This downloads the demonstrations and writes `data/aloha_transfer_cube/dataset_profile.json`. No LLM credentials are needed until you [launch a campaign](#7-quickstart--cli-reference). To inspect a completed run without installing anything, open the [ALOHA report](reports/aloha_transfer_cube/REPORT.md).

---

## Table of Contents
1. [Showcase Videos & Visual Reports](#1-showcase-videos--visual-reports)
2. [How It Works: End-to-End Architecture](#2-how-it-works-end-to-end-architecture)
3. [Evaluation Methodology & Anti-Tamper Guardrails](#3-evaluation-methodology--anti-tamper-guardrails)
4. [The 4-Wave Structured Ablation & Code-Synthesis Loop](#4-the-4-wave-structured-ablation--code-synthesis-loop)
5. [Benchmark Results](#5-benchmark-results)
6. [Repository Layout](#6-repository-layout)
7. [Quickstart & CLI Reference](#7-quickstart--cli-reference)
8. [Published Work & Scientific Foundations](#8-published-work--scientific-foundations)
9. [Next Steps & Roadmap](#9-next-steps--roadmap)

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
│    • Train / val / test splits (grouping depends on the dataset adapter)  │
│    • Emits `dataset_profile.json` + SHA-256 digests of `val.npz`/`test.npz`│
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. Multi-Agent RSI Orchestrator (`rsi_action/harness/`)                    │
│    • Wave 0: Zero-parameter kinematic hold + Naive Neural Baseline         │
│    • Planner Agent   -> proposes experiments for the next wave            │
│    • Implementer     -> synthesizes custom PyTorch transforms/backbones    │
│    • WorktreeManager -> isolates every trial on its own git branch/worktree│
│    • GPU scheduler   -> runs trials in parallel on available devices       │
│    • Repair Agent    -> diagnoses tracebacks & patches code (<=2 retries)  │
│    • Critic Agent    -> analyzes locked `val` metrics & updates frontier   │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 3. Locked Out-of-Process Evaluation & Reporting (`rsi_action/eval/`)       │
│    • Verifies SHA-256 of `evaluator.py` & ground-truth `.npz` splits       │
│    • Test metrics reported separately from validation-based selection     │
│    • Optional closed-loop MuJoCo physics evaluation (`AlohaTransferCube`)  │
│    • Generates `REPORT.md`, frontier plots and prediction galleries       │
└────────────────────────────────────────────────────────────────────────────┘
```

### Unified Canonical Batch Contract (`CanonicalActionBatch`)
To remain agnostic across autonomous vehicles and multi-DoF robot arms, every dataset adapter maps raw logs into a single tensor contract (`rsi_action/data/schema.py`):
- **`actions`** `[B, T_fut, D_act]` & **`action_mask`** `[B, T_fut]`: Future trajectory or command sequence (e.g., `(60, 2)` vehicle positions in meters, `(50, 14)` arm joint targets in radians plus normalized gripper commands, or `(16, 7)` end-effector deltas plus a gripper command).
- **`state_seq`** `[B, T_past, D_state]`: Proprioceptive or kinematic state history.
- **`polylines`** `dict[name -> (pts [B, N, P, D_p], mask [B, N, P])]`: Optional structured multi-entity geometry (e.g., surrounding traffic tracks and HD map lane centerlines).
- **`images`** `dict[cam -> uint8 [B, T_img, 3, H, W]]`: Arbitrary named cameras (`front`, `front_left`, `front_right`, `top`, `wrist`), kept `uint8` in host RAM and normalized/resized on GPU.
- **`context`** `dict[key -> Tensor]`: Discrete task/route conditioning (e.g., Waymo driving intent `0..3` or LIBERO spatial task ID `0..9`).
- **Dataset metadata** (separate from the batch): `coord_space` selects `se2_planar` for planar trajectories or `ndof` for fixed-width joint/Cartesian commands. The robot adapters supply state normalization and command anchors appropriate to each dataset.

---

## 3. Evaluation Methodology & Anti-Tamper Guardrails

**Selection and reporting.** Models fit `train.npz`. The trainer selects checkpoints and the harness ranks experiments by validation composite score. The trainer also reads and scores the available test split for each trial; test metrics are reported, not used to select the winner or passed to the planner or critic. SHA-256 checks verify the worktree evaluator and split files, and the orchestrator re-scores saved predictions outside the training process. These are integrity checks, not access controls.

**What is held out?** ALOHA and LIBERO split by demonstration episode; Waymo E2E uses separate shards. Waymo Motion shuffles preprocessed samples, and the generic raw importer shuffles rows. For custom logs with overlapping windows, split by session or episode *before* windowing and supply a pre-split canonical cache.

**What is scored?** Top-1 average displacement error (`ADE`) is the mean distance from the recorded target for the model's highest-ranked prediction. Oracle `minADE_6` takes the closest of up to six predictions *after seeing the target*; it measures coverage, not the action a controller would choose. The selection score is their average: `composite_score = (ADE + minADE_6) / 2`. For a single prediction all three are equal. `ComfortJerk` measures third differences of the top-1 predicted sequence divided by the cubed timestep, not measured actuator motion. See the [evaluator](rsi_action/eval/evaluator.py) for endpoint and other secondary metrics.

---

## 4. The 4-Wave Structured Ablation & Code-Synthesis Loop

The four reported campaigns each evaluated an analytical baseline, a Wave 0 neural baseline, and eight proposals in each of four waves: **132 neural training runs plus four analytical baselines** in total. The runs used eight H200 GPUs. The CLI defaults to four waves and six proposals per wave; concurrency depends on available GPUs.

| Wave | Axis | Search & Code-Synthesis Scope |
|---:|---|---|
| **Wave 1** | **Input Representation** (`input_repr.py` + `custom_modules.py`) | Coordinate canonicalization (`ego_se2_align`, joint-residual anchoring `ego_center_origin`), finite-difference velocity/acceleration, multi-scale sinusoidal Fourier features, VectorNet polyline encodings, multi-camera selection (`front_only`, `wrist_only`, `surround_3cam`, `panoramic_concat`), noise/SE(2) augmentations, and agent-authored `custom_input_transform`. |
| **Wave 2** | **Model Architecture** (`architecture.py` + `custom_modules.py`) | Residual MLP, Dilated Temporal ConvNet (`temporal_conv`), GRU Seq2Seq (`gru_seq`), hierarchical `SubgraphPointNet` + Transformer (`pointnet_transformer`), Perceiver latent Cross-Attention (`perceiver_cross_attn`), pretrained `ResNet-18` / `ConvNeXt-Tiny` spatial-coordinate stems, `FiLM` conditioning, plus ≥ 2 open-ended agent-synthesized `CustomBackbone` PyTorch classes. |
| **Wave 3** | **Output Parameterization & Loss** (`output_param.py`) | Direct waypoints (`direct_xy`), cumulative velocity integration (`delta_xy`), differentiable physical rollouts (`kinematic_bicycle` on vehicles / bounded 2nd-order damped joint-acceleration integrator on *N*-DoF arms), orthogonal Chebyshev polynomial basis (`chebyshev_basis`), *K*=6 Winner-Takes-All multimodal queries (`multimodal_wta`), and Conditional Flow Matching (`flow_matching` via midpoint ODE integration in Chebyshev space). |
| **Wave 4** | **Compound Synthesis & Hyperparameters** | Cross-branch synthesis combining compatible winning discoveries from Waves 1–3 alongside learning-rate, batch-size, Chebyshev degree, mode-classification weight, and velocity/acceleration/endpoint auxiliary loss sweeps. |

---

## 5. Benchmark Results

### Open-loop prediction: held-out test split

Each row compares the Wave 0 neural baseline with the **same validation-selected model** across all columns. Arrows mean baseline → selected; percentages are error reductions relative to that baseline. The links give exact values in `neural_baseline.test_metrics` and `champion.test_metrics`.

| Benchmark | Composite error | Composite reduction | Top-1 ADE reduction | Oracle minADE@6 reduction | Predicted-sequence `ComfortJerk` |
|---|---:|---:|---:|---:|---:|
| [Waymo Motion](reports/waymo_motion/summary.json) | 3.591 → 2.061 | 42.6% | 23.5% | 61.7% | 504.2 → 117.5 |
| [Waymo E2E](reports/waymo_e2e/summary.json) | 2.563 → 1.524 | 40.6% | 17.2% | 63.9% | 25.8 → 8.7 |
| [ALOHA Transfer Cube](reports/aloha_transfer_cube/summary.json) | 0.271 → 0.209 | 23.0% | 23.0% | 23.0% | 28,327.3 → 1,806.3 |
| [LIBERO-Spatial](reports/libero_spatial/summary.json) | 0.472 → 0.388 | 17.8% | 11.0% | 24.5% | 242.1 → 320.2 |

Compare absolute values **within** a row: Waymo predicts positions in meters; ALOHA combines joint angles with gripper commands; LIBERO predicts normalized end-effector deltas and a gripper command. On LIBERO the selected model was more accurate but **less smooth** than the baseline. The [LIBERO report](reports/libero_spatial/REPORT.md) also describes a smoother Wave 4 alternative; it is not the selected model.

### Closed-loop task outcomes: ALOHA only

The [saved MuJoCo evaluation](reports/aloha_transfer_cube/closed_loop_eval.json) used the same 20 object-spawn seeds per model, replanning every 35 steps. Counts are episodes that reached each stage, not additional independent trials.

| Model | Touched cube | Lifted cube | Handoff contact | Completed transfer |
|---|---:|---:|---:|---:|
| Wave 0 neural baseline | 3/20 | 3/20 | 1/20 | 1/20 |
| Wave 2 ResNet-18 + FiLM | 14/20 | 9/20 | 0/20 | 0/20 |
| Wave 3 multimodal Chebyshev | 4/20 | 1/20 | 0/20 | 0/20 |
| Wave 4 temporal convolution + Chebyshev (selected) | 14/20 | 14/20 | 3/20 | 3/20 |

With proper train-batch initialization of the custom feature normalizer (fixing an earlier evaluation bug where worktree copies of the evaluator initialized with a single zero sample), the validation-selected Wave 4 model leads on every closed-loop stage (14/20 lifts, 3/20 transfers). See [`reports/next_steps/REPORT.md`](reports/next_steps/REPORT.md) for the full 33-checkpoint cube-pose grid, image-swap vs. state-swap sensitivity probes, LIBERO residual correction, and 5-seed reruns.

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
├── NEXT_STEPS.md                          # Roadmap: generalizability, MCAP ingestion, policy augmentation & data-gap discovery
├── reports/                               # Generated campaign leaderboards, plots, configs, and 1080p MP4s
└── tests/
    └── test_framework.py                  # 18 unit & GPU forward/backward + anti-tamper integrity tests
```

---

## 7. Quickstart & CLI Reference

For installation and a first dataset, start with the [profiling example](#try-it-prepare-and-profile-one-dataset).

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

# Custom, already aligned samples: NPZ file(s) or one Parquet file
.venv/bin/rsi-action prepare-data --dataset custom --source /path/to/raw_data --cache-dir data/my_robot
```

For custom input, `actions` has shape `[samples, future steps, action dimensions]`. Actions alone can be profiled, but Wave 0 also needs `ego_pos0` and `ego_vel0` in the cache. The raw importer derives these from the first two state features when `state_seq` has at least two timesteps and two features; this assumes planar positions. For a robot, provide a canonical cache with `coord_space: ndof`, the correct timestep, and anchors in the robot's action coordinates. The generic importer currently uses only the first table in a folder of Parquet files. Raw MCAP ingestion is [proposed work](NEXT_STEPS.md), not a supported input.

### 2. Launch an Autonomous Multi-Wave RSI Campaign

Run from a Git checkout. Campaign startup and the worktree integrity test can stage and commit pending changes to the current branch; use a clean checkout if you have unrelated edits.

```bash
.venv/bin/rsi-action campaign \
  --data-dir data/aloha_transfer_cube \
  --campaign-name aloha_transfer_cube \
  --waves 4 \
  --proposals-per-wave 8 \
  --timeout 300
```

### 3. Inspect outputs and run tests

Look in `reports/<campaign-name>/` for `REPORT.md`, `summary.json`, `champion_config.yaml`, and the generated `champion_policy.pt`. Weights and intermediate run artifacts are not tracked in Git.

```bash
.venv/bin/pytest -v
```

The [showcase videos](#1-showcase-videos--visual-reports) are already in the repository. `MUJOCO_GL=egl .venv/bin/rsi-action videos` regenerates them only when the caches and original, specifically named run artifacts for **all four** showcase campaigns are present. It is not a rendering command for a new single campaign.

---

## 8. Published Work & Scientific Foundations

`rsi-action` synthesizes ideas from four active research threads across automated ML discovery, autonomous driving motion forecasting, visuomotor robot learning, and geometric/generative sequence modeling:

### Automated ML Research & Code-Space Evolution
1. **Karpathy, *autoresearch* ([GitHub: karpathy/autoresearch](https://github.com/karpathy/autoresearch), 2026)**: Pairs an agent-editable training script with a fixed time budget and validation metric. RSI-Action uses parallel trials, evaluator and split integrity checks, validation selection, and separate test reporting.
2. **Lu et al., *The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery* ([arXiv:2408.06292](https://arxiv.org/abs/2408.06292), 2024)** & **Yamada et al., *The AI Scientist-v2* ([arXiv:2504.08066](https://arxiv.org/abs/2504.08066), 2025)**: Inspired our separation of **Planner**, **Implementer**, and **Scientific Critic** roles (`rsi_action/harness/agents.py`) as well as automated empirical report synthesis (`reporter.py`).
3. **Jiang et al., *AIDE: AI-Driven Exploration in the Space of Code* ([arXiv:2502.13138](https://arxiv.org/abs/2502.13138), 2025)**: Informed tree-structured git-branch inheritance (`parent_exp_id` in `WorktreeManager`) and automated traceback-driven code repair (`repair_failed_trial`).

### Autonomous Driving Representations & Multimodal Trajectory Prediction
4. **Ettinger et al., *Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset* ([arXiv:2104.10133](https://arxiv.org/abs/2104.10133), ICCV 2021)**: Motivates the agent and map inputs and best-of-six trajectory metrics. The reported numbers use this repository's evaluator and splits, not the official challenge leaderboard.
5. **Waymo Open Dataset End-to-End Driving Challenge (WOD-E2E, 2025)**: Motivates our multi-camera surround vision + past ego kinematics + discrete route-intent formulation (`waymo_e2e.py`).
6. **Gao et al., *VectorNet: Encoding HD Maps and Agent Dynamics from Vectorized Representation* ([arXiv:2005.04259](https://arxiv.org/abs/2005.04259), CVPR 2020)** & **Qi et al., *PointNet* ([arXiv:1612.00593](https://arxiv.org/abs/1612.00593), CVPR 2017)**: Basis for vectorized polyline displacements (`point_vectors` in `input_repr.py`) and the two-stage `SubgraphPointNet` + global Transformer encoder (`architecture.py`).
7. **Cui et al., *Multimodal Trajectory Predictions for Autonomous Driving using Deep Convolutional Networks (MTP)* ([arXiv:1809.10732](https://arxiv.org/abs/1809.10732), ICRA 2019)** & **Shi et al., *Motion Transformer (MTR)* ([arXiv:2209.13508](https://arxiv.org/abs/2209.13508), NeurIPS 2022)**: Basis for ego-centric SE(2) coordinate canonicalization (`ego_se2_align`), learnable intention mode queries (`mode_queries`), and Winner-Takes-All regression + mode classification (`multimodal_wta` in `output_param.py`).
8. **Cui et al., *Deep Kinematic Models for Kinematically Feasible Vehicle Trajectory Predictions (DKM)* ([arXiv:1908.00219](https://arxiv.org/abs/1908.00219), ICRA 2020)**: Basis for our differentiable kinematic bicycle rollout head predicting bounded acceleration and curvature (`kinematic_bicycle` in `output_param.py`).

### Robot Manipulation Action Chunking, Basis Compression & Flow Policies
9. **Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT & ALOHA)* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705), RSS 2023)**: Source for action chunking and the ALOHA bimanual manipulation setup used in our simulator evaluation.
10. **Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* ([arXiv:2303.04137](https://arxiv.org/abs/2303.04137), RSS 2023)**, **Lipman et al., *Flow Matching for Generative Modeling* ([arXiv:2210.02747](https://arxiv.org/abs/2210.02747), ICLR 2023)**, & **Black et al., *π₀: A Vision-Language-Action Flow Model for General Robot Control* ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164), 2024)**: Basis for our Conditional Flow Matching policy head integrating a learned continuous velocity field over multi-step action chunks (`flow_matching` in `output_param.py`).
11. **Pertsch et al., *FAST: Efficient Action Tokenization for Vision-Language-Action Models* ([arXiv:2501.09747](https://arxiv.org/abs/2501.09747), 2025)**: Uses a discrete cosine transform to compress action sequences. RSI-Action explores a related idea by predicting continuous Chebyshev coefficients rather than discrete tokens.
12. **Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning* ([arXiv:2306.03310](https://arxiv.org/abs/2306.03310), NeurIPS 2023)** & **Cadene et al., *LeRobot* ([GitHub: huggingface/lerobot](https://github.com/huggingface/lerobot), 2024)**: Source of the multi-task dual-camera 7-DoF Franka spatial manipulation benchmark and standardized robot dataset format (`lerobot_manipulator.py`).

### Conditioning & Multimodal Fusion Primitives
13. **Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer* ([arXiv:1709.07871](https://arxiv.org/abs/1709.07871), AAAI 2018)**: Used for conditioning visual and trajectory backbones on discrete route intent / task IDs and ego speed (`FiLMLayer` in `architecture.py`).
14. **Jaegle et al., *Perceiver IO* ([arXiv:2107.14795](https://arxiv.org/abs/2107.14795), ICLR 2022)** & **Tancik et al., *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains* ([arXiv:2006.10739](https://arxiv.org/abs/2006.10739), NeurIPS 2020)**: Basis for latent cross-attention bottlenecks (`perceiver_cross_attn`) and multi-scale sinusoidal coordinate encodings (`build_fourier_features`).

---

## 9. Next Steps & Roadmap

See [`NEXT_STEPS.md`](NEXT_STEPS.md) for four proposed experiments and [`reports/next_steps/REPORT.md`](reports/next_steps/REPORT.md) for the completed follow-up results (ALOHA 33-checkpoint cube-pose & swap probes, LIBERO residual correction, and 5-seed reruns):
1. Vary cube position independently of arm state to test what predicts closed-loop success (*initial ALOHA probe completed*).
2. Train and evaluate an offline candidate from one robot's MCAP demonstrations with known command labels.
3. Compare a frozen base policy with the same policy plus a learned correction, measuring task success and command smoothness separately (*offline LIBERO comparison completed*).
4. Compare targeted demonstrations with an equal-sized random addition before attributing failures to a data gap.
