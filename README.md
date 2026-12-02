# RSI-Action: Agentic Action-Prediction Training & Multi-Axis Ablation Framework

`rsi-action` is a dataset-agnostic Recursive Self-Improvement (RSI) framework that ingests action-prediction datasets, profiles their modalities and physical dynamics, and runs multi-wave agentic training and ablations in parallel across 8x NVIDIA H200 GPUs.

## Architecture & Capabilities

1. **Canonical Data Contract & Auto-Profiler (`rsi_action/data/`)**:
   - Unified `CanonicalActionBatch` supporting ego state histories, multi-agent/HD-map polylines, multi-camera surround images, and discrete/continuous context (e.g., route intent).
   - Built-in zero-TensorFlow adapters for **Waymo Open Motion** (`saeedrmd/trajectory-prediction-waymo`), **Waymo End-to-End Driving WOD-E2E** (`syp115/waymo_e2e` via pure-Python TFRecord/Protobuf streaming), and arbitrary custom `.npz` / `.parquet` folders.
   - Automated profiler emitting `dataset_profile.json` (modality statistics, speed/acceleration/turning distributions, SHA-256 split digests, and constant-velocity baselines).
2. **Immutable SHA-256 Evaluation Boundary (`rsi_action/eval/evaluator.py`)**:
   - Hash-verifies `evaluator.py` and validation/test split files before recording any trial metric (`composite_score`, `ADE`, `FDE`, `minADE@6`, `minFDE@6`, `MissRate@2m`, `ADE_short`, `LonError`, `LatError`, `ComfortJerk`).
3. **4-Axis Composable & Code-Evolving Workspace (`workspace_template/`)**:
   - **Input Representations**: SE(2) ego-heading frame alignment, kinematic derivatives, multi-scale Fourier encodings, VectorNet polyline features, multi-camera surround / panoramic stitching, SE(2) & noise augmentations, plus open-ended `custom_input_transform`.
   - **Architectures**: Residual MLP, Dilated Temporal ConvNet, GRU Seq2Seq, Subgraph PointNet + Scene Transformer, Perceiver Cross-Attention, ResNet-18 / ConvNeXt-Tiny vision backbones, FiLM intent/speed modulation, plus open-ended agent-authored `CustomBackbone` PyTorch modules in `custom_modules.py`.
   - **Output Action Parameterizations & Losses**: Direct XY, Cumulative Velocity Deltas (`delta_xy`), Differentiable Kinematic Bicycle Controls (`kinematic_bicycle`), Orthogonal Chebyshev Polynomial Basis (`chebyshev_basis`), Multimodal $K$-Head Winner-Takes-All (`multimodal_wta`), and Conditional Flow Matching (`flow_matching`).
   - **Optimization & Synthesis**: Compound cross-axis synthesis, learning-rate/schedule/batch-size sweeps, and horizon/velocity/acceleration/endpoint auxiliary losses.
4. **Parallel 8x H200 RSI Harness (`rsi_action/harness/`)**:
   - Isolates every experiment in its own git branch & worktree (`runs/<campaign>/worktrees/<exp_id>`), leases free H200 GPUs concurrently, self-repairs runtime tracebacks (`<=2` retries), logs full lineage to SQLite (`ledger.db`) + `events.jsonl`, and compiles Markdown + visual rollout reports (`reports/<campaign>/`).

## Quickstart

```bash
# 1. Prepare & profile datasets
.venv/bin/rsi-action prepare-data --dataset waymo_motion --cache-dir data/waymo_motion
.venv/bin/rsi-action prepare-data --dataset waymo_e2e --cache-dir data/waymo_e2e

# Or point directly at any custom .npz / .parquet action dataset directory:
.venv/bin/rsi-action campaign --data-dir /path/to/custom_dataset --campaign-name my_action_policy --waves 4 --proposals-per-wave 8

# 2. Run unit & GPU integrity tests
PYTHONPATH=. .venv/bin/pytest -v tests/test_framework.py
```

## Validated Multi-Wave Results (8x NVIDIA H200)

- **Waymo Open Motion (`reports/waymo_motion/REPORT.md`, 34 experiments)**:
  - Constant-Velocity Val ADE: `3.8806m` (`FDE = 10.6854m`)
  - Wave 0 Neural Baseline: Val Composite `3.1887m` | Held-Out Test Composite `3.5914m` (`Test ADE = 3.5914m`, `Test FDE = 9.3701m`, `ComfortJerk = 504.2 m/s^3`)
  - Wave 4 Agentic Champion (`w4_6_w4_6_map32_dim256_bs32` — custom physics+map social features + SE(2) alignment + FiLM + K=6 WTA Chebyshev-8): Val Composite **`1.9250m` (`-39.6%`)** | Held-Out Test Composite **`2.0606m` (`-42.6%`)**, `Test ADE = 2.7458m`, **`Test minADE@6 = 1.3754m` (`-61.7%`)**, `Test minFDE@6 = 4.0000m` (`-57.3%`), `ComfortJerk = 117.5 m/s^3` (`4.3x` smoother).
- **Waymo End-to-End Driving (`reports/waymo_e2e/REPORT.md`, 34 experiments)**:
  - Constant-Velocity Val ADE: `2.9383m` (`FDE = 7.6638m`)
  - Wave 0 Vision Baseline: Val Composite `2.6002m` | Held-Out Test Composite `2.5635m` (`Test ADE = 2.5635m`, `Test FDE = 6.5238m`, `MissRate@2m = 77.2%`)
  - Wave 4 Agentic Champion (`w4_5_wta6_cheb10_lr5e_4_ep40_bs32` — Fourier kinematics + front camera + FiLM intent/speed modulation + K=6 WTA Chebyshev-10 + tuned schedule): Val Composite **`1.4434m` (`-44.5%`)** | Held-Out Test Composite **`1.5238m` (`-40.6%`)**, `Test ADE = 2.1235m`, **`Test minADE@6 = 0.9242m` (`-63.9%`)**, `Test minFDE@6 = 2.3499m` (`-64.0%`), **`Test MissRate@2m = 38.4%`** (halved from `77.2%`), `ComfortJerk = 8.72 m/s^3` (`3.0x` smoother).
