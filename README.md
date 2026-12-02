# RSI-Action: Agentic Action-Prediction Model Discovery & Ablation Framework

`rsi-action` automatically ingests action-prediction datasets, profiles their input/output modalities, and runs multi-wave agentic experiments across:
1. **Input Representations** (coordinate frames, kinematic derivatives, polyline/graph features, multi-camera vision crops/resolutions, augmentations)
2. **Model Architectures** (MLP-Mixer, Temporal ConvNet, GRU Seq2Seq, PointNet + Scene Transformer, Polyline Cross-Attention, ResNet/ConvNeXt/ViT Multimodal Fusion, plus open-ended agent-authored PyTorch modules)
3. **Output Action Parameterizations & Losses** (Direct XY, Cumulative Velocity Deltas, Differentiable Kinematic Bicycle Controls, Chebyshev Polynomial Basis, Multimodal Winner-Takes-All K-Head, Conditional Flow Matching)
4. **Hyperparameters & Synthesis** (Compound architecture/representation synthesis, LR/schedule/weight-decay/horizon-weighting optimization)

Experiments execute in isolated git worktrees scheduled in parallel across available NVIDIA H200 GPUs against a SHA-256 hash-locked immutable evaluation split.
