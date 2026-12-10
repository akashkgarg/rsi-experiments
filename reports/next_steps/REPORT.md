# NEXT_STEPS experiments: results

## ALOHA: does the policy respond to the cube?

The arm always starts at the same pose, so at step 0 the only input that differs between episodes is the camera image. Grid = 25 cube positions on a 5×5 lattice over the spawn range (x 0–0.2 m, y 0.4–0.6 m). Dev = 20 spawns from seeds 2000–2019, disjoint from the original test seeds 1000–1019. Replanning every 35 steps, as in the saved evaluation.

### Pre-fix vs. corrected evaluation on the original 20 test seeds

Only the baseline matched the original saved rollouts. Every ALOHA model from `w1_8` on uses `custom_input_transform`, whose feature normalizer (`_FEAT` in each worktree's `custom_modules.py`) is a module-level global, so its mean/std are not in `best_model.pt`; they are fitted on the first batch the process sees. Training fits them on the first training batch. The original `closed_loop_eval.json` was produced by each worktree's older copy of `aloha_mujoco_eval.py`, which materialized the model with a single all-zeros sample; with batch size 1 the fit is skipped (mean 0, std 1). Initializing with the first training batch — as the fixed repo evaluator does — reproduces each checkpoint's saved validation predictions exactly (max abs difference 0.0). With the zero-sample initialization, validation composite error rises from 0.209 to 0.323 (`w4_2`), 0.220 to 0.292 (`w3_6`), and 0.226 to 0.327 (`w2_4`).

| Model | Lifted (pre-fix zero-init) | Lifted (corrected) | Transferred (pre-fix) | Transferred (corrected) | Per-seed rewards unchanged |
|---|---:|---:|---:|---:|:---:|
| `w0_neural_baseline` | 3/20 | 3/20 | 1/20 | 1/20 | yes |
| `w2_4_w2_resnet18_film` | 4/20 | 9/20 | 0/20 | 0/20 | no |
| `w3_6_w3_wta_cheb_k6` | 10/20 | 1/20 | 0/20 | 0/20 | no |
| `w4_2_w4_cheb_d6_temporal_conv` | 5/20 | 14/20 | 1/20 | 3/20 | no |

### Matched cube grid and swap probes (all checkpoints)

Image swap = mean change in the arm command chunk (radians, mean over time of the L2 norm over 12 arm joints) when the camera image is replaced by one from another episode at the same time step. State swap = the same when the 8-step arm-state history is replaced instead. At step 0 all state histories are identical, so the state swap is zero by construction. Rank corr = Spearman correlation between pairwise cube distance and pairwise first-command distance on the grid.

| Model | Val composite | Grid lift | Grid transfer | Dev lift | Dev transfer | Rank corr (grid) | Image swap @0 | Image swap @70 | State swap @70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `w4_2_w4_cheb_d6_temporal_conv` | 0.2087 | 14/25 | 2/25 | 15/20 | 6/20 | 0.71 | 0.1715 | 0.0828 | 0.4426 |
| `w4_3_w4_bicycle_temporal_conv_ep35` | 0.2109 | 15/25 | 4/25 | 12/20 | 4/20 | 0.78 | 0.1785 | 0.0599 | 0.4195 |
| `w4_7_w4_cheb_d6_custom_phase_arm_tokens` | 0.2113 | 11/25 | 1/25 | 13/20 | 1/20 | 0.76 | 0.1636 | 0.0568 | 0.4416 |
| `w4_8_w4_bicycle_dropout15_hd256_huber05` | 0.2125 | 11/25 | 6/25 | 13/20 | 5/20 | 0.73 | 0.1878 | 0.0792 | 0.4381 |
| `w4_4_w4_bicycle_lr1e3_wd5e4_bs32` | 0.2155 | 8/25 | 4/25 | 11/20 | 5/20 | 0.67 | 0.1645 | 0.0414 | 0.3976 |
| `w3_4_w3_kinematic_bicycle` | 0.2182 | 10/25 | 4/25 | 15/20 | 6/20 | 0.77 | 0.2076 | 0.0719 | 0.4353 |
| `w4_1_w4_cheb_d4_kinfeat_ep35` | 0.2192 | 12/25 | 1/25 | 17/20 | 3/20 | 0.70 | 0.1827 | 0.0821 | 0.4407 |
| `w3_3_w3_chebyshev_d6` | 0.2193 | 14/25 | 2/25 | 15/20 | 5/20 | 0.72 | 0.1744 | 0.0897 | 0.4068 |
| `w3_6_w3_wta_cheb_k6` | 0.2195 | 4/25 | 0/25 | 4/20 | 0/20 | 0.72 | 0.1748 | 0.0748 | 0.4454 |
| `w4_5_w4_bicycle_acc_fde_aux` | 0.2214 | 15/25 | 3/25 | 15/20 | 4/20 | 0.74 | 0.1953 | 0.0727 | 0.4356 |
| `w3_2_w3_chebyshev_d10` | 0.2215 | 8/25 | 0/25 | 10/20 | 0/20 | 0.73 | 0.1767 | 0.0927 | 0.4481 |
| `w2_4_w2_resnet18_film` | 0.2257 | 3/25 | 0/25 | 5/20 | 0/20 | 0.72 | 0.1868 | 0.0591 | 0.5498 |
| `w3_5_w3_wta_direct_k6` | 0.2270 | 0/25 | 0/25 | 0/20 | 0/20 | 0.74 | 0.1439 | 0.0286 | 0.4651 |
| `w2_5_w2_convnext_tiny_concat` | 0.2275 | 7/25 | 0/25 | 5/20 | 1/20 | 0.69 | 0.1808 | 0.1144 | 0.4875 |
| `w3_1_w3_delta_xy` | 0.2276 | 4/25 | 0/25 | 5/20 | 0/20 | 0.75 | 0.1997 | 0.1112 | 0.5099 |
| `w4_6_w4_wta_cheb_d6_cls04` | 0.2296 | 5/25 | 0/25 | 8/20 | 1/20 | 0.68 | 0.1682 | 0.0921 | 0.5196 |
| `w2_1_w2_temporal_conv` | 0.2352 | 1/25 | 0/25 | 1/20 | 0/20 | 0.09 | 0.0689 | 0.0788 | 0.1815 |
| `w2_7_w2_custom_phase_gated_arm_attn` | 0.2358 | 0/25 | 0/25 | 1/20 | 0/20 | 0.03 | 0.0464 | 0.0358 | 0.1466 |
| `w2_6_w2_perceiver_cross_attn` | 0.2378 | 1/25 | 0/25 | 0/20 | 0/20 | 0.05 | 0.1043 | 0.0505 | 0.2561 |
| `w2_2_w2_gru_seq` | 0.2444 | 3/25 | 0/25 | 2/20 | 0/20 | 0.08 | 0.0804 | 0.0484 | 0.1514 |
| `w2_8_w2_custom_multiscale_temporal_film_r` | 0.2444 | 1/25 | 0/25 | 0/20 | 0/20 | 0.00 | 0.0000 | 0.0000 | 0.0000 |
| `w1_8_custom_phase_gripper_feats` | 0.2505 | 2/25 | 0/25 | 1/20 | 0/20 | 0.12 | 0.0701 | 0.0476 | 0.3591 |
| `w2_3_w2_film_fusion` | 0.2506 | 0/25 | 0/25 | 1/20 | 0/20 | 0.14 | 0.0515 | 0.0376 | 0.3333 |
| `w3_7_w3_flow_matching` | 0.2522 | 3/25 | 0/25 | 6/20 | 0/20 | 0.76 | 0.2178 | 0.1026 | 0.5542 |
| `w1_1_kinematic_state_feats` | 0.2572 | 3/25 | 0/25 | 4/20 | 0/20 | 0.08 | 0.0741 | 0.0362 | 0.3594 |
| `w1_2_fourier_kinematic_state` | 0.2600 | 5/25 | 0/25 | 6/20 | 0/20 | 0.00 | 0.0794 | 0.0684 | 0.5161 |
| `w1_4_no_camera_proprio_only` | 0.2610 | 5/25 | 0/25 | 2/20 | 0/20 | 0.00 | 0.0000 | 0.0000 | 0.0000 |
| `w1_7_kinematic_noise_crop_combo` | 0.2719 | 2/25 | 1/25 | 5/20 | 1/20 | -0.02 | 0.0213 | 0.0153 | 0.0488 |
| `w0_neural_baseline` | 0.2747 | 4/25 | 0/25 | 5/20 | 0/20 | 0.07 | 0.0864 | 0.0346 | 0.1641 |
| `w1_5_image_upscale_1p25` | 0.2773 | 4/25 | 0/25 | 1/20 | 0/20 | 0.04 | 0.0409 | 0.0206 | 0.0614 |
| `w1_6_proprio_noise_aug_0p01` | 0.2826 | 4/25 | 1/25 | 2/20 | 0/20 | 0.11 | 0.0834 | 0.0305 | 0.1391 |
| `w1_3_absolute_targets_no_anchor` | 0.3241 | 1/25 | 0/25 | 2/20 | 0/20 | 0.04 | 0.1182 | 0.1503 | 0.3401 |
| `w3_8_w3_direct_vel_acc_loss` | 0.4867 | 0/25 | 0/25 | 0/20 | 0/20 | 0.41 | 0.0351 | 0.0533 | 0.2063 |

### Do offline scores predict rollout success? (dev spawns, across checkpoints)

Spearman correlation across 33 checkpoints. Scores are computed from step-0 images only (no rollout outcome); outcomes are counts on the 20 dev spawns. Higher score should mean better.

| Offline score | vs dev lift (ρ, p) | vs dev touch (ρ, p) |
|---|---:|---:|
| − validation composite error | +0.66 (p=0.000) | +0.69 (p=0.000) |
| Cube–command rank correlation (dev) | +0.64 (p=0.000) | +0.67 (p=0.000) |
| Step-0 image-swap sensitivity (dev) | +0.77 (p=0.000) | +0.77 (p=0.000) |

## LIBERO: frozen base vs base + learned correction

The head is trained on `demonstrated − base top-1 command` over training episodes and selected by validation ADE of the composed policy. Both columns are single predictions, so composite = ADE. Translation / rotation / gripper are mean L2 errors in the normalized command units, reported separately. No LIBERO simulator is installed here, so these are offline results only.

### Base `w0_neural_baseline`

Train residual mean L2 0.267 vs val 0.456: the base fits its own training episodes more closely, so the head sees smaller corrections in training than it needs on held-out episodes.

| Policy (test split) | ADE | FDE | Translation | Rotation | Gripper | ComfortJerk |
|---|---:|---:|---:|---:|---:|---:|
| Frozen base (top-1) | 0.4722 | 0.5208 | 0.3027 | 0.0759 | 0.2226 | 242.0 |
| Base + correction, val-selected (`h256_wd0.0001_s2`) | 0.4590 | 0.5179 | 0.2938 | 0.0712 | 0.2112 | 218.3 |
| All 12 variants (mean ± SD) | 0.4602 ± 0.0014 | — | — | — | — | 216.7 ± 8.1 |

### Base `w3_5_w3_wta_direct_k6`

Train residual mean L2 0.249 vs val 0.423: the base fits its own training episodes more closely, so the head sees smaller corrections in training than it needs on held-out episodes.

| Policy (test split) | ADE | FDE | Translation | Rotation | Gripper | ComfortJerk |
|---|---:|---:|---:|---:|---:|---:|
| Frozen base (top-1) | 0.4201 | 0.4725 | 0.2822 | 0.0782 | 0.1890 | 320.1 |
| Base + correction, val-selected (`h256_wd0.0001_s1`) | 0.4043 | 0.4572 | 0.2703 | 0.0701 | 0.1839 | 261.1 |
| All 12 variants (mean ± SD) | 0.4031 ± 0.0010 | — | — | — | — | 253.1 ± 6.7 |


## Multi-seed reruns

Each row retrains the saved config with seeds 1–5 under the same 180 s budget, one job per GPU. The original seed-42 value comes from the campaign. Values are test composite error (mean ± sample SD).

| Benchmark | Model | Seed 42 (campaign) | Seeds 1–5 test composite | Seeds 1–5 val composite | Epochs completed | Reduction vs baseline (mean of seeds 1–5) |
|---|---|---:|---:|---:|---:|---:|
| aloha_transfer_cube | baseline `w0_neural_baseline` | 0.2715 | 0.2738 ± 0.0067 | 0.2809 ± 0.0042 | 25–25 of 25 | — |
| aloha_transfer_cube | selected `w4_2_w4_cheb_d6_temporal_conv` | 0.2091 | 0.2103 ± 0.0021 | 0.2111 ± 0.0030 | 30–30 of 30 | 23.2% |
| libero_spatial | baseline `w0_neural_baseline` | 0.4721 | 0.4610 ± 0.0050 | 0.4557 ± 0.0048 | 25–25 of 25 | — |
| libero_spatial | selected `w3_5_w3_wta_direct_k6` | 0.3882 | 0.3962 ± 0.0079 | 0.3971 ± 0.0031 | 25–25 of 25 | 14.1% |
| waymo_e2e | baseline `w0_neural_baseline` | 2.5635 | 2.4780 ± 0.0147 | 2.5337 ± 0.0231 | 25–25 of 25 | — |
| waymo_e2e | selected `w4_5_wta6_cheb10_lr5e_4_ep40_bs32` | 1.5238 | 1.5138 ± 0.0423 | 1.4538 ± 0.0257 | 40–40 of 40 | 38.9% |
| waymo_motion | baseline `w0_neural_baseline` | 3.5914 | 3.5634 ± 0.0721 | 3.2687 ± 0.1690 | 45–45 of 45 | — |
| waymo_motion | selected `w4_6_w4_6_map32_dim256_bs32` | 2.0606 | 2.0545 ± 0.0558 | 1.9986 ± 0.0856 | 45–45 of 45 | 42.3% |
