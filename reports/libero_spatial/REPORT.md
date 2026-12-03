# Agentic Action-Model Discovery Report: `libero_spatial`

## 1. Executive Summary
- **Dataset**: `libero_spatial_franka` — 7-DoF Franka Panda Spatial Manipulation (LIBERO-Spatial, 10 spatial bowl-placing tasks @ 10Hz): dual RGB cameras (`front` workspace + `wrist` eye-in-hand, 96x96) + 8-step 8-D EEF/gripper proprioception + discrete task intent (0..9) -> 16-step (1.6s) 7-D EEF-delta + gripper action chunk.
- **Action Space**: `7`-DoF x `16` steps (`dt=0.1s`, unit=`norm_delta`)
- **Splits**: Train=2618, Val=545, Test=533 (SHA-256 locked, episode-disjoint)
- **Total Experiments Executed**: 34 (33 succeeded neural trials + 1 analytical baseline) in **1072.5s**
- **Zero-Order / Kinematic Hold Baseline**: Val ADE = `1.0916 norm_delta`, FDE = `1.2621 norm_delta` | Test ADE = `1.0963 norm_delta`
- **Wave 0 Naive Neural Baseline (`w0_neural_baseline`)**: Val Composite = `0.4618 norm_delta` (ADE = `0.4618 norm_delta`, FDE = `0.5138 norm_delta`) | Held-out Test ADE = `0.4721 norm_delta`
- **Winning Agentic Policy (`w3_5_w3_wta_direct_k6` — Multimodal WTA, K=6, direct inner parameterization)**: Val Composite = **`0.3878 norm_delta`** (**`+16.0%` improvement** over neural baseline), ADE = **`0.4236 norm_delta`**, minADE@6 = **`0.3520 norm_delta`**, FDE = **`0.4747 norm_delta`**
- **Held-Out Test Generalization (`w3_5_w3_wta_direct_k6`)**: Test Composite = **`0.3882 norm_delta`**, Test ADE = **`0.4200 norm_delta`**, Test minADE@6 = **`0.3565 norm_delta`**, Test FDE = **`0.4725 norm_delta`**

## 3. Visual Progression & Rollout Analysis
- `ablation_progression.png`: Validation composite error across all waves and best-so-far frontier.
- `rollout_gallery.png`: Held-out test action-chunk predictions comparing Wave 0 Baseline vs Final Agentic Champion.

## 4. Wave-by-Wave Scientific Takeaways
### Wave 0 (`baseline`) — Post-Wave Champion: `w0_neural_baseline`
- Constant-velocity ADE=1.0916, Neural MLP baseline composite=0.4618 (ADE=0.4618).

### Wave 1 (`representation`) — Post-Wave Champion: `w1_8_custom_phase_feature_wrist_kinematic`
- Kinematic state features are the one clear causal win. Adding finite-difference velocity and acceleration cut ADE_short from 0.423 to 0.355 (-16%) and composite by 7.8% (0.462 to 0.426), twice the hypothesized 3%. The baseline MLP could not infer motion direction and speed from raw position history. The cost is ComfortJerk, which rose from 251 to 271, because differenced features amplify proprioceptive noise. Later waves should add smoothing or a jerk penalty.
- Vision adds almost nothing on LIBERO-Spatial at this scale. Wrist-only (0.4406), dual-stream (0.4418) and panoramic concat (0.4416) agree within about 0.3%, which is below single-seed noise. The no-vision control (0.4337) beat all three camera variants on composite and had the lowest MissRate (0.0128) and the lowest latency (1.55 ms vs about 2.8 ms). This refutes the hypothesis that dropping vision would hurt by up to 15%. Intent plus proprioception already explains most of the variance, because the layout is fixed per task, and the 2.6k-sample CNN mostly adds overfit capacity. Fusion topology (separate streams vs concat) is irrelevant until the vision stream can be shown to carry signal.
- The best model, w1_8, combines kinematics, phase features (gripper state and rate, speed norm, end-effector displacement), an intent embedding and dual cameras. It reached composite 0.4142 (-10.3% vs baseline) and the best LonError (0.138), LatError (0.098) and ADE_short (0.342). Its edge over kinematics alone (w1_1, 0.4258) is only 2.7%. The wave did not ablate the gripper/phase features, the intent embedding and the cameras separately, so the gain cannot be attributed to any one of them. The claim that gripper-timing errors fell is unverified. Its ComfortJerk (270.6) is no better than w1_1's.
- Fourier encoding of the kinematic state did not help. Composite was 0.4318 vs 0.4258 for plain kinematics, ADE_short was worse (0.381 vs 0.355), and ComfortJerk was the worst of the wave (288). It did give the best FDE (0.4754), so high-frequency features may help the endpoint but hurt the short-horizon path and smoothness. Likely overfitting on 2.6k samples, with more parameters (1.33M) for no net gain.
- w1_7 is uninformative because it bundles two changes (dropping the residual anchor and adding state noise). It landed at 0.4422, indistinguishable from the other non-kinematic variants, so neither change moves the metric by more than noise. All differences are single-seed on a small val set. One MissRate step is about 0.0018, so a gap of 1-2 samples is noise. Only the kinematic features (about 8% or more) and the combined w1_8 stack stand clearly above that noise floor. Wave 2 should use multi-seed runs and test a no-vision variant of w1_8's phase features.

### Wave 2 (`architecture`) — Post-Wave Champion: `w2_6_w2_resnet18_wrist_film`
- Every Wave 2 architecture landed within about 0.410-0.423 composite, except the set-transformer at 0.446. The previous champion (0.41418) is close to a floor set by the data and target, not by the encoder. The win by the best model is only 0.004 and is likely within seed noise.
- The winning ResNet18 gain came from the head-line metrics (MissRate_2m 0.011, FDE 0.472) while ADE_short, LonError, LatError and ComfortJerk (328.5) were all worse than the old champion. A pretrained wrist encoder helps with rare large-error cases and costs near-term accuracy and smoothness. It also uses 12.2M parameters on about 2.6k samples. The gain is real but small, and the jerk regression is large.
- Better history encoders (temporal conv, GRU) cut ComfortJerk to 251-253, about 7-8% below the champion's 270.6, but did not improve composite (0.4226 and 0.4149). The MLP already captures the 8-step history for ADE. Sequence structure mainly buys smoothness, so it is a candidate jerk-reduction component rather than an accuracy driver.
- Added capacity and routing did not help on this data: the set-transformer (+0.031), intent-routed MoE (0.418) and gated cross-attention (0.423) were all worse than the plain MLP-style models. Every model targeting an intent- or vision-specific gain missed its target. MoE and the Perceiver reached the lowest FDE (0.453 and 0.465) but had the worst ADE_short (0.380 and 0.378), so they fit the endpoint better than the early trajectory. This points to overfitting or a mismatch between early-step and endpoint objectives.
- FiLM on intent and state (w2_1) gave 0.4118 with the same ~1.3M-parameter MLP backbone, slightly better than the old champion and cheap, but LonError was worse (0.141 vs 0.138) and ComfortJerk rose to 285.9. Conditioning style is a minor lever. The next wave should combine the cheap wins (FiLM, a GRU or conv history for smoothness, pretrained wrist features) and add seed repeats. It should also try a frozen or low-learning-rate pretrained encoder, a jerk or smoothness loss, and an early-step-weighted loss to fix ADE_short and ComfortJerk.

### Wave 3 (`output_param`) — Post-Wave Champion: `w3_5_w3_wta_direct_k6`
- Composite is dominated by the number of modes. The only runs that beat the 0.41014 champion are the K=6 WTA heads: direct 0.388 and Chebyshev 0.396. Every single-mode head, whatever its parameterization, landed at 0.420-0.461, which is 2-12% worse. Because composite tracks minADE_6, WTA's best-of-6 selection is what moves the score. The smooth basis or integrator does not.
- Smoothness and accuracy are almost orthogonal here. Chebyshev deg-8 cut ComfortJerk from 328 to 72 (-78%), and WTA-Chebyshev reached 70 (-79%). Delta integration halved it to 165. Yet ADE stayed at 0.42-0.42 versus 0.410 in every case. Jerk is therefore a cheap, nearly free axis that parameterization controls. It does not buy lower position error, so a jerk-tiebreak objective would favour Chebyshev heads.
- Direct WTA gave the best minADE_6 (0.352, -14% vs champion) and the lowest MissRate_2m among the near-champions (0.0092). It also kept the highest jerk (339), and top-mode ADE rose slightly to 0.424. Its modes are discrete and unsmoothed, and multimodality helps the best-of-6 metric rather than the scored top-1 mode. Delta-WTA (0.386 minADE_6) and Chebyshev-WTA (0.368) both lost some minADE_6 compared with direct. Delta lost the most, which fits cumulative error compounding in FDE and ADE_short.
- Chebyshev truncation matters less than regularization. Degree 8 beat degree 12 on jerk (72 vs 194) and FDE-adjacent metrics, with ADE nearly equal (0.420 vs 0.421). This suggests the smoothness prior helps in the 2.6k-sample regime. It does not support expressiveness being the bottleneck. The WTA-Chebyshev combination (deg 10, vel loss) is the best accuracy-smoothness Pareto point, only about 0.008 composite behind direct WTA with a 4.8x lower jerk.
- Flow matching (0.437) and the bounded kinematic integrator (0.461) are the clear failures. Flow matching is undertrained at 25 epochs, and its minADE_6 of 0.435 barely beats its own mean ADE, which signals low sample diversity. It also doubles latency to 10 ms. The kinematic integrator inflates ADE_short to 0.51 and latency to 16 ms, so the acceleration bounds or double-integration error constrain onset motion. Next wave should keep WTA K=6, try a Chebyshev or direct hybrid with a jerk penalty, and add a better mode-scoring or confidence head to close the gap between ADE (top mode) and minADE_6.

### Wave 4 (`synthesis_and_hyperparams`) — Post-Wave Champion: `w3_5_w3_wta_direct_k6`
- No Wave 4 run beat the champion's composite of 0.38781. The closest were w4_2 (0.38888) and w4_5 (0.38941), both within about 0.001-0.002. Direct WTA K=6 looks like a local optimum for this recipe, and gaps this small are probably within seed variance.
- Longer, gentler training hurt (w4_1: composite 0.411, minADE_6 0.387, MissRate 1.3% vs 0.9%). Under-training is not the bottleneck on ~2.6k samples. The extra epochs more likely overfit or drifted the mode assignments, which also suggests the champion's minADE_6 of 0.352 was a somewhat lucky draw. No Wave 4 run got minADE_6 below 0.354.
- Light velocity and acceleration regularization (w4_5) cut jerk by 55% (339 to 152) and improved top-1 ADE (0.418 vs 0.424) and ADE_short (0.359 vs 0.373). The cost was a worse minADE_6 (0.361 vs 0.352), so high-frequency noise in the top-1 mode did hurt accuracy. This is the cheapest smoothness gain and the best base to build on.
- Chebyshev parameterization buys jerk of 45-76 (4-7x lower than direct WTA) but costs 0.01-0.02 composite, mostly through a worse minADE_6 of about 0.37 (w4_3, w4_7). A stronger classification loss (w4_3) beat the larger batch and longer schedule (w4_7). Increasing the cls weight to 0.4 also gave the lowest MissRate_2m among the Chebyshev runs that cost little in ADE. Batch size and epoch count were not the limiting factors.
- Capacity and diversity changes did not help. K=8 modes (w4_4) raised minADE_6 to 0.362 instead of lowering it, so extra modes split the data too thinly or collapsed. A wider head with state noise (w4_8) hurt onset accuracy (ADE_short 0.412 vs 0.373), as in w1_7. L1 plus an endpoint loss (w4_6) improved FDE (0.464) but raised MissRate_2m to 3.5% and worsened minADE_6. Extra regularization via weight decay and dropout (w4_2) was neutral to slightly negative.
- Reported inference latency (5.6-15.5 ms) varies across identical architectures, so it is machine noise and should not be used for comparison.

## 5. Full Experiment Leaderboard (Sorted by Locked Val Composite Score)

| Rank | Exp ID | Wave | Axis | Title | Val Composite | Val ADE | Val minADE@6 | Val FDE | ComfortJerk | Test ADE | Test minADE@6 | Params | Time (s) | Verdict |
|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `w3_5_w3_wta_direct_k6` | 3 | `output_param` | Multimodal WTA, K=6, direct inner parameterization | 0.3878 | 0.4236 | 0.3520 | 0.4747 | 339.06 | 0.4200 | 0.3565 | 12,376,625 | 170.0 | PROMOTED |
| 2 | `w4_2_w4_wta_direct_wd5e4_do015` | 4 | `synthesis_and_hyperparams` | Direct WTA with stronger regularization (wd 5e-4, dropout 0.15) | 0.3889 | 0.4238 | 0.3540 | 0.4954 | 363.40 | 0.4159 | 0.3574 | 12,376,625 | 172.8 | DISCARDED |
| 3 | `w4_5_w4_wta_direct_smooth_reg` | 4 | `synthesis_and_hyperparams` | Direct WTA with light velocity and acceleration regularization | 0.3894 | 0.4178 | 0.3610 | 0.4802 | 151.83 | 0.4170 | 0.3586 | 12,376,625 | 173.2 | VALIDATED_INSIGHT |
| 4 | `w3_7_w3_wta_chebyshev_k6` | 3 | `output_param` | Multimodal WTA, K=6, Chebyshev inner parameterization (degree 10, vel loss) | 0.3956 | 0.4228 | 0.3684 | 0.4884 | 70.39 | 0.4188 | 0.3649 | 12,368,519 | 170.3 | VALIDATED_INSIGHT |
| 5 | `w4_3_w4_wta_cheb_velloss_cls04` | 4 | `synthesis_and_hyperparams` | Chebyshev WTA with higher mode-classification weight and longer training | 0.3981 | 0.4243 | 0.3719 | 0.4926 | 76.14 | 0.4201 | 0.3692 | 12,368,519 | 180.9 | VALIDATED_INSIGHT |
| 6 | `w4_4_w4_wta_direct_cls04_k8` | 4 | `synthesis_and_hyperparams` | Direct WTA with K=8 modes and cls weight 0.4 | 0.3991 | 0.4360 | 0.3623 | 0.5073 | 325.02 | 0.4330 | 0.3599 | 12,377,009 | 167.8 | DISCARDED |
| 7 | `w4_6_w4_wta_direct_l1_fde` | 4 | `synthesis_and_hyperparams` | Direct WTA with L1 loss and endpoint anchor | 0.3992 | 0.4269 | 0.3715 | 0.4636 | 214.63 | 0.4130 | 0.3564 | 12,376,625 | 172.1 | DISCARDED |
| 8 | `w4_7_w4_wta_cheb_deg8_bs32_ep40` | 4 | `synthesis_and_hyperparams` | Chebyshev-8 WTA with smaller batch and longer schedule | 0.4063 | 0.4416 | 0.3709 | 0.5107 | 45.01 | 0.4419 | 0.3678 | 12,365,817 | 181.8 | VALIDATED_INSIGHT |
| 9 | `w4_8_w4_wta_direct_state_noise_h256` | 4 | `synthesis_and_hyperparams` | Direct WTA with proprioceptive noise and wider head | 0.4065 | 0.4448 | 0.3681 | 0.4917 | 269.04 | 0.4490 | 0.3758 | 13,482,417 | 173.4 | DISCARDED |
| 10 | `w2_6_w2_resnet18_wrist_film` | 2 | `architecture` | Pretrained ResNet18 vision encoder, wrist-only, FiLM fusion | 0.4101 | 0.4101 | 0.4101 | 0.4719 | 328.50 | 0.4088 | 0.4088 | 12,152,176 | 165.9 | PROMOTED |
| 11 | `w4_1_w4_wta_direct_ep40_lr3e4` | 4 | `synthesis_and_hyperparams` | Direct WTA with longer, gentler schedule (40 epochs, lr 3e-4) | 0.4114 | 0.4355 | 0.3874 | 0.5085 | 368.12 | 0.4404 | 0.3897 | 12,376,625 | 180.8 | DISCARDED |
| 12 | `w2_1_w2_film_fusion_mlp` | 2 | `architecture` | FiLM conditioning on intent + proprioception (MLP backbone) | 0.4118 | 0.4118 | 0.4118 | 0.4793 | 285.86 | 0.4087 | 0.4087 | 1,317,424 | 153.9 | VALIDATED_INSIGHT |
| 13 | `w1_8_custom_phase_feature_wrist_kinematic` | 1 | `representation` | Custom task-phase and gripper-aware features with kinematic state and surround cameras | 0.4142 | 0.4142 | 0.4142 | 0.4787 | 270.56 | 0.4063 | 0.4063 | 1,159,216 | 170.0 | PROMOTED |
| 14 | `w2_3_w2_gru_seq_state` | 2 | `architecture` | GRU sequence encoder over state history | 0.4148 | 0.4148 | 0.4148 | 0.4783 | 251.40 | 0.4236 | 0.4236 | 1,589,680 | 156.6 | VALIDATED_INSIGHT |
| 15 | `w2_7_w2_custom_film_gated_resmlp_phase` | 2 | `architecture` | Custom gated residual FiLM-MLP with intent-conditioned mixture-of-experts head | 0.4176 | 0.4176 | 0.4176 | 0.4533 | 274.21 | 0.4323 | 0.4323 | 2,533,684 | 168.4 | DISCARDED |
| 16 | `w3_6_w3_wta_delta_k6` | 3 | `output_param` | Multimodal WTA, K=6, delta inner parameterization | 0.4194 | 0.4525 | 0.3864 | 0.5192 | 183.29 | 0.4526 | 0.3909 | 12,376,625 | 169.1 | VALIDATED_INSIGHT |
| 17 | `w3_2_w3_chebyshev_deg8` | 3 | `output_param` | Chebyshev basis, degree 8 | 0.4202 | 0.4202 | 0.4202 | 0.4953 | 72.21 | 0.4108 | 0.4108 | 12,141,368 | 167.2 | VALIDATED_INSIGHT |
| 18 | `w2_4_w2_perceiver_latents_film` | 2 | `architecture` | Perceiver cross-attention over image and state tokens with FiLM | 0.4208 | 0.4208 | 0.4208 | 0.4645 | 253.33 | 0.4235 | 0.4235 | 1,937,392 | 168.7 | DISCARDED |
| 19 | `w3_3_w3_chebyshev_deg12` | 3 | `output_param` | Chebyshev basis, degree 12 | 0.4210 | 0.4210 | 0.4210 | 0.5006 | 194.46 | 0.4187 | 0.4187 | 12,146,772 | 165.1 | DISCARDED |
| 20 | `w3_1_w3_delta_xy_cumulative` | 3 | `output_param` | Delta (cumulative velocity) action chunk integration | 0.4221 | 0.4221 | 0.4221 | 0.4827 | 164.55 | 0.4096 | 0.4096 | 12,152,176 | 144.8 | VALIDATED_INSIGHT |
| 21 | `w2_2_w2_temporal_conv_state` | 2 | `architecture` | Temporal 1D-conv encoder over the 8-step proprioceptive history | 0.4226 | 0.4226 | 0.4226 | 0.4837 | 253.24 | 0.4116 | 0.4116 | 1,478,512 | 163.9 | VALIDATED_INSIGHT |
| 22 | `w2_8_w2_custom_state_query_xattn_gated_vi` | 2 | `architecture` | Custom state-queried multi-scale cross-attention over camera tokens with a gated vision bypass | 0.4229 | 0.4229 | 0.4229 | 0.4766 | 283.97 | 0.4223 | 0.4223 | 1,893,560 | 169.1 | DISCARDED |
| 23 | `w1_1_state_kinematic` | 1 | `representation` | Add proprioceptive velocity/acceleration features | 0.4258 | 0.4258 | 0.4258 | 0.4929 | 270.70 | 0.4145 | 0.4145 | 1,159,216 | 166.5 | VALIDATED_INSIGHT |
| 24 | `w1_2_state_fourier_kinematic` | 1 | `representation` | Fourier-encoded kinematic state features (6 bands) | 0.4318 | 0.4318 | 0.4318 | 0.4754 | 288.15 | 0.4214 | 0.4214 | 1,325,104 | 170.1 | VALIDATED_INSIGHT |
| 25 | `w1_6_cam_none_proprio_intent_only` | 1 | `representation` | No-vision control (state plus intent only) | 0.4337 | 0.4337 | 0.4337 | 0.4770 | 243.31 | 0.4395 | 0.4395 | 636,592 | 164.3 | VALIDATED_INSIGHT |
| 26 | `w3_8_w3_flow_matching_k6` | 3 | `output_param` | Conditional flow-matching action policy, 10 ODE steps | 0.4375 | 0.4399 | 0.4350 | 0.5375 | 125.39 | 0.4369 | 0.4314 | 12,376,582 | 174.0 | DISCARDED |
| 27 | `w1_3_cam_wrist_only` | 1 | `representation` | Wrist-only camera | 0.4406 | 0.4406 | 0.4406 | 0.4976 | 281.30 | 0.4622 | 0.4622 | 1,116,016 | 151.4 | VALIDATED_INSIGHT |
| 28 | `w1_5_cam_panoramic_concat` | 1 | `representation` | Panoramic concat of front and wrist views | 0.4416 | 0.4416 | 0.4416 | 0.4897 | 257.51 | 0.4597 | 0.4597 | 1,116,016 | 167.1 | DISCARDED |
| 29 | `w1_4_cam_surround_dual_view` | 1 | `representation` | Dual-camera fusion with view-embedded token streams | 0.4418 | 0.4418 | 0.4418 | 0.4885 | 259.38 | 0.4483 | 0.4483 | 1,116,016 | 169.4 | DISCARDED |
| 30 | `w1_7_abs_target_no_residual_anchor` | 1 | `representation` | Unanchored absolute action targets plus state noise injection | 0.4422 | 0.4422 | 0.4422 | 0.4823 | 243.71 | 0.4578 | 0.4578 | 1,116,016 | 169.9 | DISCARDED |
| 31 | `w2_5_w2_pointnet_transformer_tokens` | 2 | `architecture` | Set-transformer (pointnet_transformer) over per-step state tokens | 0.4457 | 0.4457 | 0.4457 | 0.4992 | 234.67 | 0.4451 | 0.4451 | 961,264 | 167.3 | DISCARDED |
| 32 | `w3_4_w3_kinematic_integrator` | 3 | `output_param` | Bounded second-order joint-acceleration integrator | 0.4612 | 0.4612 | 0.4612 | 0.4901 | 206.08 | 0.4640 | 0.4640 | 12,152,176 | 170.7 | DISCARDED |
| 33 | `w0_neural_baseline` | 0 | `baseline` | Naive Ego-Pos MLP Direct-XY Baseline | 0.4618 | 0.4618 | 0.4618 | 0.5138 | 250.88 | 0.4721 | 0.4721 | 1,116,016 | 8.5 | PROMOTED |
| 34 | `w0_const_vel` | 0 | `baseline` | Constant-Velocity Kinematic Extrapolation | 1.0916 | 1.0916 | 1.0916 | 1.2621 | 0.00 | 1.0963 | 1.0963 | 0 | 0.0 | BASELINE_REF |

## 6. Winning Policy Diff vs Parent Branch
```diff
diff --git a/workspace_template/experiment.yaml b/workspace_template/experiment.yaml
index 8c328b3..152fd59 100644
--- a/workspace_template/experiment.yaml
+++ b/workspace_template/experiment.yaml
@@ -22,10 +22,10 @@ architecture:
   pretrained_vision: true
   num_latents: 16
 output_param:
-  param_type: direct_xy
+  param_type: multimodal_wta
   num_modes: 6
   basis_degree: 10
-  wta_inner_param: chebyshev_basis
+  wta_inner_param: direct_xy
   cls_loss_weight: 0.2
   flow_steps: 10
   wheelbase_m: 2.85
```
