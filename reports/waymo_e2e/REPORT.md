# Agentic Action-Model Discovery Report: `waymo_e2e`

## 1. Executive Summary
- **Dataset**: `waymo_e2e` — Waymo End-to-End Driving (WOD-E2E): 3 surround cameras (front, front_left, front_right) + 4s ego kinematics + route intent -> 5.0s (20-step @ 4Hz) future ego trajectory actions
- **Splits**: Train=1600, Val=320, Test=320 (SHA-256 locked)
- **Total Experiments Executed**: 34 (33 succeeded neural trials + 1 analytical baseline) in **825.8s**
- **Constant-Velocity Analytical Baseline**: Val ADE = `2.9383m`, FDE = `7.6638m` | Test ADE = `2.7968m`
- **Wave 0 Naive Neural Baseline (`w0_neural_baseline`)**: Val Composite = `2.6002m` (ADE = `2.6002m`, FDE = `6.6671m`) | Held-out Test ADE = `2.5635m`
- **Winning Agentic Policy (`w4_5_wta6_cheb10_lr5e_4_ep40_bs32` — Lower LR, longer schedule, smaller batch)**: Val Composite = **`1.4434m`** (**`+44.5%` improvement** over neural baseline), ADE = **`2.0001m`**, minADE@6 = **`0.8867m`**, FDE = **`5.3600m`**, MissRate@2m = **`0.428`**
- **Held-Out Test Generalization (`w4_5_wta6_cheb10_lr5e_4_ep40_bs32`)**: Test Composite = **`1.5238m`**, Test ADE = **`2.1235m`**, Test minADE@6 = **`0.9242m`**, Test FDE = **`5.6391m`**

## 2. Visual Progression & Rollout Analysis
- `ablation_progression.png`: Validation composite error across all waves and best-so-far frontier.
- `rollout_gallery.png`: Held-out test scene predictions comparing Wave 0 Baseline vs Final Agentic Champion.

## 3. Wave-by-Wave Scientific Takeaways
### Wave 0 (`baseline`) — Post-Wave Champion: `w0_neural_baseline`
- Constant-velocity ADE=2.9383, Neural MLP baseline composite=2.6002 (ADE=2.6002).

### Wave 1 (`representation`) — Post-Wave Champion: `w1_2_fourier_kinematic_front`
- Explicit kinematic state was the main driver of the wave: composite fell from 2.600 to 2.280 (-0.32 m, matching the hypothesized threshold) and LonError from 2.03 to 1.71. Every Wave 1 run beat the baseline, so the baseline was mostly limited by the MLP not getting a clean velocity and acceleration cue from raw positions. Most remaining variants cluster at 2.28-2.35, so differences under about 0.03 m are probably within seed noise on a roughly 320-sample val set.
- Fourier encoding of the kinematic state gave a further -0.095 m (2.185) and the best ADE_short (0.431) and LatError (0.801). The likely cause is better resolution of low-speed and stop-and-go dynamics. The cost is ComfortJerk, which rose from 23.6 to 29.3, so high-frequency inputs probably produce jittery outputs. A smoothness loss or output parameterization is needed to keep the accuracy gain.
- Cameras help only modestly at this data scale. Removing the front camera costs about 0.07 m (2.351 vs 2.280), mostly in ADE_short and LonError. Adding side cameras (surround 2.277) or panoramic stitching (2.300) gives no gain over front-only, and surround worsens ComfortJerk to 30.8. The tiny_cnn trained on 1600 samples cannot turn extra views into lateral cues, and LatError stayed at 0.84-0.89 across all variants.
- Regularization and feature engineering on top of kinematics were roughly neutral on ADE but shifted smoothness. Input noise plus crop was worse than plain kinematic (2.328 vs 2.280), so precise velocity matters. The physics/CV-prior features matched kinematic (2.281) with the best ComfortJerk (20.4), because the CV rollout acts as a smooth residual base. SE(2) rotation augmentation helped the no-camera model by 0.049 m (2.302 vs 2.351) with low jerk (21.8), so it is a cheap, camera-free gain.
- The remaining error is structural. MissRate_2m stays at 0.72-0.75 and FDE at about 6 m for every run, with LatError barely moving. This points to long-horizon, intent and multimodality limits in a single-mode (num_modes=1) regression head. The next wave should combine Fourier kinematics, physics and CV-residual features and SE(2) augmentation, then test multi-mode outputs with a winner-take-all loss and a jerk or smoothness penalty.

### Wave 2 (`architecture`) — Post-Wave Champion: `w2_5_w2_film_intent_speed_mlp`
- FiLM conditioning of image features on intent and speed was the only change that beat the champion on composite (1.987 vs 2.185, about 9%). Most of the gain came from lateral and short-horizon terms: LatError fell 0.80 to 0.67 and ADE_short fell 0.43 to 0.29. The gain was about 3x the 2.12-2.18 the hypothesis predicted. This supports intent-aware modulation as the bottleneck, not history encoding.
- Every ego-history encoder (temporal conv, GRU, transformer, perceiver, CV-residual, multiscale conv) landed at 2.19-2.24, which is worse than the 2.185 champion. The flattened MLP over Fourier features already captures the 16x6 history, so extra temporal structure gives no accuracy gain. These encoders did all raise ADE_short from 0.43 to 0.48-0.56.
- Smooth-prior and sequence architectures traded accuracy for much lower ComfortJerk (29.3 down to 11.8-19.7). The multiscale-conv MoE (11.8) and CV-residual (12.6) were the smoothest, and their LonError (1.60-1.62) was slightly better than the champion's 1.71. Their LatError stayed near 0.90-0.91, so the smoothness comes from the output parameterization (basis or CV-rollout), not from the encoder. The reverse also held: the FiLM champion has the worst jerk (33.9), so jerk and accuracy are currently decoupled.
- Pretrained ResNet18 with FiLM (12.8M params, 8.3 ms) was worse than the small from-scratch FiLM model: composite 2.24 vs 1.99 and LonError 1.81 vs 1.62. With 1.6k samples, ImageNet features do not transfer to the longitudinal cues and the extra capacity overfits. The visual encoder is not the bottleneck; the fusion mechanism is.
- The 'regularizing' latent and attention designs did not fix LatError, which stayed at about 0.91 in all of them. Only FiLM moved it, to 0.67. MissRate_2m is flat at 0.70-0.76 across all runs, and none of the single-mode models reduce it. The next wave should combine FiLM with the low-jerk basis or CV-residual output head, and add multi-modal outputs. A Perceiver-style bottleneck and a GRU had the lowest MissRate and LonError, so they are candidates for a secondary encoder.

### Wave 3 (`output_param`) — Post-Wave Champion: `w3_7_wta6_chebyshev10`
- Every Wave 3 run beat the old champion's composite (1.987). But for K=6 runs the composite is the mean of top-scored-mode ADE and minADE_6 (e.g. w3_7: (2.160+0.902)/2 = 1.531). The WTA gains therefore come mostly from the oracle minADE_6 (0.90-1.01 vs ~1.9 unimodal), not from better single trajectories.
- Mode selection is the weak link. Every WTA run has a top-scored-mode ADE (2.16-2.36) and LonError (1.97-2.15) worse than the unimodal heads (ADE 1.85-1.96, LonError ~1.6). Mode coverage is good, with MissRate_2m down from 0.75 to 0.41-0.46, but the classifier often picks the wrong mode. The next wave should improve scoring or report a top-1 metric.
- Smooth output parameterizations cut jerk and do not hurt ADE. Kinematic bicycle gave ComfortJerk 1.58 and ADE 1.848 (best unimodal ADE, LatError 0.518). Chebyshev-8 gave jerk 6.5 and ADE 1.858. Delta-XY gave jerk 12.0 and ADE 1.955, but ADE_short rose to 0.41 and LonError to 1.69 because cumulative-sum drift hurts short and longitudinal accuracy. Smoothness is a low-variance prior on 1.6k samples.
- Chebyshev degree 12 is worse than degree 8 on ADE (1.883 vs 1.858), LonError (1.63 vs 1.59) and jerk (23.7 vs 6.5), with only a marginal FDE gain (5.07 vs 5.09). More basis capacity just readmits high-frequency noise. The bottleneck is perception and conditioning, not trajectory expressiveness, so low degree (8-10) is the sweet spot.
- The best WTA inner head is Chebyshev-10: minADE_6 0.902 vs 0.932 for direct_xy and 1.012 for delta_xy, with jerk 8.5 vs 23.8 and 12.8, at the lowest latency (5.2 ms). Delta-XY inside WTA worsens coverage through drift. Flow matching (K=6, 35 epochs) gave good smooth samples (jerk 7.0, sampled ADE 1.88) but weak diversity (minADE_6 1.57, MissRate_2m 0.66), so it is less data-efficient than WTA here. Gaps of about 0.02-0.05 are within likely noise on a small val set (MissRate steps of 0.00625 suggest about 160 samples), so seeds or paired checks are needed. Next wave: bicycle or Chebyshev-8 inner heads under WTA, better mode scoring and diversity, and multi-seed confirmation.

### Wave 4 (`synthesis_and_hyperparams`) — Post-Wave Champion: `w4_5_wta6_cheb10_lr5e_4_ep40_bs32`
- Optimization was the real bottleneck. Lower LR, 40 epochs and batch size 32 with the same architecture cut composite from 1.531 to 1.443. Top-1 ADE fell from 2.16 to 2.00 and LonError from 1.97 to 1.78, while minADE_6 stayed flat at about 0.89. The champion was under-converged, and the gain is in mode selection and the top-1 head rather than in coverage.
- Five of eight runs (w4_2, w4_4, w4_6, w4_7, w4_8) beat the old champion by only 0.04-0.05 composite, in different ways. Regularization (w4_4), a wider MLP (w4_6) and the CV-residual backbone (w4_8) each improved minADE_6 or MissRate_2m. Dropout 0.15 with wd 5e-4 gave minADE_6 0.883. The 5.3M-parameter MLP gave the best MissRate_2m (0.384) and minFDE_6 (2.257). The CV-residual backbone gave jerk 6.1 with minADE_6 0.884. None of them touched LonError the way w4_5 did. They are probably additive with w4_5's schedule, but each gap is small enough that seed noise on a roughly 320-sample val set could explain part of it.
- Auxiliary and classifier-heavy losses hurt top-1 accuracy, which refutes the Wave 4 hypotheses. Endpoint+velocity aux losses (w4_3) raised ADE to 2.28 and MissRate_2m to 0.49. cls weight 0.4 with Chebyshev-8 (w4_1) raised ADE to 2.32. Weaker cls weight 0.1 (w4_2) improved top-1 ADE to 2.06 but worsened minADE_6 to 0.933, the opposite of the prediction. The classifier is not the top-1 bottleneck, and extra gradient terms compete with WTA specialisation. The w4_1 result is confounded with the degree-8 change.
- K=4 (w4_7) matched top-1 ADE (2.00) and had the lowest jerk (5.99), but minADE_6 degraded to 0.98 and MissRate_2m to 0.4875. It still beat the old champion on composite, which implies composite weights top-1 ADE/FDE/LonError more heavily than coverage. A composite win from fewer modes does not mean better multimodal prediction, so K=6 should stay for the coverage metrics.
- Chebyshev degree 8 (w4_1, w4_7) and the CV-residual prior (w4_8) reliably reduce ComfortJerk (6.0-6.7 vs 8.2-8.6) without clearly helping accuracy. Smoothness comes cheaply, but jerk is a weak lever for composite. The next wave should stack the w4_5 schedule with dropout 0.15 and wd 5e-4, the wider MLP and the CV-residual backbone, and run multiple seeds to separate real gains from noise.

## 4. Full Experiment Leaderboard (Sorted by Locked Val Composite Score)

| Rank | Exp ID | Wave | Axis | Title | Val Composite | Val ADE | Val minADE@6 | Val FDE | MissRate | ComfortJerk | Test ADE | Test minADE@6 | Params | Time (s) | Verdict |
|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `w4_5_wta6_cheb10_lr5e_4_ep40_bs32` | 4 | `synthesis_and_hyperparams` | Lower LR, longer schedule, smaller batch | 1.4434 | 2.0001 | 0.8867 | 5.3600 | 0.428 | 7.82 | 2.1235 | 0.9242 | 1,542,165 | 123.8 | PROMOTED |
| 2 | `w4_8_wta6_cv_residual_cheb_custom` | 4 | `synthesis_and_hyperparams` | Custom CV-residual backbone with FiLM and Chebyshev WTA head | 1.4824 | 2.0806 | 0.8841 | 5.4997 | 0.450 | 6.10 | 2.2134 | 0.9493 | 3,390,241 | 109.2 | VALIDATED_INSIGHT |
| 3 | `w4_6_wta6_cheb10_h384_l3_surround` | 4 | `synthesis_and_hyperparams` | Wider and deeper MLP with higher image scale | 1.4829 | 2.0763 | 0.8895 | 5.5614 | 0.384 | 7.63 | 2.3075 | 0.9365 | 5,275,797 | 108.0 | VALIDATED_INSIGHT |
| 4 | `w4_7_wta4_cheb8_huber05_gamma` | 4 | `synthesis_and_hyperparams` | K=4 modes with Chebyshev-8, Huber delta 0.5 and horizon weighting | 1.4917 | 2.0011 | 0.9824 | 5.4217 | 0.487 | 5.99 | 2.2198 | 1.1060 | 1,541,009 | 103.5 | VALIDATED_INSIGHT |
| 5 | `w4_4_wta6_cheb10_reg_dropout15_wd5e4` | 4 | `synthesis_and_hyperparams` | Stronger regularization (dropout 0.15, wd 5e-4) | 1.4950 | 2.1071 | 0.8830 | 5.5715 | 0.456 | 8.57 | 2.3703 | 0.9529 | 1,542,165 | 102.1 | VALIDATED_INSIGHT |
| 6 | `w4_2_wta6_cheb10_cls01` | 4 | `synthesis_and_hyperparams` | Weaker classification loss to protect mode diversity | 1.4953 | 2.0574 | 0.9333 | 5.5045 | 0.419 | 8.17 | 2.2096 | 1.0239 | 1,542,165 | 104.3 | VALIDATED_INSIGHT |
| 7 | `w3_7_wta6_chebyshev10` | 3 | `output_param` | Multimodal WTA K=6, Chebyshev-10 inner | 1.5310 | 2.1605 | 0.9015 | 5.6949 | 0.412 | 8.54 | 2.3640 | 0.9562 | 1,542,165 | 101.5 | PROMOTED |
| 8 | `w3_5_wta6_direct_xy` | 3 | `output_param` | Multimodal WTA K=6, direct_xy inner | 1.5881 | 2.2444 | 0.9319 | 5.8687 | 0.456 | 23.78 | 2.3603 | 1.0144 | 1,546,025 | 101.8 | VALIDATED_INSIGHT |
| 9 | `w4_3_wta6_cheb10_fde_vel_aux` | 4 | `synthesis_and_hyperparams` | Endpoint and velocity auxiliary losses on WTA | 1.6126 | 2.2824 | 0.9428 | 5.9006 | 0.487 | 7.64 | 2.5357 | 0.9805 | 1,542,165 | 102.6 | DISCARDED |
| 10 | `w4_1_wta6_cheb8_cls04` | 4 | `synthesis_and_hyperparams` | WTA K=6 with Chebyshev-8 inner and stronger mode classification | 1.6189 | 2.3241 | 0.9137 | 6.0899 | 0.466 | 6.71 | 2.3954 | 0.9819 | 1,541,393 | 101.9 | DISCARDED |
| 11 | `w3_6_wta6_delta_xy` | 3 | `output_param` | Multimodal WTA K=6, delta_xy inner | 1.6884 | 2.3648 | 1.0120 | 6.2207 | 0.441 | 12.76 | 2.4749 | 1.0691 | 1,546,025 | 103.0 | VALIDATED_INSIGHT |
| 12 | `w3_8_flow_matching_k6` | 3 | `output_param` | Conditional flow matching policy, 10 ODE steps | 1.7264 | 1.8814 | 1.5715 | 5.1996 | 0.662 | 7.03 | 1.8457 | 1.6022 | 1,521,428 | 104.9 | VALIDATED_INSIGHT |
| 13 | `w3_2_kinematic_bicycle_film` | 3 | `output_param` | Differentiable kinematic bicycle rollout head | 1.8478 | 1.8478 | 1.8478 | 5.0923 | 0.719 | 1.58 | 1.7450 | 1.7450 | 1,321,576 | 104.7 | VALIDATED_INSIGHT |
| 14 | `w3_3_chebyshev_deg8_film` | 3 | `output_param` | Chebyshev basis head, degree 8 | 1.8582 | 1.8582 | 1.8582 | 5.0881 | 0.694 | 6.52 | 1.8374 | 1.8374 | 1,316,944 | 98.0 | VALIDATED_INSIGHT |
| 15 | `w3_4_chebyshev_deg12_film` | 3 | `output_param` | Chebyshev basis head, degree 12 | 1.8828 | 1.8828 | 1.8828 | 5.0708 | 0.706 | 23.71 | 1.8478 | 1.8478 | 1,318,488 | 97.0 | VALIDATED_INSIGHT |
| 16 | `w3_1_delta_xy_film` | 3 | `output_param` | Delta-XY cumulative velocity integration head | 1.9549 | 1.9549 | 1.9549 | 5.2310 | 0.725 | 12.04 | 1.9196 | 1.9196 | 1,321,576 | 99.7 | VALIDATED_INSIGHT |
| 17 | `w2_5_w2_film_intent_speed_mlp` | 2 | `architecture` | FiLM conditioning of image features on intent and speed | 1.9872 | 1.9872 | 1.9872 | 5.4609 | 0.747 | 33.93 | 1.8752 | 1.8752 | 1,321,576 | 100.7 | PROMOTED |
| 18 | `w1_2_fourier_kinematic_front` | 1 | `representation` | Fourier-encoded kinematic features | 2.1848 | 2.1848 | 2.1848 | 5.8797 | 0.731 | 29.34 | 2.0798 | 2.0798 | 1,169,896 | 97.0 | PROMOTED |
| 19 | `w2_7_w2_custom_cv_residual_gated_xattn` | 2 | `architecture` | Custom: constant-velocity-residual backbone with intent-gated cross-attention to image tokens | 2.1935 | 2.1935 | 2.1935 | 5.8044 | 0.716 | 12.64 | 2.0827 | 2.0827 | 1,666,448 | 111.1 | VALIDATED_INSIGHT |
| 20 | `w2_4_w2_perceiver_latents_front` | 2 | `architecture` | Perceiver cross-attention with 16 latents | 2.1987 | 2.1987 | 2.1987 | 5.7515 | 0.703 | 18.89 | 1.9907 | 1.9907 | 1,760,680 | 112.9 | VALIDATED_INSIGHT |
| 21 | `w2_2_w2_gru_seq_fourier_front` | 2 | `architecture` | GRU sequence encoder for ego history | 2.2142 | 2.2142 | 2.2142 | 5.7415 | 0.716 | 18.50 | 2.0001 | 2.0001 | 1,571,176 | 104.0 | VALIDATED_INSIGHT |
| 22 | `w2_8_w2_custom_multiscale_temporal_film_g` | 2 | `architecture` | Custom: multi-scale dilated temporal conv with intent-conditioned mixture-of-experts head | 2.2305 | 2.2305 | 2.2305 | 5.8202 | 0.738 | 11.83 | 1.9656 | 1.9656 | 1,652,560 | 113.2 | VALIDATED_INSIGHT |
| 23 | `w2_1_w2_temporal_conv_fourier_front` | 2 | `architecture` | Temporal-conv state encoder over 16-step history | 2.2349 | 2.2349 | 2.2349 | 5.8011 | 0.719 | 19.74 | 1.9930 | 1.9930 | 1,460,008 | 102.9 | DISCARDED |
| 24 | `w2_6_w2_resnet18_pretrained_film` | 2 | `architecture` | Pretrained ResNet18 front-camera encoder with FiLM | 2.2409 | 2.2409 | 2.2409 | 6.0050 | 0.731 | 30.14 | 2.2107 | 2.2107 | 12,826,984 | 90.3 | DISCARDED |
| 25 | `w2_3_w2_pointnet_transformer_front` | 2 | `architecture` | Transformer token mixer over state steps and image tokens | 2.2416 | 2.2416 | 2.2416 | 5.8285 | 0.756 | 16.73 | 2.0388 | 2.0388 | 2,053,672 | 112.6 | VALIDATED_INSIGHT |
| 26 | `w1_4_kinematic_surround3cam` | 1 | `representation` | Kinematic features with 3-camera surround fusion | 2.2773 | 2.2773 | 2.2773 | 5.9758 | 0.719 | 30.83 | 2.1088 | 2.1088 | 1,117,672 | 102.7 | VALIDATED_INSIGHT |
| 27 | `w1_1_kinematic_state_front` | 1 | `representation` | Kinematic state features with front camera | 2.2801 | 2.2801 | 2.2801 | 5.9943 | 0.738 | 23.55 | 2.0871 | 2.0871 | 1,117,672 | 103.3 | VALIDATED_INSIGHT |
| 28 | `w1_8_custom_physics_features` | 1 | `representation` | Custom physics feature enrichment (speed, curvature, CV rollout) | 2.2815 | 2.2815 | 2.2815 | 5.9735 | 0.722 | 20.41 | 2.1146 | 2.1146 | 1,126,696 | 103.0 | VALIDATED_INSIGHT |
| 29 | `w1_5_kinematic_panoramic_crop` | 1 | `representation` | Panoramic concat with sky crop | 2.3003 | 2.3003 | 2.3003 | 6.0328 | 0.747 | 23.30 | 2.1299 | 2.1299 | 1,117,672 | 102.4 | VALIDATED_INSIGHT |
| 30 | `w1_7_se2_align_kinematic_nocam` | 1 | `representation` | SE(2) ego alignment with rotation augmentation, no camera | 2.3022 | 2.3022 | 2.3022 | 6.0429 | 0.728 | 21.81 | 2.1628 | 2.1628 | 638,248 | 100.5 | VALIDATED_INSIGHT |
| 31 | `w1_6_kinematic_front_crop_noise` | 1 | `representation` | Front crop and kinematic noise augmentation | 2.3282 | 2.3282 | 2.3282 | 6.1449 | 0.741 | 22.68 | 2.1709 | 2.1709 | 1,117,672 | 102.8 | VALIDATED_INSIGHT |
| 32 | `w1_3_kinematic_no_camera` | 1 | `representation` | Kinematic-only, camera removed | 2.3509 | 2.3509 | 2.3509 | 6.1164 | 0.731 | 24.74 | 2.1120 | 2.1120 | 638,248 | 80.5 | VALIDATED_INSIGHT |
| 33 | `w0_neural_baseline` | 0 | `baseline` | Naive Ego-Pos MLP Direct-XY Baseline | 2.6002 | 2.6002 | 2.6002 | 6.6671 | 0.762 | 23.07 | 2.5635 | 2.5635 | 1,091,560 | 6.3 | PROMOTED |
| 34 | `w0_const_vel` | 0 | `baseline` | Constant-Velocity Kinematic Extrapolation | 2.9383 | 2.9383 | 2.9383 | 7.6638 | 0.734 | 0.00 | 2.7968 | 2.7968 | 0 | 0.0 | BASELINE_REF |

## 5. Winning Policy Diff vs Parent Branch
```diff
diff --git a/workspace_template/experiment.yaml b/workspace_template/experiment.yaml
index 19cdbdb..a049c52 100644
--- a/workspace_template/experiment.yaml
+++ b/workspace_template/experiment.yaml
@@ -38,12 +38,12 @@ loss:
 training:
   seed: 42
   bf16: true
-  batch_size: 64
-  epochs: 25
-  lr: 0.001
+  batch_size: 32
+  epochs: 40
+  lr: 0.0005
   weight_decay: 0.0001
   grad_clip: 2.0
-  warmup_frac: 0.1
+  warmup_frac: 0.05
   optimizer: adamw
   beta2: 0.99
   eval_every_epochs: 5
```
