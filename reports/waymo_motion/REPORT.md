# Agentic Action-Model Discovery Report: `waymo_motion`

## 1. Executive Summary
- **Dataset**: `waymo_motion` — Waymo Open Motion multi-agent + HD lane polyline 6.0s (60-step @ 10Hz) trajectory action prediction
- **Splits**: Train=596, Val=127, Test=127 (SHA-256 locked)
- **Total Experiments Executed**: 34 (33 succeeded neural trials + 1 analytical baseline) in **887.1s**
- **Constant-Velocity Analytical Baseline**: Val ADE = `3.8806m`, FDE = `10.6854m` | Test ADE = `4.2765m`
- **Wave 0 Naive Neural Baseline (`w0_neural_baseline`)**: Val Composite = `3.1887m` (ADE = `3.1887m`, FDE = `8.6344m`) | Held-out Test ADE = `3.5914m`
- **Winning Agentic Policy (`w4_6_w4_6_map32_dim256_bs32` — Fewer map endpoints (k=32), wider hidden, smaller batch)**: Val Composite = **`1.9249m`** (**`+39.6%` improvement** over neural baseline), ADE = **`2.5144m`**, minADE@6 = **`1.3355m`**, FDE = **`7.2353m`**, MissRate@2m = **`0.496`**
- **Held-Out Test Generalization (`w4_6_w4_6_map32_dim256_bs32`)**: Test Composite = **`2.0606m`**, Test ADE = **`2.7458m`**, Test minADE@6 = **`1.3754m`**, Test FDE = **`7.8282m`**

## 2. Visual Progression & Rollout Analysis
- `ablation_progression.png`: Validation composite error across all waves and best-so-far frontier.
- `rollout_gallery.png`: Held-out test scene predictions comparing Wave 0 Baseline vs Final Agentic Champion.

## 3. Wave-by-Wave Scientific Takeaways
### Wave 0 (`baseline`) — Post-Wave Champion: `w0_neural_baseline`
- Constant-velocity ADE=3.8806, Neural MLP baseline composite=3.1887 (ADE=3.1887).

### Wave 1 (`representation`) — Post-Wave Champion: `w1_8_custom_physics_map_features`
- Every input representation was a small gain on a single-mode regressor: the best ADE is 2.897 against 3.189 (-9.2%), and FDE falls from 8.63 to 7.89. Almost all of this comes from LonError (2.53 to 2.22). Explicit physical priors and map context mainly fix along-track magnitude.
- LatError is flat at about 1.10-1.12 for every non-augmented run, and w1_5 and w1_6 (map polylines) cut it by only about 1%, far short of the 10% hypothesis. With num_modes=1, minADE_6 equals ADE, so the model regresses one mean trajectory and cannot represent turn versus straight. Lateral error is an output-parameterization problem. More input features will not fix it.
- SE(2) heading alignment and explicit kinematics are complementary: alignment alone gives 3.104, kinematics alone gives 3.097, and the two together give 2.986. Alignment also lowers ComfortJerk (463), while raw kinematic channels raise it (589 for w1_1, 565 for w1_4), so the jerk cost of kinematics comes from the unsmoothed output head.
- Map features help, but extra capacity doesn't. Endpoints with k=32 (2.942) beat point-vectors with k=96 (2.980) and run at 4.8 ms against 6.5 ms. This fits overfitting on 596 samples. w1_8's lane-heading and lateral-offset features beat w1_5 by only 1.5% (a 0.045 ADE gap), and w1_8's MissRate_2m is worse (0.685 against 0.638). So w1_8's lead over w1_5 is within noise on a small val set (about 127 samples, 1/127 = 0.0079 MissRate granularity).
- Naive augmentation hurts. Rotating without frame alignment raised LatError by 22% (1.12 to 1.37) and jerk to 651. Fourier speed encoding hurt ADE_short (0.863 against 0.736). Both add input variance the MLP cannot absorb with this little data. Next wave should change the output side: a multimodal head (K=6) with winner-take-all loss, a residual over a constant-velocity prior, a smoothness or jerk penalty, and several seeds to separate real gains from noise.

### Wave 2 (`architecture`) — Post-Wave Champion: `w2_5_w2_mlp_film_fusion`
- LatError sits at 1.12-1.15 m for all 8 architectures, against 1.11 m for the champion. Backbone, attention, geometric bias and gating all failed to move it. The lateral floor therefore comes from the unimodal (num_modes=1) head and regression loss, or from the data, and not from the encoder. Next wave should test a multimodal head (K=6, winner-takes-all) or a lateral/longitudinal-factored output, not another encoder.
- Longitudinal error drives the composite. FiLM speed conditioning was the only change that lowered LonError (2.154 vs 2.222, about -3%). It also gave the best ADE_short (0.703) and MissRate_2m (0.630), at 890k parameters and 8 ms latency. Speed-modulated fusion is a cheap, effective prior. The gain is modest (ADE -1.6%), so it should be confirmed across seeds.
- Every temporal or attention encoder (conv, GRU, PointNet-Transformer, Perceiver, gated hierarchical) raised ADE by 3-10% and LonError by 3-12% over the champion. They did lower ComfortJerk by 2-11% (conv 399, Perceiver 403, PointNet-Transformer 412). With 596 training samples they appear to over-smooth, regressing to a mean speed profile that is smooth but wrong. This is a smoothness-versus-accuracy trade-off, not a modelling gain.
- Capacity is not the lever. The wider MLP with dropout 0.15 (1.49M parameters) was about 1.2% worse than the champion on ADE and raised jerk by 11% to 502. The gated hierarchical model with a temporal-conv front-end (LonError 2.42) behaved like the plain conv model (2.49). So the conv front-end seems to be what hurts longitudinal accuracy, and gating did not rescue it. Geometry-biased attention (w2_7) left LatError unchanged at 1.125 and raised jerk.
- The val set is small. MissRate_2m moves in steps of about 0.0079, which suggests about 127 samples, so differences of 1-2% are near noise. The FiLM win should be treated as promising, not proven. Next wave should build on the MLP+FiLM backbone, add a multimodal head, add a smoothness or jerk regularizer, and use multi-seed evaluation.

### Wave 3 (`output_param`) — Post-Wave Champion: `w3_7_wta6_chebyshev_deg8`
- Multimodality drove the biggest composite gains. All three WTA-6 variants (2.34, 2.26, 2.11) beat every single-mode head (best 2.68), mainly because minADE_6 fell from about 2.7 to 1.45-1.67. Lateral and mode averaging is the dominant error source.
- The output parameterization sets smoothness and jerk, and it also affects accuracy. Chebyshev deg8 cut ComfortJerk from 450 to about 103-104 and improved single-mode ADE (2.70 vs 2.85). In WTA-6, Chebyshev deg8 beat delta_xy (minADE_6 1.45 vs 1.67) and direct_xy (1.64). Low-dimensional smooth modes (18 parameters each) regularize six heads trained on 596 samples.
- Smoothness gains came with trade-offs. Delta-XY and the bicycle rollout anchor early motion (bicycle ADE_short 0.33 and jerk 5.6, versus champion 0.70 and 450). They did not fix LonError, which stayed at 2.2-2.4 in every variant. The WTA heads made top-1 LonError worse (2.37-2.54 vs 2.15), so the classifier or mode selection is now the bottleneck. The WTA variants' top-1 ADE (2.77-3.05) is about equal to or worse than the single-mode champion's 2.85, except for delta_xy and Chebyshev, which are close to it.
- Chebyshev deg8 beat deg12 plus an FDE loss (ADE 2.70 vs 2.75), so extra basis capacity did not pay off at this data scale. Chebyshev's ADE_short was also worse than delta or bicycle (0.51-0.57 vs 0.33-0.72), so a basis that is too smooth under-fits the early horizon. A hybrid (kinematic or delta anchor for early steps plus a Chebyshev residual) is untested.
- Flow matching with 6 samples gave minADE_6 of 2.34, much worse than WTA's 1.45-1.67, and MissRate was the worst at 0.73. On 596 samples the generative head is under-trained and sample diversity is poorly targeted. Its lateral error was the lowest (0.80), which suggests sampling covers lateral modes but not longitudinal ones. Next wave: WTA-Chebyshev plus a better mode scorer or longitudinal-aware selection, a kinematic or delta early-horizon anchor, and more modes or seeds to check noise, since single-run differences of about 0.05 are within likely variance.

### Wave 4 (`synthesis_and_hyperparams`) — Post-Wave Champion: `w4_6_w4_6_map32_dim256_bs32`
- Input and optimization changes beat head-side changes. Halving the map endpoints to k=32, widening to 256 and using batch 32 gave the best composite (1.925 vs 2.110 for the old champion). Every distance metric improved at once: minADE_6 1.336, minFDE_6 4.13, ADE 2.51, LonError 2.01. This fits the earlier w1_5 finding that k=64 map input adds noise on 596 training samples. The result bundles three changes, so how much each contributed is unproven.
- Raising the classification weight at 6 modes helped: 0.1 to 0.3 cut ADE from 2.77 to 2.60 and LonError from 2.37 to 2.16, and left minADE_6 unchanged (1.42). MissRate_2m also fell from 0.512 to 0.457. A better mode ranker improves top-1 selection without stealing regression capacity. The cost is higher jerk (116 vs 104).
- Moderate extra modes work only if capacity and the acceleration regularizer rise together. 8 modes + degree 10 + acc_loss_weight 0.02 reached composite 1.963 with the lowest MissRate (0.449). Jerk stayed at 111, which is below the 120 falsification line. Jumping to 10 modes with cls 0.2 collapsed the composite to 2.48, with ADE 3.38 and jerk 121. Each head gets fewer winner-takes-all updates, and the classifier cannot rank the extra modes well with so little data.
- Auxiliary FDE/velocity losses hurt (composite 2.37, ADE_short 0.62 vs 0.46). They pull the winning mode toward an averaged endpoint, which fights WTA specialization. They did not even fix FDE (8.58). Light SE(2) augmentation, kinematic noise and L1 loss were neutral at best (2.104, LatError 0.924). A longer schedule with lower LR and stronger weight decay (lr 5e-4, wd 5e-4, 60 epochs) gave the lowest jerk (97.2) and a modest composite gain (2.076). Lower degree 6 with dropout 0.15 also gave a modest gain (2.077). Both are mild regularizers rather than real gains.
- Two caveats. LatError stayed at 0.87–0.92 in every run, so lateral error is not responding to any of these knobs. The val split looks small (MissRate steps of about 0.0079, so about 127 samples), so gaps of about 0.03 in composite or a few MissRate points are near the noise floor. w4_6's MissRate (0.496) is actually worse than w4_2's and w4_7's. Next wave should combine map32/dim256/bs32 with cls 0.3, 8 modes and the acc regularizer, and use multiple seeds.

## 4. Full Experiment Leaderboard (Sorted by Locked Val Composite Score)

| Rank | Exp ID | Wave | Axis | Title | Val Composite | Val ADE | Val minADE@6 | Val FDE | MissRate | ComfortJerk | Test ADE | Test minADE@6 | Params | Time (s) | Verdict |
|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `w4_6_w4_6_map32_dim256_bs32` | 4 | `synthesis_and_hyperparams` | Fewer map endpoints (k=32), wider hidden, smaller batch | 1.9249 | 2.5144 | 1.3355 | 7.2353 | 0.496 | 98.26 | 2.7458 | 1.3754 | 1,901,073 | 129.0 | PROMOTED |
| 2 | `w4_7_w4_7_wta8_deg10_acc_aux` | 4 | `synthesis_and_hyperparams` | 8 modes, degree 10, acceleration regularizer | 1.9627 | 2.5324 | 1.3929 | 7.4992 | 0.449 | 110.85 | 2.8949 | 1.4935 | 1,095,189 | 121.6 | VALIDATED_INSIGHT |
| 3 | `w4_2_w4_2_wta6_cls03_deg8` | 4 | `synthesis_and_hyperparams` | Classification weight sweep (0.3) at 6 modes | 2.0099 | 2.5987 | 1.4211 | 7.5297 | 0.457 | 116.21 | 2.8468 | 1.4540 | 1,094,033 | 119.9 | VALIDATED_INSIGHT |
| 4 | `w4_3_w4_3_lr15e4_wd5e4_ep60` | 4 | `synthesis_and_hyperparams` | Longer training with lower LR and stronger weight decay | 2.0761 | 2.6616 | 1.4906 | 7.4459 | 0.480 | 97.19 | 2.9196 | 1.5815 | 1,094,033 | 127.6 | VALIDATED_INSIGHT |
| 5 | `w4_4_w4_4_deg6_dropout015` | 4 | `synthesis_and_hyperparams` | Lower Chebyshev degree (6) with higher dropout | 2.0772 | 2.7001 | 1.4543 | 7.6017 | 0.480 | 103.23 | 3.0735 | 1.4725 | 1,093,261 | 123.2 | VALIDATED_INSIGHT |
| 6 | `w4_8_w4_8_se2aug_noise_l1` | 4 | `synthesis_and_hyperparams` | Light kinematic noise and SE(2) augmentation with L1 loss | 2.1037 | 2.7779 | 1.4295 | 7.7902 | 0.449 | 104.39 | 2.9974 | 1.4197 | 1,094,033 | 126.7 | VALIDATED_INSIGHT |
| 7 | `w3_7_wta6_chebyshev_deg8` | 3 | `output_param` | 6-mode WTA with Chebyshev degree-8 inner heads and lower classification weight | 2.1096 | 2.7687 | 1.4504 | 7.8415 | 0.512 | 104.18 | 3.3985 | 1.5040 | 1,094,033 | 116.1 | PROMOTED |
| 8 | `w3_6_wta6_delta_xy` | 3 | `output_param` | 6-mode WTA with delta_xy inner heads | 2.2590 | 2.8474 | 1.6705 | 7.7866 | 0.504 | 188.33 | 3.1232 | 1.6064 | 1,114,105 | 118.1 | VALIDATED_INSIGHT |
| 9 | `w3_5_wta6_direct_xy` | 3 | `output_param` | 6-mode Winner-Takes-All with direct_xy inner heads | 2.3436 | 3.0489 | 1.6383 | 8.4904 | 0.535 | 481.24 | 3.0970 | 1.6046 | 1,114,105 | 118.1 | VALIDATED_INSIGHT |
| 10 | `w4_5_w4_5_fde_vel_aux` | 4 | `synthesis_and_hyperparams` | Endpoint and velocity auxiliary losses on WTA-Chebyshev | 2.3662 | 3.1934 | 1.5390 | 8.5811 | 0.535 | 122.50 | 3.4580 | 1.4770 | 1,094,033 | 121.5 | DISCARDED |
| 11 | `w4_1_w4_1_wta10_cls02` | 4 | `synthesis_and_hyperparams` | 10-mode WTA with higher classification weight | 2.4811 | 3.3784 | 1.5838 | 9.1554 | 0.504 | 121.44 | 3.8642 | 1.6479 | 1,094,801 | 123.9 | DISCARDED |
| 12 | `w3_8_flow_matching_k6` | 3 | `output_param` | Conditional Flow Matching policy, 6 samples, 10 ODE steps, Chebyshev basis | 2.5734 | 2.8031 | 2.3438 | 7.9688 | 0.732 | 119.24 | 2.9650 | 2.5290 | 1,074,068 | 120.5 | VALIDATED_INSIGHT |
| 13 | `w3_2_kinematic_bicycle_head` | 3 | `output_param` | Differentiable kinematic bicycle rollout head | 2.6755 | 2.6755 | 2.6755 | 7.7231 | 0.661 | 5.56 | 2.4107 | 2.4107 | 889,656 | 124.0 | VALIDATED_INSIGHT |
| 14 | `w3_3_chebyshev_deg8` | 3 | `output_param` | Chebyshev basis trajectory, degree 8 | 2.6959 | 2.6959 | 2.6959 | 7.5765 | 0.638 | 103.21 | 2.9315 | 2.9315 | 869,584 | 115.3 | VALIDATED_INSIGHT |
| 15 | `w3_4_chebyshev_deg12_fde` | 3 | `output_param` | Chebyshev basis degree 12 with endpoint anchor loss | 2.7470 | 2.7470 | 2.7470 | 7.4143 | 0.677 | 123.71 | 2.9613 | 2.9613 | 871,128 | 109.8 | VALIDATED_INSIGHT |
| 16 | `w3_1_delta_xy_film` | 3 | `output_param` | Delta-XY cumulative velocity integration head | 2.8045 | 2.8045 | 2.8045 | 7.5653 | 0.677 | 211.65 | 2.9785 | 2.9785 | 889,656 | 115.6 | VALIDATED_INSIGHT |
| 17 | `w2_5_w2_mlp_film_fusion` | 2 | `architecture` | MLP backbone with FiLM fusion conditioned on speed | 2.8510 | 2.8510 | 2.8510 | 7.8115 | 0.630 | 450.63 | 3.0857 | 3.0857 | 889,656 | 118.8 | PROMOTED |
| 18 | `w1_8_custom_physics_map_features` | 1 | `representation` | Custom physics + lane-alignment feature enrichment | 2.8968 | 2.8968 | 2.8968 | 7.8949 | 0.685 | 449.96 | 3.0983 | 3.0983 | 713,400 | 122.4 | PROMOTED |
| 19 | `w2_6_w2_mlp_wide_shallow_reg` | 2 | `architecture` | Capacity control: wider MLP with stronger dropout | 2.9329 | 2.9329 | 2.9329 | 7.8314 | 0.661 | 502.03 | 3.0827 | 3.0827 | 1,493,112 | 118.2 | DISCARDED |
| 20 | `w1_5_map_endpoints_k32` | 1 | `representation` | Map polyline endpoints, top-32, with aligned kinematic ego | 2.9424 | 2.9424 | 2.9424 | 7.9489 | 0.638 | 499.74 | 3.2134 | 3.2134 | 700,344 | 118.7 | VALIDATED_INSIGHT |
| 21 | `w1_6_map_point_vectors_k96` | 1 | `representation` | Map point-vector polylines, top-96, with aligned kinematic ego | 2.9804 | 2.9804 | 2.9804 | 8.0744 | 0.646 | 499.37 | 3.3476 | 3.3476 | 701,688 | 114.9 | VALIDATED_INSIGHT |
| 22 | `w1_4_se2_align_kinematic` | 1 | `representation` | SE(2) alignment + kinematic features | 2.9864 | 2.9864 | 2.9864 | 8.0593 | 0.654 | 565.43 | 3.1722 | 3.1722 | 662,520 | 122.4 | VALIDATED_INSIGHT |
| 23 | `w2_2_w2_gru_seq_h192` | 2 | `architecture` | GRU sequence encoder of ego kinematic history | 2.9976 | 2.9976 | 2.9976 | 8.0747 | 0.654 | 440.69 | 3.1451 | 3.1451 | 1,154,232 | 117.3 | DISCARDED |
| 24 | `w2_3_w2_pointnet_transformer_h192` | 2 | `architecture` | PointNet-Transformer set encoder over map and agent tokens | 3.0409 | 3.0409 | 3.0409 | 8.2069 | 0.701 | 411.87 | 3.1553 | 3.1553 | 1,191,864 | 116.6 | VALIDATED_INSIGHT |
| 25 | `w1_1_kinematic_state_features` | 1 | `representation` | Kinematic state features (pos + vel + heading) | 3.0965 | 3.0965 | 3.0965 | 8.3911 | 0.677 | 588.65 | 3.3776 | 3.3776 | 662,520 | 122.6 | VALIDATED_INSIGHT |
| 26 | `w1_3_se2_align_pos_only` | 1 | `representation` | Ego SE(2) heading-frame alignment (pos only) | 3.1044 | 3.1044 | 3.1044 | 8.4860 | 0.685 | 463.08 | 3.5977 | 3.5977 | 628,728 | 110.7 | VALIDATED_INSIGHT |
| 27 | `w2_7_w2_custom_dist_biased_map_xattn` | 2 | `architecture` | Custom ego-query cross-attention with distance and heading bias over lanes | 3.1153 | 3.1153 | 3.1153 | 8.3943 | 0.709 | 462.19 | 3.1251 | 3.1251 | 1,120,296 | 120.3 | DISCARDED |
| 28 | `w2_4_w2_perceiver_latents16` | 2 | `architecture` | Perceiver cross-attention with 16 latents | 3.1155 | 3.1155 | 3.1155 | 8.5167 | 0.701 | 402.97 | 3.1103 | 3.1103 | 1,343,736 | 119.8 | DISCARDED |
| 29 | `w2_8_w2_custom_gated_hier_temporal_map` | 2 | `architecture` | Custom hierarchical temporal-to-map gated fusion with a residual kinematic prior | 3.1381 | 3.1381 | 3.1381 | 8.5083 | 0.764 | 459.16 | 3.1548 | 3.1548 | 1,281,496 | 120.5 | DISCARDED |
| 30 | `w1_7_se2_aug_kinematic_noise` | 1 | `representation` | Global SE(2) rotation augmentation + kinematic noise | 3.1621 | 3.1621 | 3.1621 | 8.2551 | 0.661 | 650.89 | 3.3425 | 3.3425 | 662,520 | 122.4 | DISCARDED |
| 31 | `w2_1_w2_temporal_conv_h192` | 2 | `architecture` | Temporal Conv backbone over ego history with map context | 3.1726 | 3.1726 | 3.1726 | 8.5936 | 0.724 | 399.24 | 3.2760 | 3.2760 | 1,043,064 | 117.4 | VALIDATED_INSIGHT |
| 32 | `w1_2_fourier_kinematic_features` | 1 | `representation` | Fourier-encoded kinematic features (6 bands) | 3.1833 | 3.1833 | 3.1833 | 8.2358 | 0.685 | 579.50 | 3.5289 | 3.5289 | 763,896 | 122.6 | DISCARDED |
| 33 | `w0_neural_baseline` | 0 | `baseline` | Naive Ego-Pos MLP Direct-XY Baseline | 3.1887 | 3.1887 | 3.1887 | 8.6344 | 0.693 | 476.82 | 3.5914 | 3.5914 | 628,728 | 3.1 | PROMOTED |
| 34 | `w0_const_vel` | 0 | `baseline` | Constant-Velocity Kinematic Extrapolation | 3.8806 | 3.8806 | 3.8806 | 10.6854 | 0.646 | 0.00 | 4.2765 | 4.2765 | 0 | 0.0 | BASELINE_REF |

## 5. Winning Policy Diff vs Parent Branch
```diff
diff --git a/workspace_template/experiment.yaml b/workspace_template/experiment.yaml
index 68db8c8..5d19d81 100644
--- a/workspace_template/experiment.yaml
+++ b/workspace_template/experiment.yaml
@@ -4,7 +4,7 @@ representation:
   state_features: kinematic
   num_fourier_bands: 4
   polyline_features: endpoints
-  top_k_map_polylines: 64
+  top_k_map_polylines: 32
   camera_mode: none
   image_crop_top_frac: 0.0
   image_scale: 1.0
@@ -13,7 +13,7 @@ representation:
   use_custom_transform: true
 architecture:
   backbone_type: mlp
-  hidden_dim: 192
+  hidden_dim: 256
   num_layers: 2
   num_heads: 8
   dropout: 0.1
@@ -39,7 +39,7 @@ loss:
 training:
   seed: 42
   bf16: true
-  batch_size: 64
+  batch_size: 32
   epochs: 45
   lr: 0.001
   weight_decay: 0.0001
```
