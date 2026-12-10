# Agentic Action-Model Discovery Report: `aloha_transfer_cube`

## 1. Executive Summary
- **Dataset**: `aloha_sim_transfer_cube` — 14-DoF Bimanual ViperX 300s Manipulator Cube Transfer (ALOHA Sim, 50 human demo episodes @ 50Hz): overhead RGB camera (180x240) + 8-step 14-D proprioceptive joint/gripper history -> 50-step (1.0s) 14-D action chunk.
- **Action Space**: `14`-DoF x `50` steps (`dt=0.02s`, unit=`rad`)
- **Splits**: Train=2376, Val=462, Test=462 (SHA-256 locked, episode-disjoint)
- **Total Experiments Executed**: 34 (33 succeeded neural trials + 1 analytical baseline) in **1171.9s**
- **Zero-Order / Kinematic Hold Baseline**: Val ADE = `0.9364 rad`, FDE = `1.1036 rad` | Test ADE = `0.9182 rad`
- **Wave 0 Naive Neural Baseline (`w0_neural_baseline`)**: Val Composite = `0.2747 rad` (ADE = `0.2747 rad`, FDE = `0.3806 rad`) | Held-out Test ADE = `0.2715 rad`
- **Winning Agentic Policy (`w4_2_w4_cheb_d6_temporal_conv` — Chebyshev d6 head with temporal_conv proprio backbone)**: Val Composite = **`0.2087 rad`** (**`+24.0%` improvement** over neural baseline), ADE = **`0.2087 rad`**, minADE@6 = **`0.2087 rad`**, FDE = **`0.3055 rad`**
- **Held-Out Test Generalization (`w4_2_w4_cheb_d6_temporal_conv`)**: Test Composite = **`0.2091 rad`**, Test ADE = **`0.2091 rad`**, Test minADE@6 = **`0.2091 rad`**, Test FDE = **`0.3159 rad`**

## 2. Closed-Loop MuJoCo Simulator Evaluation
- **`w0_neural_baseline` (w0_neural_baseline)**: Cube Touch = `15.0%`, Cube Lift = `15.0%`, Bimanual Handoff Contact = `5.0%`, **Full Transfer Success = `5.0%`** (Mean Max Stage Reward = `0.40 / 4.0` across 20 unseen seeds)
- **`w2_resnet18_film_champion` (w2_4_w2_resnet18_film)**: Cube Touch = `70.0%`, Cube Lift = `45.0%`, Bimanual Handoff Contact = `0.0%`, **Full Transfer Success = `0.0%`** (Mean Max Stage Reward = `1.15 / 4.0` across 20 unseen seeds)
- **`w3_multimodal_wta_cheb_k6` (w3_6_w3_wta_cheb_k6)**: Cube Touch = `20.0%`, Cube Lift = `5.0%`, Bimanual Handoff Contact = `0.0%`, **Full Transfer Success = `0.0%`** (Mean Max Stage Reward = `0.25 / 4.0` across 20 unseen seeds)
- **`w4_open_loop_champion` (w4_2_w4_cheb_d6_temporal_conv)**: Cube Touch = `70.0%`, Cube Lift = `70.0%`, Bimanual Handoff Contact = `15.0%`, **Full Transfer Success = `15.0%`** (Mean Max Stage Reward = `1.70 / 4.0` across 20 unseen seeds)

## 3. Visual Progression & Rollout Analysis
- `ablation_progression.png`: Validation composite error across all waves and best-so-far frontier.
- `rollout_gallery.png`: Held-out test action-chunk predictions comparing Wave 0 Baseline vs Final Agentic Champion.

## 4. Wave-by-Wave Scientific Takeaways
### Wave 0 (`baseline`) — Post-Wave Champion: `w0_neural_baseline`
- Constant-velocity ADE=0.9364, Neural MLP baseline composite=0.2747 (ADE=0.2747).

### Wave 1 (`representation`) — Post-Wave Champion: `w1_8_custom_phase_gripper_feats`
- Explicit proprioceptive structure is the only lever that clearly worked. Velocity/acceleration features cut composite 6.4% (0.2747 to 0.2572). Adding gripper velocity, inter-arm differences and history range cut it another 2.6% to 0.2505, a total of 8.8% below baseline. The gain is largest at short horizon (ADE_short 0.190 to 0.152, -20%) and in LatError (0.0307, best). This fits the baseline struggling to infer motion phase from raw 8-step positions. The extra phase features gave only about half the 5-12% gain hypothesized over plain kinematics, and FDE barely moved (0.367 to 0.370), so long-horizon error remains the bottleneck.
- The camera contributes very little in this setup. Removing it gave composite 0.2610, which beats baseline by 5% and is within about 1.5% of the best image+kinematic variant (0.2572). It also cut latency to 1.5 ms (from 2.6 ms) and parameters to 0.76M. The tiny_cnn is therefore underused or overfitting on 2376 samples. The cube-location dependence in the hypothesis was not borne out. Upscaling the image 1.25x made things worse (0.2773) and cost 10.6 ms. Resolution is not the limiting factor.
- The joint-residual anchor is essential but not overwhelmingly so. Absolute targets raised composite 18% (0.3240), ADE_short 31% and LatError 31%, and ComfortJerk rose to 37.6k. This is short of the predicted >30% ADE rise, so the image and state encoders do carry some absolute pose information. Residual parameterization stays a fixed default.
- Train-time state noise hurt. At 0.01 rad alone it raised composite 2.9% (0.2826), so the model is underfitting rather than copying state history. Combined with velocity features and a top crop, the result (0.2719) was worse than kinematic features alone (0.2572), so the gains were not additive. Despite that, the combo gave the best LonError (0.0067) and a 27% lower ComfortJerk (21.6k). Noise alone left jerk at 29.5k. The smoothness gain therefore probably comes from an interaction between noise and velocity features or from the crop, which is confounded here and worth isolating.
- Fourier encoding of the state did not beat plain kinematic features (0.2600 vs 0.2572) and costs more latency (3.6 ms). State frequency resolution is not the bottleneck. Several gaps are at or below plausible seed noise: 0.2505 vs 0.2572 vs 0.2600, and baseline vs w1_5. These runs are single-seed on a tiny val set. MissRate_2m is saturated at 0 and num_modes is 1, so minADE_6 equals ADE. Wave 2 should use multiple seeds and a harder or multimodal evaluation, plus output-head, loss and architecture changes. The latency spikes of about 10.6 ms on identical-architecture runs (w1_5, w1_6) look like measurement noise or contention.

### Wave 2 (`architecture`) — Post-Wave Champion: `w2_4_w2_resnet18_film`
- Visual capacity was the main lever. The two pretrained encoders gave the lowest composite scores: resnet18_film at 0.2257 and convnext_tiny_concat at 0.2275. Both beat the previous champion's 0.2505 by about 9-10%, and they cut FDE from 0.370 to 0.323-0.326. The from-scratch tiny_cnn was the weak link, not vision in general.
- FiLM fusion was not the cause of the gain. FiLM with the weak tiny_cnn (w2_3) was flat at 0.2507 versus 0.2505, and it was the slowest of the cheap models at 9.7 ms. ConvNeXt with plain concat was within 0.8% of ResNet18+FiLM. Encoder pretraining explains the improvement, and FiLM versus concat is a second-order effect that this wave cannot separate. ConvNeXt is 2x larger and 2x slower, so ResNet18 is the better trade-off.
- Proprio-only architecture changes gave a smaller, consistent gain of about 4-6%. Temporal-conv (0.2352) and the arm-token phase-gated model (0.2358) both beat the champion. Both also cut ComfortJerk by about 18-19% (22.5-22.9k versus 27.8k) and kept LonError low (about 0.008). Local temporal structure and bimanual factorization help smoothness. GRU (0.2444), the Perceiver (0.2378) and the multiscale FiLM model (0.2444) added capacity without improving on these.
- The vision gains came at a smoothness cost, and that cost is likely to be the next bottleneck. The vision models had the best LatError (0.0285-0.0297) and FDE but the worst or near-worst ComfortJerk (31.2k for ResNet18+FiLM, 27.2k for ConvNeXt). ADE_short barely moved (about 0.150 versus 0.152). Pretrained vision mostly improves long-horizon, goal-dependent accuracy such as cube location, not near-term tracking. That near-term accuracy is dominated by proprioception.
- The proprio and vision gains look complementary and have not been combined yet. Temporal-conv or arm-token proprio encoders paired with a pretrained ResNet18, possibly with a jerk or smoothness regularizer, are the obvious next test. Differences below about 0.003 (for example 0.2257 versus 0.2275) are probably within seed noise on a 2.4k-sample set, so multi-seed confirmation is needed before ranking close results.

### Wave 3 (`output_param`) — Post-Wave Champion: `w3_4_w3_kinematic_bicycle`
- Output parameterization mattered more for smoothness than for accuracy. The Chebyshev heads (d10, d6) cut ComfortJerk about 15x, from 31k to 2.1k and 1.9k, while composite improved slightly (0.2257 to 0.2215 and 0.2193). Human demos are smooth enough that a low-pass basis removes noise without losing signal. The degree-6 and degree-10 gap is small and degree 6 was better on every metric, so the sweet spot may be at or below 6.
- The champion w3_4 (acceleration integrator) has the best composite (0.2182) only by a narrow margin. It has the best FDE (0.312), the best LonError and LatError, but ComfortJerk of 20k. It beat the Chebyshev heads on composite by about 0.001 to 0.004, which is within likely seed noise, while their jerk is about 10x lower. The prediction that double integration would cost 5-15% accuracy was wrong: it improved composite by about 3% over the old champion. Selecting purely on composite ignores the large jerk advantage of w3_3 and w3_2.
- Multi-hypothesis heads helped minADE_6 but hurt the single-mode ADE they are averaged with. WTA-direct reached minADE_6 0.216 but ADE 0.238, with jerk 34k, so composite stayed flat at 0.227. WTA with a Chebyshev head reached the best minADE_6 (0.2087) with jerk 2.0k. Its mean ADE (0.230) is worse than the single-mode Chebyshev heads, so the oracle best-of-K gain is small (about 0.01 to 0.02). Most of the remaining error looks like regression or generalization error, not multimodal ambiguity. MissRate_2m is 0.0 everywhere, so it carries no information here.
- Flow matching underperformed on this small dataset (about 2.4k samples): composite 0.252, about 12% worse than the old champion. Its minADE_6 equals its ADE, which suggests the six samples collapsed to nearly one mode or the generative head is under-trained. Latency also did not buy any accuracy. Stochastic generative heads are not justified here without more data or training.
- Adding velocity, acceleration and endpoint auxiliary losses (w3_8) badly hurt accuracy (0.487, more than double the old champion). The loss weights probably dominate the position loss, or the endpoint term conflicts with it. Loss shaping is therefore a poor way to control jerk compared with structural parameterization. The cumulative-delta head (w3_1) cut jerk by 60% (12.7k) and improved LonError, but ADE_short and composite were slightly worse. The next wave should combine the acceleration integrator or a cumulative head with a low-degree Chebyshev basis, test degree 4 to 6, and compare seeds so the 0.001 to 0.004 composite differences can be judged.

### Wave 4 (`synthesis_and_hyperparams`) — Post-Wave Champion: `w4_2_w4_cheb_d6_temporal_conv`
- The Chebyshev d6 head and the temporal_conv backbone combine better than additively. Composite fell from 0.2193 (d6 + mlp) to 0.2087, a 4.8% drop against the 2-4% predicted. It also beat the old champion (0.2182) by 4.3% while keeping jerk at 1.83k, about 11x lower than the bicycle's 20k. Latency was also the best of any single-mode run at 6.6 ms. Temporal context in the proprio encoder and a smooth low-dimensional output basis address different error sources.
- Chebyshev degree is saturated. d4 (0.21919, jerk 1773) is statistically tied with d6 (0.2193) and d10 (0.2215), so the 'lower degree is better' trend has flattened. Gripper transitions do not need more than 4 basis functions. The remaining gains are in the encoder, not the head capacity, and the lowest jerk now comes at no accuracy cost.
- Backbone structure matters more than head choice at this level. temporal_conv, the custom arm-token backbone and the bicycle head with temporal_conv all land at 0.2087-0.2113. Arm tokens (0.2113, 10 ms) did not beat the simpler temporal_conv (0.2087, 6.6 ms), and LatError did not improve over the mlp d6 run, so the per-arm structure hypothesis was not supported. The bicycle head keeps a 2x lower LonError (about 0.004-0.005 vs 0.008) but has about 10x higher jerk (14-18k) and worse ADE_short (0.138 vs 0.131). Smoothness and short-horizon accuracy favor Chebyshev, and longitudinal precision favors the bicycle.
- Regularization and optimizer tweaks give small gains, while loss shaping and multimodality hurt. Wider trunk, dropout 0.15 and Huber 0.5 gave 0.2125 (-2.6%) with the best LatError (0.0256). lr 1e-3, wd 5e-4 and bs 32 gave 0.2155 (-1.2%) and reduced jerk to 14k. Adding acc and FDE auxiliary losses to the bicycle head made composite worse (0.2214) and cut jerk only about 15%, far short of the 30% target. WTA with cls weight 0.4 left ADE at 0.243 against a minADE_6 of 0.216, which points to mode collapse or an unreliable scorer. Its minADE_6 also regressed from wave 3's 0.2087. The Lon and Lat errors are 1.7x and 1.2x worse than for single-mode heads.
- Caveats for the next wave. The bicycle gains in w4_3 mix temporal_conv with 35 epochs, so the two effects are confounded. Many wave-4 differences are about 0.002, and these are single-seed runs on 2.4k samples, so seed noise should be estimated before any fine-grained ranking. Suggested next steps: Chebyshev d4-d6 with temporal_conv at 35 epochs, adding the dropout/trunk/Huber regularization from w4_8 and the lr/bs tweaks from w4_4, and several seeds.

## 5. Full Experiment Leaderboard (Sorted by Locked Val Composite Score)

| Rank | Exp ID | Wave | Axis | Title | Val Composite | Val ADE | Val minADE@6 | Val FDE | ComfortJerk | Test ADE | Test minADE@6 | Params | Time (s) | Verdict |
|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `w4_2_w4_cheb_d6_temporal_conv` | 4 | `synthesis_and_hyperparams` | Chebyshev d6 head with temporal_conv proprio backbone | 0.2087 | 0.2087 | 0.2087 | 0.3055 | 1827.71 | 0.2091 | 0.2091 | 14,078,100 | 168.0 | PROMOTED |
| 2 | `w4_3_w4_bicycle_temporal_conv_ep35` | 4 | `synthesis_and_hyperparams` | Bicycle head with temporal_conv backbone and longer training | 0.2109 | 0.2109 | 0.2109 | 0.2999 | 17563.95 | 0.2200 | 0.2200 | 14,236,412 | 182.6 | VALIDATED_INSIGHT |
| 3 | `w4_7_w4_cheb_d6_custom_phase_arm_tokens` | 4 | `synthesis_and_hyperparams` | Custom arm-token backbone with Chebyshev d6 head | 0.2113 | 0.2113 | 0.2113 | 0.3104 | 1825.31 | 0.2079 | 0.2079 | 15,427,079 | 181.4 | VALIDATED_INSIGHT |
| 4 | `w4_8_w4_bicycle_dropout15_hd256_huber05` | 4 | `synthesis_and_hyperparams` | Bicycle head with wider trunk, more dropout and tighter Huber delta | 0.2125 | 0.2125 | 0.2125 | 0.3101 | 17346.29 | 0.2110 | 0.2110 | 13,959,420 | 181.7 | VALIDATED_INSIGHT |
| 5 | `w4_4_w4_bicycle_lr1e3_wd5e4_bs32` | 4 | `synthesis_and_hyperparams` | Bicycle head with higher lr, stronger weight decay and smaller batch | 0.2155 | 0.2155 | 0.2155 | 0.3168 | 14351.49 | 0.2154 | 0.2154 | 12,808,252 | 182.0 | VALIDATED_INSIGHT |
| 6 | `w3_4_w3_kinematic_bicycle` | 3 | `output_param` | Bounded second-order joint-acceleration integrator head | 0.2182 | 0.2182 | 0.2182 | 0.3120 | 20013.57 | 0.2118 | 0.2118 | 12,808,252 | 157.3 | PROMOTED |
| 7 | `w4_1_w4_cheb_d4_kinfeat_ep35` | 4 | `synthesis_and_hyperparams` | Chebyshev degree 4 with 35 epochs on the champion stack | 0.2192 | 0.2192 | 0.2192 | 0.3322 | 1773.22 | 0.2131 | 0.2131 | 12,683,960 | 179.2 | VALIDATED_INSIGHT |
| 8 | `w3_3_w3_chebyshev_d6` | 3 | `output_param` | Chebyshev basis head, degree 6 (strong smoothing) | 0.2193 | 0.2193 | 0.2193 | 0.3221 | 1858.62 | 0.2126 | 0.2126 | 12,689,364 | 133.5 | VALIDATED_INSIGHT |
| 9 | `w3_6_w3_wta_cheb_k6` | 3 | `output_param` | Multimodal WTA (K=6) with Chebyshev inner head | 0.2195 | 0.2304 | 0.2087 | 0.3333 | 2022.34 | 0.2334 | 0.2096 | 12,919,217 | 151.5 | VALIDATED_INSIGHT |
| 10 | `w4_5_w4_bicycle_acc_fde_aux` | 4 | `synthesis_and_hyperparams` | Bicycle head with light acceleration and endpoint auxiliary losses | 0.2214 | 0.2214 | 0.2214 | 0.3153 | 16951.04 | 0.2142 | 0.2142 | 12,808,252 | 182.1 | DISCARDED |
| 11 | `w3_2_w3_chebyshev_d10` | 3 | `output_param` | Chebyshev basis head, degree 10 | 0.2215 | 0.2215 | 0.2215 | 0.3213 | 2122.09 | 0.2173 | 0.2173 | 12,700,172 | 148.2 | VALIDATED_INSIGHT |
| 12 | `w2_4_w2_resnet18_film` | 2 | `architecture` | Pretrained ResNet18 vision encoder with FiLM fusion | 0.2257 | 0.2257 | 0.2257 | 0.3229 | 31171.56 | 0.2184 | 0.2184 | 12,808,252 | 147.6 | PROMOTED |
| 13 | `w3_5_w3_wta_direct_k6` | 3 | `output_param` | Multimodal WTA (K=6) with direct_xy inner head | 0.2270 | 0.2379 | 0.2160 | 0.3385 | 34214.74 | 0.2405 | 0.2128 | 13,032,701 | 151.2 | DISCARDED |
| 14 | `w2_5_w2_convnext_tiny_concat` | 2 | `architecture` | Pretrained ConvNeXt-Tiny vision encoder with concat fusion | 0.2275 | 0.2275 | 0.2275 | 0.3262 | 27231.07 | 0.2206 | 0.2206 | 29,007,196 | 155.7 | VALIDATED_INSIGHT |
| 15 | `w3_1_w3_delta_xy` | 3 | `output_param` | Cumulative joint-velocity integration (delta_xy) head | 0.2276 | 0.2276 | 0.2276 | 0.3226 | 12724.40 | 0.2264 | 0.2264 | 12,808,252 | 147.2 | VALIDATED_INSIGHT |
| 16 | `w4_6_w4_wta_cheb_d6_cls04` | 4 | `synthesis_and_hyperparams` | WTA Chebyshev d6 with higher classification weight and longer training | 0.2296 | 0.2430 | 0.2161 | 0.3604 | 1889.65 | 0.2396 | 0.2156 | 12,913,813 | 182.4 | DISCARDED |
| 17 | `w2_1_w2_temporal_conv` | 2 | `architecture` | Temporal-conv backbone over the 8-step proprio history | 0.2352 | 0.2352 | 0.2352 | 0.3440 | 22924.90 | 0.2413 | 0.2413 | 1,763,644 | 147.8 | VALIDATED_INSIGHT |
| 18 | `w2_7_w2_custom_phase_gated_arm_attn` | 2 | `architecture` | Custom bimanual arm-token transformer with phase-gated residual experts | 0.2358 | 0.2358 | 0.2358 | 0.3433 | 22515.16 | 0.2402 | 0.2402 | 2,476,226 | 151.6 | VALIDATED_INSIGHT |
| 19 | `w2_6_w2_perceiver_cross_attn` | 2 | `architecture` | Perceiver latent cross-attention over state and image tokens | 0.2378 | 0.2378 | 0.2378 | 0.3463 | 24455.14 | 0.2490 | 0.2490 | 2,064,316 | 151.8 | VALIDATED_INSIGHT |
| 20 | `w2_2_w2_gru_seq` | 2 | `architecture` | GRU sequence encoder for proprioceptive history | 0.2444 | 0.2444 | 0.2444 | 0.3558 | 23156.23 | 0.2480 | 0.2480 | 1,874,812 | 148.5 | VALIDATED_INSIGHT |
| 21 | `w2_8_w2_custom_multiscale_temporal_film_r` | 2 | `architecture` | Custom multi-scale temporal-dilated encoder with FiLM-modulated residual MLP trunk | 0.2444 | 0.2444 | 0.2444 | 0.3527 | 26709.02 | 0.2359 | 0.2359 | 1,950,140 | 153.1 | VALIDATED_INSIGHT |
| 22 | `w1_8_custom_phase_gripper_feats` | 1 | `representation` | Custom transform: bimanual phase and gripper-state features | 0.2505 | 0.2505 | 0.2505 | 0.3702 | 27841.41 | 0.2456 | 0.2456 | 1,481,212 | 148.2 | PROMOTED |
| 23 | `w2_3_w2_film_fusion` | 2 | `architecture` | FiLM fusion of image features conditioned on proprioception | 0.2506 | 0.2506 | 0.2506 | 0.3668 | 28477.93 | 0.2506 | 0.2506 | 1,973,500 | 141.1 | DISCARDED |
| 24 | `w3_7_w3_flow_matching` | 3 | `output_param` | Conditional flow matching action-chunk head (10 ODE steps) | 0.2522 | 0.2522 | 0.2522 | 0.3504 | 2423.83 | 0.2500 | 0.2500 | 12,973,004 | 151.4 | DISCARDED |
| 25 | `w1_1_kinematic_state_feats` | 1 | `representation` | Add velocity/acceleration proprioceptive features | 0.2572 | 0.2572 | 0.2572 | 0.3667 | 29665.20 | 0.2528 | 0.2528 | 1,314,748 | 154.4 | VALIDATED_INSIGHT |
| 26 | `w1_2_fourier_kinematic_state` | 1 | `representation` | Fourier-encoded kinematic state features | 0.2600 | 0.2600 | 0.2600 | 0.3736 | 27945.52 | 0.2504 | 0.2504 | 1,508,284 | 153.5 | VALIDATED_INSIGHT |
| 27 | `w1_4_no_camera_proprio_only` | 1 | `representation` | Proprioception-only (camera removed) | 0.2610 | 0.2610 | 0.2610 | 0.3728 | 29248.63 | 0.2429 | 0.2429 | 761,020 | 150.7 | VALIDATED_INSIGHT |
| 28 | `w1_7_kinematic_noise_crop_combo` | 1 | `representation` | Kinematic features + light noise + slight top crop | 0.2719 | 0.2719 | 0.2719 | 0.3896 | 21616.49 | 0.2748 | 0.2748 | 1,314,748 | 154.6 | VALIDATED_INSIGHT |
| 29 | `w0_neural_baseline` | 0 | `baseline` | Naive Ego-Pos MLP Direct-XY Baseline | 0.2747 | 0.2747 | 0.2747 | 0.3806 | 29704.04 | 0.2715 | 0.2715 | 1,240,444 | 9.3 | PROMOTED |
| 30 | `w1_5_image_upscale_1p25` | 1 | `representation` | Higher image resolution (scale 1.25) | 0.2773 | 0.2773 | 0.2773 | 0.3859 | 29725.26 | 0.2501 | 0.2501 | 1,240,444 | 154.8 | DISCARDED |
| 31 | `w1_6_proprio_noise_aug_0p01` | 1 | `representation` | Kinematic state noise injection (std 0.01 rad) | 0.2826 | 0.2826 | 0.2826 | 0.3899 | 29457.00 | 0.2670 | 0.2670 | 1,240,444 | 142.5 | DISCARDED |
| 32 | `w1_3_absolute_targets_no_anchor` | 1 | `representation` | Absolute action targets (no joint-residual anchoring) | 0.3241 | 0.3241 | 0.3241 | 0.4195 | 37613.33 | 0.2919 | 0.2919 | 1,240,444 | 154.5 | DISCARDED |
| 33 | `w3_8_w3_direct_vel_acc_loss` | 3 | `output_param` | Direct head with velocity/acceleration/endpoint auxiliary losses | 0.4867 | 0.4867 | 0.4867 | 0.6257 | 3561.16 | 0.4894 | 0.4894 | 12,808,252 | 149.8 | DISCARDED |
| 34 | `w0_const_vel` | 0 | `baseline` | Constant-Velocity Kinematic Extrapolation | 0.9364 | 0.9364 | 0.9364 | 1.1036 | 0.00 | 0.9182 | 0.9182 | 0 | 0.0 | BASELINE_REF |

## 6. Winning Policy Diff vs Parent Branch
```diff
diff --git a/workspace_template/experiment.yaml b/workspace_template/experiment.yaml
index ee9532c..a83d63a 100644
--- a/workspace_template/experiment.yaml
+++ b/workspace_template/experiment.yaml
@@ -12,9 +12,9 @@ representation:
   se2_aug_deg: 0.0
   use_custom_transform: true
 architecture:
-  backbone_type: mlp
-  hidden_dim: 192
-  num_layers: 2
+  backbone_type: temporal_conv
+  hidden_dim: 256
+  num_layers: 3
   num_heads: 8
   dropout: 0.1
   fusion_mode: film
@@ -22,9 +22,9 @@ architecture:
   pretrained_vision: true
   num_latents: 16
 output_param:
-  param_type: kinematic_bicycle
+  param_type: chebyshev_basis
   num_modes: 6
-  basis_degree: 10
+  basis_degree: 6
   wta_inner_param: chebyshev_basis
   cls_loss_weight: 0.2
   flow_steps: 10
@@ -40,7 +40,7 @@ training:
   seed: 42
   bf16: true
   batch_size: 64
-  epochs: 25
+  epochs: 30
   lr: 0.0005
   weight_decay: 0.0001
   grad_clip: 2.0
```
