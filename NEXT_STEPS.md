# Next steps: four experiments for RSI-Action

The [benchmark results](README.md#5-benchmark-results) describe what has been measured. The experiments below ask what transfers to another robot, whether an existing policy can be improved, and which demonstrations are worth collecting next.

## 1. Test what generalizes across robots

The same search loop trained separate models for planar trajectories and for two robot command spaces. That shows reuse of the training procedure, not transfer of a trained policy to a new robot.

On ALOHA, the Wave 4 model had lower [validation top-1 error](reports/aloha_transfer_cube/REPORT.md) than the Wave 3 multimodal model (0.2087 vs. 0.2304). An earlier evaluation had reported Wave 4 lifting 5/20 trials vs. 10/20 for Wave 3, which turned out to be an initialization bug in stale worktree copies of the evaluator (fitting the custom feature normalizer on a single all-zeros sample). Re-evaluating with proper train-batch initialization reversed that ranking ([`closed_loop_eval.json`](reports/aloha_transfer_cube/closed_loop_eval.json)): Wave 4 lifts **14/20** and completes **3/20** transfers vs. **1/20** lifts and **0/20** transfers for Wave 3.

**First experiment (completed on ALOHA; see [`reports/next_steps/REPORT.md`](reports/next_steps/REPORT.md)):** Test whether either policy follows its arm-state history instead of responding to the cube. Hold the initial arm state fixed and vary the cube position independently. Run frozen policies on matched poses with the same replanning interval. Compare their first commands, lifts, and completed transfers; report each outcome separately. Use separate development seeds to test whether a proposed offline robustness score predicts rollout success before using it for model selection. Across all 33 ALOHA checkpoints, Wave 3–4 models respond to cube position at step 0 (rank correlation ~0.7) while following arm-state history ~5× more strongly than vision by step 70; step-0 image-swap sensitivity correlated with dev lifts at ρ = 0.77 vs. ρ = 0.66 for validation composite error.

For the next embodiment, report errors by command type (translation, rotation, gripper) rather than pooling unlike units. Test a new sensor or input—video history, depth, touch, or language—against the same model without it. If video no longer fits in RAM, compare a shard-backed loader with the [current loader](rsi_action/data/schema.py) on identical samples.

## 2. Train a candidate policy from one robot's MCAP demonstrations

MCAP is a recording format, not a specification of what action to imitate. The [current importer](rsi_action/data/generic_folder.py) accepts aligned arrays or a canonical cache; it does not decode MCAP. A sensor-only capture can describe where a robot operated, but without action labels it cannot directly supervise imitation of the operator's commands.

**First milestone:** Pick one morphology, one task, and a known command interface. Use demonstrations with timestamped observations and commands to produce an **offline-evaluated candidate for that robot**:

1. Map topics to state, cameras, and commanded actions. Record joint order, units, coordinate frames, absolute versus delta commands, gripper convention, and control rate. Do not silently substitute measured motion for a missing command.
2. Split by session or episode before creating overlapping windows. Align observations available at each decision time with the corresponding command chunk, mask gaps, and fit normalization on training episodes only.
3. Check a decoded episode against the recording, then compare the candidate with the Wave 0 baselines on held-out episodes. Deliver the checkpoint with its preprocessing, command mapping, and evaluation report. Testing closed-loop execution or packaging a ROS2 controller is a later milestone, not an outcome of offline scoring.

## 3. Compare an existing policy with a corrected version

The campaigns trained action heads as part of new models; they did not test a smoothing layer on an existing policy. On [LIBERO](reports/libero_spatial/summary.json), for example, the selected model reduced test composite error from 0.472 to 0.388 while its predicted-command `ComfortJerk` **increased** from 242.1 to 320.2. Lower prediction error need not mean smoother commands.

**First experiment (offline LIBERO comparison completed; see [`reports/next_steps/REPORT.md`](reports/next_steps/REPORT.md)):** Keep the base policy frozen and use it as the baseline. For continuous joint targets, run it on the training demonstrations and train a small head on `demonstrated command − base command`, in the same units and at the same timestep. At inference, add the predicted correction back to the base command. Evaluate the **composed policy**, not just the residual fit. On LIBERO-Spatial held-out test episodes, adding a small MLP residual head to the frozen selected policy reduced top-1 ADE from 0.4201 to 0.4043 (improving translation, rotation, and gripper separately) while cutting `ComfortJerk` from 320.1 to 261.1; paired closed-loop simulator evaluation remains open.

Compare the unchanged base with base-plus-correction on the same held-out episodes and paired simulator trials, using the same controller and replanning rate. Report task completions and the smoothness of the commands each policy issues separately: a filter that delays gripper closure can look smoother while missing the grasp. Follow-up comparisons could test a smooth action head, a frozen vision-language-action backbone with a new head, or a distilled student measured at batch size one on the target device.

## 4. Test whether targeted collection closes a data gap

A gap matters relative to where the policy will operate. High error or disagreement can flag a case worth inspecting; it cannot tell us whether the cause is sparse training data, ambiguous labels, a weak model, or a timing error.

1. **Find a candidate.** Compare training coverage with representative deployment logs by task phase, workspace region, object pose, or camera visibility. Count independent episodes, not overlapping frames. Use validation predictions, model disagreement on unlabeled discovery logs, and rollout failures to prioritize cases. For example, inspect off-center handoffs *if* they occur in deployment but are rare in training. A camera ablation or a large top-1 versus best-of-six error gap alone does not establish what is missing.
2. **Test the collection decision.** Starting from the same training set, add targeted demonstrations to one copy and an equal number of randomly selected demonstrations to another. Keep the model, training budget, and evaluation conditions fixed. Compare both with the original-data baseline, measuring performance on the suspected gap **and** overall task success.
3. **Keep discovery separate from the final comparison.** Use validation episodes or dedicated discovery logs to choose the slice and collection plan. Reserve independent test episodes and rollout seeds for the final comparison. Record the evidence, what was collected, and whether targeting helped more than random collection; a null result is useful too.
