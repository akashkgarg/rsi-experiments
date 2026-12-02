"""Main multi-wave Agentic RSI Campaign Orchestrator."""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from rsi_action.data.profiler import profile_dataset
from rsi_action.data.schema import CanonicalActionDataset, compute_split_sha256
from rsi_action.eval.evaluator import evaluate_prediction_file, evaluate_predictions
from rsi_action.harness.agents import ResearchAgents
from rsi_action.harness.gpu_pool import H200GpuScheduler
from rsi_action.harness.ledger import ExperimentLedger, ExperimentRecord
from rsi_action.harness.llm import LLMClient
from rsi_action.harness.reporter import generate_campaign_report
from rsi_action.harness.worktree import WorktreeManager, deep_merge_dict


def _sanitize_slug(slug: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", slug.strip().lower()).strip("_")
    return s[:36] or "exp"


class RSICampaignOrchestrator:
    """Runs autonomous profiling, baseline anchoring, multi-wave parallel ablations, and reporting."""

    def __init__(
        self,
        repo_root: str | Path,
        data_dir: str | Path,
        campaign_name: str,
        runs_root: str | Path | None = None,
        reports_root: str | Path | None = None,
        proposals_per_wave: int = 6,
        num_waves: int = 4,
        max_repairs: int = 2,
        trial_timeout_s: int = 300,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.data_dir = Path(data_dir).resolve()
        self.campaign_name = campaign_name
        self.run_dir = (Path(runs_root) if runs_root else self.repo_root / "runs") / campaign_name
        self.report_dir = (Path(reports_root) if reports_root else self.repo_root / "reports") / campaign_name
        self.proposals_per_wave = proposals_per_wave
        self.num_waves = num_waves
        self.max_repairs = max_repairs

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)

        self.profile = profile_dataset(self.data_dir)
        self.val_sha256 = compute_split_sha256(self.data_dir, "val")
        self.test_sha256 = (
            compute_split_sha256(self.data_dir, "test")
            if (self.data_dir / "test.npz").exists()
            else None
        )

        self.ledger = ExperimentLedger(self.run_dir)
        self.worktrees = WorktreeManager(self.repo_root, self.run_dir)
        self.gpu_pool = H200GpuScheduler(trial_timeout_s=trial_timeout_s)
        self.llm = LLMClient()
        self.agents = ResearchAgents(self.llm)

    def _default_baseline_overrides(self) -> dict[str, Any]:
        """Minimal ego-pos MLP + Direct-XY anchor baseline tailored only to dataset size/speed."""
        has_images = "images" in self.profile.get("input_modalities", {})
        if has_images:
            # Naive baseline on vision dataset: tiny_cnn on front camera only + pos_only state + direct_xy MLP
            return {
                "representation": {
                    "ego_center_origin": True,
                    "ego_se2_align": False,
                    "state_features": "pos_only",
                    "polyline_features": "none",
                    "camera_mode": "front_only",
                },
                "architecture": {
                    "backbone_type": "mlp",
                    "vision_backbone": "tiny_cnn",
                    "pretrained_vision": False,
                    "hidden_dim": 192,
                    "num_layers": 2,
                },
                "output_param": {"param_type": "direct_xy"},
                "training": {"batch_size": 64, "epochs": 25, "lr": 1e-3, "eval_every_epochs": 5},
            }
        return {
            "representation": {
                "ego_center_origin": True,
                "ego_se2_align": False,
                "state_features": "pos_only",
                "polyline_features": "none",
                "camera_mode": "none",
            },
            "architecture": {
                "backbone_type": "mlp",
                "hidden_dim": 192,
                "num_layers": 2,
            },
            "output_param": {"param_type": "direct_xy"},
            "training": {"batch_size": 64, "epochs": 45, "lr": 1e-3, "eval_every_epochs": 5},
        }

    def _record_analytical_constant_velocity(self) -> ExperimentRecord:
        exp_id = "w0_const_vel"
        existing = self.ledger.get(exp_id)
        if existing and existing.status == "succeeded":
            return existing

        out_dir = self.run_dir / "artifacts" / exp_id
        out_dir.mkdir(parents=True, exist_ok=True)

        metrics_by_split: dict[str, Any] = {}
        for split in ("val", "test"):
            if not (self.data_dir / f"{split}.npz").exists():
                continue
            ds = CanonicalActionDataset(self.data_dir, split)
            n_s, t_fut, d_act = ds.actions.shape
            pos0 = ds.ego_kinematics["pos0"].numpy()
            vel0 = ds.ego_kinematics["vel0"].numpy()
            t_grid = (np.arange(1, t_fut + 1, dtype=np.float32) * ds.dt)[None, :, None]
            cv_raw = pos0[:, None, :] + vel0[:, None, :] * t_grid
            if cv_raw.shape[-1] < d_act:
                pad = np.zeros((n_s, t_fut, d_act - cv_raw.shape[-1]), dtype=np.float32)
                cv_raw = np.concatenate([cv_raw, pad], axis=-1)
            cv_pred = cv_raw[:, None, :, :d_act]  # [N, 1, T, D_act]
            probs = np.ones((len(ds), 1), dtype=np.float32)
            np.savez_compressed(out_dir / f"{split}_predictions.npz", pred_trajs=cv_pred, mode_probs=probs)
            metrics_by_split[split] = evaluate_predictions(
                cv_pred, ds.actions.numpy(), ds.action_mask.numpy(), dt=ds.dt, mode_probs=probs
            )

        rec = ExperimentRecord(
            exp_id=exp_id,
            campaign=self.campaign_name,
            wave=0,
            parent_exp_id=None,
            ablation_axis="baseline",
            title="Constant-Velocity Kinematic Extrapolation",
            hypothesis="Zero-parameter analytical baseline extrapolating current ego velocity vector.",
            config={"analytical": "constant_velocity"},
            status="succeeded",
            val_metrics=metrics_by_split.get("val", {}),
            test_metrics=metrics_by_split.get("test", {}),
            decision="BASELINE_REF",
            critic_rationale="Non-learned physical kinematic anchor.",
        )
        self.ledger.upsert(rec)
        return rec

    def _prepare_and_execute_trial(self, rec: ExperimentRecord, gpu_id: int) -> ExperimentRecord:
        rec.gpu_id = gpu_id
        rec.status = "running"
        self.ledger.upsert(rec)

        wt_path = self.run_dir / "worktrees" / rec.exp_id
        art_dir = self.run_dir / "artifacts" / rec.exp_id
        log_path = self.run_dir / "logs" / f"{rec.exp_id}.log"

        for attempt in range(self.max_repairs + 1):
            rc, log_tail = self.gpu_pool.run_single_trial(
                wt_path=wt_path,
                data_dir=self.data_dir,
                output_dir=art_dir,
                log_path=log_path,
                gpu_id=gpu_id,
            )

            # Verify immutable evaluator & split SHA-256 before trusting any output!
            try:
                self.worktrees.verify_worktree_integrity(wt_path)
            except Exception as tamper_exc:
                rec.status = "tampered"
                rec.decision = "DISCARDED"
                rec.error_message = str(tamper_exc)
                self.ledger.upsert(rec)
                return rec

            summary_file = art_dir / "train_summary.json"
            val_pred_file = art_dir / "val_predictions.npz"
            if rc == 0 and summary_file.exists() and val_pred_file.exists():
                summary = json.loads(summary_file.read_text())
                locked_val = evaluate_prediction_file(
                    val_pred_file,
                    self.data_dir,
                    split="val",
                    expected_split_sha256=self.val_sha256,
                )
                locked_val["inference_batch_latency_ms"] = summary.get("val_metrics", {}).get(
                    "inference_batch_latency_ms", 0.0
                )

                locked_test = {}
                test_pred_file = art_dir / "test_predictions.npz"
                if test_pred_file.exists() and self.test_sha256:
                    locked_test = evaluate_prediction_file(
                        test_pred_file,
                        self.data_dir,
                        split="test",
                        expected_split_sha256=self.test_sha256,
                    )

                rec.status = "succeeded"
                rec.wall_time_s = float(summary.get("wall_time_s", 0.0))
                rec.num_parameters = int(summary.get("num_parameters", 0))
                rec.peak_vram_mib = float(summary.get("peak_vram_mib", 0.0))
                rec.val_metrics = locked_val
                rec.test_metrics = locked_test
                rec.error_message = ""
                self.ledger.upsert(rec)
                print(
                    f"  [GPU {gpu_id}] {rec.exp_id} DONE in {rec.wall_time_s:.1f}s | "
                    f"composite={locked_val['composite_score']:.4f} "
                    f"ADE={locked_val['ADE']:.4f} minADE_6={locked_val['minADE_6']:.4f} "
                    f"FDE={locked_val['FDE']:.4f}",
                    flush=True,
                )
                return rec

            # Failed trial -> self-healing Repair Agent if attempts remain
            rec.error_message = log_tail[-600:]
            if attempt < self.max_repairs:
                rec.repair_attempts = attempt + 1
                target_file = (
                    rec.code_edit_plan.get("target_file", "workspace_template/custom_modules.py")
                    if rec.code_edit_plan
                    else "workspace_template/custom_modules.py"
                )
                print(
                    f"  [GPU {gpu_id}] {rec.exp_id} crashed (rc={rc}); invoking Repair Agent (attempt {attempt + 1}/{self.max_repairs})...",
                    flush=True,
                )
                try:
                    cur_code = self.worktrees.read_editable_file(wt_path, target_file)
                    cfg_file = wt_path / "workspace_template" / "experiment.yaml"
                    cur_cfg = yaml.safe_load(cfg_file.read_text())
                    fixed_code, cfg_fixes = self.agents.repair_failed_trial(
                        target_file=target_file,
                        current_code=cur_code,
                        current_config=cur_cfg,
                        error_log_tail=log_tail,
                    )
                    self.worktrees.write_editable_file(wt_path, target_file, fixed_code)
                    if cfg_fixes:
                        cur_cfg = deep_merge_dict(cur_cfg, cfg_fixes)
                        cfg_file.write_text(yaml.safe_dump(cur_cfg, sort_keys=False))
                        rec.config = cur_cfg
                    sha, diff_txt = self.worktrees.commit_worktree_changes(
                        wt_path, rec.parent_exp_id, self.campaign_name, f"Auto-repair {attempt + 1} for {rec.exp_id}"
                    )
                    rec.git_commit = sha
                    rec.code_diff = diff_txt
                except Exception as rep_exc:
                    rec.error_message += f" | Repair error: {rep_exc}"
                    break

        rec.status = "failed"
        rec.decision = "CRASHED"
        self.ledger.upsert(rec)
        print(f"  [GPU {gpu_id}] {rec.exp_id} FAILED after retries: {rec.error_message[-180:]}", flush=True)
        return rec

    def _instantiate_worktree_and_code(self, rec: ExperimentRecord, overrides: dict[str, Any]) -> ExperimentRecord:
        wt_path, merged_cfg = self.worktrees.create_experiment_worktree(
            campaign=self.campaign_name,
            exp_id=rec.exp_id,
            parent_exp_id=rec.parent_exp_id,
            config_overrides=overrides,
        )
        rec.config = merged_cfg

        if rec.code_edit_plan and isinstance(rec.code_edit_plan, dict):
            target_file = rec.code_edit_plan.get("target_file", "workspace_template/custom_modules.py")
            spec = rec.code_edit_plan.get("specification", "")
            if spec:
                print(f"  [Implementer] Synthesizing custom PyTorch module in {target_file} for {rec.exp_id}...", flush=True)
                cur_code = self.worktrees.read_editable_file(wt_path, target_file)
                new_code = self.agents.implement_code_edit(
                    target_file=target_file,
                    current_code=cur_code,
                    specification=spec,
                    merged_config=merged_cfg,
                    dataset_profile=self.profile,
                )
                self.worktrees.write_editable_file(wt_path, target_file, new_code)

        sha, diff_txt = self.worktrees.commit_worktree_changes(
            wt_path=wt_path,
            parent_exp_id=rec.parent_exp_id,
            campaign=self.campaign_name,
            message=f"{rec.exp_id}: {rec.title}",
        )
        rec.git_commit = sha
        rec.code_diff = diff_txt
        self.ledger.upsert(rec)
        return rec

    def run_campaign(self) -> dict[str, Any]:
        t_campaign = time.time()
        print(
            f"\n=================================================================\n"
            f"Starting RSI-Action Campaign: {self.campaign_name}\n"
            f"Dataset: {self.profile['dataset_name']} | GPUs leased: {self.gpu_pool.gpu_ids}\n"
            f"=================================================================",
            flush=True,
        )

        # Wave 0: Analytical Constant-Velocity + Naive Neural Baseline Anchor
        cv_rec = self._record_analytical_constant_velocity()
        print(
            f"[Wave 0] Constant-Velocity Baseline: val ADE={cv_rec.val_metrics.get('ADE'):.4f}, "
            f"FDE={cv_rec.val_metrics.get('FDE'):.4f}",
            flush=True,
        )

        base_id = "w0_neural_baseline"
        champion = self.ledger.get(base_id)
        if champion is None or champion.status != "succeeded":
            base_overrides = self._default_baseline_overrides()
            base_rec = ExperimentRecord(
                exp_id=base_id,
                campaign=self.campaign_name,
                wave=0,
                parent_exp_id=None,
                ablation_axis="baseline",
                title="Naive Ego-Pos MLP Direct-XY Baseline",
                hypothesis="Minimal neural baseline predicting direct (x, y) waypoints from ego positions without SE(2) alignment or rich map/surround/multimodal modeling.",
                config={},
            )
            base_rec = self._instantiate_worktree_and_code(base_rec, base_overrides)
            champion = self._prepare_and_execute_trial(base_rec, self.gpu_pool.gpu_ids[0])
            champion.decision = "PROMOTED"
            champion.critic_rationale = "Initial neural baseline anchor."
            self.ledger.upsert(champion)
            self.ledger.record_wave_summary(
                0,
                "baseline",
                champion.exp_id,
                {
                    "champion_exp_id": champion.exp_id,
                    "wave_takeaways": [
                        f"Constant-velocity ADE={cv_rec.val_metrics.get('ADE'):.4f}, Neural MLP baseline composite={champion.val_metrics.get('composite_score'):.4f} (ADE={champion.val_metrics.get('ADE'):.4f})."
                    ],
                },
            )

        # Re-hydrate latest champion if resuming
        all_prev = [
            r for r in self.ledger.list_all() if r.status == "succeeded" and r.exp_id != "w0_const_vel" and r.val_metrics
        ]
        if all_prev:
            champion = min(all_prev, key=lambda r: float(r.val_metrics["composite_score"]))

        # Multi-Wave Agentic Loop (Waves 1 .. num_waves)
        for wave in range(1, self.num_waves + 1):
            existing_wave = self.ledger.list_wave(wave)
            if existing_wave and all(r.status in ("succeeded", "failed", "tampered") for r in existing_wave):
                print(f"\n[Wave {wave}] Already completed ({len(existing_wave)} trials); advancing...", flush=True)
                succ = [r for r in existing_wave if r.status == "succeeded" and r.val_metrics]
                if succ:
                    best_w = min(succ, key=lambda r: float(r.val_metrics["composite_score"]))
                    if float(best_w.val_metrics["composite_score"]) < float(champion.val_metrics["composite_score"]):
                        champion = best_w
                continue

            print(
                f"\n[Wave {wave}/{self.num_waves}] Planner Agent generating {self.proposals_per_wave} hypotheses "
                f"(current champion: {champion.exp_id}, composite={champion.val_metrics['composite_score']:.4f})...",
                flush=True,
            )
            proposals = self.agents.propose_wave(
                wave=wave,
                num_proposals=self.proposals_per_wave,
                dataset_profile=self.profile,
                ledger=self.ledger,
                champion=champion,
            )

            # Build isolated git worktrees & synthesize custom PyTorch modules in parallel
            valid_parent_ids = {
                r.exp_id for r in self.ledger.list_all() if r.status == "succeeded" and r.exp_id != "w0_const_vel"
            }

            prep_inputs: list[tuple[ExperimentRecord, dict[str, Any]]] = []
            for idx, prop in enumerate(proposals):
                slug = _sanitize_slug(str(prop.get("slug", f"p{idx}")))
                exp_id = f"w{wave}_{idx + 1}_{slug}"
                parent_id = str(prop.get("parent_exp_id") or champion.exp_id)
                if parent_id not in valid_parent_ids:
                    parent_id = champion.exp_id

                rec = ExperimentRecord(
                    exp_id=exp_id,
                    campaign=self.campaign_name,
                    wave=wave,
                    parent_exp_id=parent_id,
                    ablation_axis=str(prop.get("ablation_axis", f"wave_{wave}")),
                    title=str(prop.get("title", exp_id)),
                    hypothesis=str(prop.get("hypothesis", "")),
                    config={},
                    code_edit_plan=prop.get("code_edit_plan") if isinstance(prop.get("code_edit_plan"), dict) else None,
                )
                overrides = prop.get("config_overrides") or {}
                prep_inputs.append((rec, overrides))

            with ThreadPoolExecutor(max_workers=min(4, len(prep_inputs))) as prep_pool:
                futs = [
                    prep_pool.submit(self._instantiate_worktree_and_code, r, ov)
                    for r, ov in prep_inputs
                ]
                prepared_records = [f.result() for f in futs]

            print(
                f"[Wave {wave}/{self.num_waves}] Launching {len(prepared_records)} isolated experiments in parallel across H200 GPUs {self.gpu_pool.gpu_ids[:len(prepared_records)]}...",
                flush=True,
            )
            completed_records: list[ExperimentRecord] = self.gpu_pool.run_wave_parallel(
                prepared_records,
                self._prepare_and_execute_trial,
            )

            axis_name = completed_records[0].ablation_axis if completed_records else f"wave_{wave}"
            print(f"[Wave {wave}/{self.num_waves}] Critic Agent analyzing results & updating frontier...", flush=True)
            critique = self.agents.critique_wave(
                wave=wave,
                axis=axis_name,
                previous_champion=champion,
                wave_records=completed_records,
                dataset_profile=self.profile,
            )

            verdicts = critique.get("experiment_verdicts", {})
            new_champ_id = critique["champion_exp_id"]
            for rec in completed_records:
                v = verdicts.get(rec.exp_id, {})
                if rec.exp_id == new_champ_id:
                    rec.decision = "PROMOTED"
                elif rec.status != "succeeded":
                    rec.decision = "CRASHED"
                else:
                    rec.decision = str(v.get("decision") or "DISCARDED")
                rec.critic_rationale = str(v.get("rationale") or "")
                self.ledger.upsert(rec)

            self.ledger.record_wave_summary(wave, axis_name, new_champ_id, critique)
            updated_champ = self.ledger.get(new_champ_id)
            if updated_champ is not None and updated_champ.val_metrics:
                champion = updated_champ

            print(
                f"[Wave {wave} Summary] Champion -> {champion.exp_id} "
                f"(val composite={champion.val_metrics['composite_score']:.4f}, "
                f"ADE={champion.val_metrics['ADE']:.4f}, minADE_6={champion.val_metrics['minADE_6']:.4f}, "
                f"Test ADE={champion.test_metrics.get('ADE', 0.0):.4f})",
                flush=True,
            )
            for takeaway in critique.get("wave_takeaways", [])[:3]:
                print(f"  * {takeaway}", flush=True)

        # Optional post-campaign closed-loop physics simulator evaluation (e.g. MuJoCo AlohaTransferCube-v0)
        if self.profile.get("dataset_name") == "aloha_sim_transfer_cube":
            try:
                from rsi_action.eval.aloha_mujoco_eval import run_campaign_closed_loop_eval

                print(
                    f"\n[Closed-Loop MuJoCo Eval] Rolling out w0_neural_baseline vs {champion.exp_id} in AlohaTransferCube-v0...",
                    flush=True,
                )
                cl_res = run_campaign_closed_loop_eval(
                    repo_root=self.repo_root,
                    data_dir=self.data_dir,
                    run_dir=self.run_dir,
                    report_dir=self.report_dir,
                    baseline_exp_id=base_id,
                    champion_exp_id=champion.exp_id,
                    num_episodes=20,
                    gpu_id=self.gpu_pool.gpu_ids[0],
                )
                for k, v in cl_res.get("policies", {}).items():
                    print(
                        f"  * {k} ({v.get('exp_id')}): touch={v['touch_rate']*100:.0f}% "
                        f"lift={v['lift_rate']*100:.0f}% handoff={v['transfer_contact_rate']*100:.0f}% "
                        f"SUCCESS={v['success_rate']*100:.0f}% (mean_max_reward={v['mean_max_reward']:.2f}/4.0)",
                        flush=True,
                    )
            except Exception as sim_exc:
                print(f"  [Closed-Loop MuJoCo Eval Warning] {sim_exc}", flush=True)

        report_summary = generate_campaign_report(
            campaign_name=self.campaign_name,
            dataset_profile=self.profile,
            ledger=self.ledger,
            run_dir=self.run_dir,
            data_dir=self.data_dir,
            report_dir=self.report_dir,
            total_campaign_seconds=round(time.time() - t_campaign, 1),
        )
        print(f"\nCampaign complete! Full report written to: {self.report_dir / 'REPORT.md'}", flush=True)
        return report_summary
