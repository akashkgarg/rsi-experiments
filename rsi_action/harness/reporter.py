"""Automated scientific report, ablation plot, and trajectory/action-chunk visualization generator."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from rsi_action.data.schema import CanonicalActionDataset
from rsi_action.harness.ledger import ExperimentLedger, ExperimentRecord


def _plot_ablation_progression(
    records: list[ExperimentRecord],
    out_path: Path,
    campaign_name: str,
    action_unit: str = "m",
) -> None:
    succ = [r for r in records if r.status == "succeeded" and "composite_score" in r.val_metrics]
    if not succ:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)
    axis_colors = {
        "baseline": "#6b7280",
        "representation": "#2563eb",
        "architecture": "#7c3aed",
        "output_param": "#d97706",
        "synthesis_and_hyperparams": "#059669",
    }

    xs = list(range(len(succ)))
    composites = [float(r.val_metrics["composite_score"]) for r in succ]

    ax = axes[0]
    seen_labels = set()
    for i, r in enumerate(succ):
        ax_key = r.ablation_axis
        col = axis_colors.get(ax_key, "#374151")
        lbl = ax_key if ax_key not in seen_labels else None
        seen_labels.add(ax_key)
        marker = "*" if r.decision == "PROMOTED" else "o"
        sz = 130 if r.decision == "PROMOTED" else 55
        ax.scatter(i, composites[i], color=col, s=sz, marker=marker, zorder=4, label=lbl, alpha=0.9)

    frontier = np.minimum.accumulate(composites)
    ax.plot(xs, frontier, color="#111827", linewidth=2.0, linestyle="--", label="Best-so-far Frontier", zorder=3)
    ax.set_xlabel("Experiment Index (Across Waves 0 -> 4)")
    ax.set_ylabel(f"Validation Composite Score (0.5*ADE + 0.5*minADE@6) [{action_unit}]")
    ax.set_title(f"{campaign_name}: Agentic RSI Frontier Progression")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    ax2 = axes[1]
    waves = sorted(set(r.wave for r in succ))
    best_ade_w = []
    best_minade_w = []
    w_labels = []
    w_names = {0: "W0: Base", 1: "W1: Repr", 2: "W2: Arch", 3: "W3: OutParam", 4: "W4: Synth+HP"}
    for w in waves:
        rw = [r for r in succ if r.wave <= w and r.exp_id != "w0_const_vel"]
        if not rw:
            rw = [r for r in succ if r.wave <= w]
        best_r = min(rw, key=lambda x: float(x.val_metrics["composite_score"]))
        best_ade_w.append(float(best_r.val_metrics["ADE"]))
        best_minade_w.append(float(best_r.val_metrics["minADE_6"]))
        w_labels.append(w_names.get(w, f"W{w}"))

    x_pos = np.arange(len(waves))
    width = 0.36
    ax2.bar(x_pos - width / 2, best_ade_w, width, label=f"Top-1 ADE ({action_unit})", color="#3b82f6")
    ax2.bar(x_pos + width / 2, best_minade_w, width, label=f"minADE@6 ({action_unit})", color="#10b981")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(w_labels, rotation=15)
    ax2.set_ylabel(f"Action L2 Error ({action_unit}, lower is better)")
    ax2.set_title("Cumulative Champion Error Across Ablation Waves")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _render_sample_cameras(ds: CanonicalActionDataset, s_idx: int) -> tuple[np.ndarray, str]:
    keys = list(ds.images.keys())
    if set(keys) == {"front_left", "front", "front_right"}:
        ordered = ["front_left", "front", "front_right"]
        label = "L | Front | R"
    else:
        pref = ["front", "top", "wrist", "wrist_left", "wrist_right"]
        ordered = [k for k in pref if k in ds.images] + [k for k in sorted(keys) if k not in pref]
        label = " | ".join(ordered)

    imgs = [ds.images[k][s_idx, -1].numpy().transpose(1, 2, 0) for k in ordered]
    if len(imgs) == 1:
        return imgs[0], label
    target_h = imgs[0].shape[0]
    aligned = []
    for im in imgs:
        if im.shape[0] != target_h:
            # Simple nearest-neighbor vertical resize for display
            y_idx = np.linspace(0, im.shape[0] - 1, target_h).astype(np.int64)
            im = im[y_idx]
        aligned.append(im)
    return np.concatenate(aligned, axis=1), label


def _plot_rollout_gallery(
    data_dir: Path,
    run_dir: Path,
    baseline_id: str,
    champion_id: str,
    out_path: Path,
) -> None:
    split = "test" if (data_dir / "test.npz").exists() else "val"
    ds = CanonicalActionDataset(data_dir, split)
    base_npz = run_dir / "artifacts" / baseline_id / f"{split}_predictions.npz"
    champ_npz = run_dir / "artifacts" / champion_id / f"{split}_predictions.npz"
    if not base_npz.exists() or not champ_npz.exists():
        return

    base_preds = np.load(base_npz)["pred_trajs"]
    champ_data = np.load(champ_npz)
    champ_preds = champ_data["pred_trajs"]
    champ_probs = champ_data["mode_probs"] if "mode_probs" in champ_data.files else np.ones(champ_preds.shape[:2])

    gt = ds.actions.numpy()
    msk = ds.action_mask.numpy()
    coord_space = str(ds.metadata.get("coord_space", "se2_planar"))
    action_names = ds.metadata.get("action_names", [f"dim_{d}" for d in range(gt.shape[-1])])
    action_unit = str(ds.metadata.get("action_unit", "m" if coord_space == "se2_planar" else "rad"))

    # Pick 4 dynamic / high-motion scenarios
    dyn_scores = []
    for i in range(len(ds)):
        vi = np.where(msk[i])[0]
        if len(vi) > 4:
            if coord_space == "se2_planar":
                end_pt = gt[i, vi[-1], :2]
                score = float(np.abs(end_pt[1]) + 0.15 * np.linalg.norm(end_pt))
            else:
                score = float(np.std(gt[i, vi], axis=0).sum())
            dyn_scores.append((score, i))
    dyn_scores.sort(reverse=True)
    chosen = [idx for _, idx in dyn_scores[:16:4]][:4]
    if len(chosen) < 4:
        chosen = list(range(min(4, len(ds))))

    has_img = len(ds.images) > 0
    if coord_space == "ndof":
        # Pick top-3 active DoFs (e.g. primary arm joints + gripper) to visualize temporal action chunks clearly
        dim_vars = np.var(gt.reshape(-1, gt.shape[-1]), axis=0)
        grip_idx = list(ds.metadata.get("gripper_indices", []))
        non_grip = [d for d in np.argsort(-dim_vars).tolist() if d not in grip_idx]
        plot_dims = non_grip[:2] + (grip_idx[:1] if grip_idx else non_grip[2:3])
        rows = (1 if has_img else 0) + len(plot_dims)
        fig, axes = plt.subplots(rows, 4, figsize=(16, 2.8 * rows), dpi=160)
        if rows == 1:
            axes = axes[None, :]

        t_sec = np.arange(1, gt.shape[1] + 1) * ds.dt
        for col, s_idx in enumerate(chosen):
            row_offset = 0
            if has_img:
                ax_img = axes[0, col]
                im, cam_lbl = _render_sample_cameras(ds, s_idx)
                ax_img.imshow(im)
                ax_img.set_title(f"{ds.sample_ids[s_idx][-14:]} ({cam_lbl})", fontsize=8)
                ax_img.axis("off")
                row_offset = 1

            vi = np.where(msk[s_idx])[0]
            k_modes = champ_preds.shape[1]
            best_prob_k = int(np.argmax(champ_probs[s_idx]))

            for r_i, d_idx in enumerate(plot_dims):
                ax_d = axes[row_offset + r_i, col]
                ax_d.plot(t_sec[vi], gt[s_idx, vi, d_idx], color="#111827", linewidth=2.3, label="Ground Truth", zorder=5)
                ax_d.plot(t_sec[vi], base_preds[s_idx, 0, vi, d_idx], color="#ef4444", linestyle="--", linewidth=1.6, label="W0 Baseline", zorder=4)
                for k in range(k_modes):
                    if k == best_prob_k:
                        ax_d.plot(
                            t_sec[vi],
                            champ_preds[s_idx, k, vi, d_idx],
                            color="#10b981",
                            linewidth=2.1,
                            label=f"Champion ({champion_id[:16]})",
                            zorder=6,
                        )
                    else:
                        ax_d.plot(t_sec[vi], champ_preds[s_idx, k, vi, d_idx], color="#34d399", linewidth=0.9, alpha=0.4, zorder=3)
                d_name = action_names[d_idx] if d_idx < len(action_names) else f"DoF {d_idx}"
                if col == 0:
                    ax_d.set_ylabel(f"{d_name}\n({action_unit})", fontsize=8)
                if r_i == len(plot_dims) - 1:
                    ax_d.set_xlabel("Chunk Horizon (s)", fontsize=8)
                ax_d.grid(True, alpha=0.25)
                if col == 0 and r_i == 0:
                    ax_d.legend(fontsize=7, loc="best")

        fig.suptitle(f"Held-Out ({split.upper()}) {gt.shape[-1]}-DoF Manipulator Action Chunks: Baseline vs Agentic Champion", fontsize=12)
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return

    rows = 2 if has_img else 1
    fig, axes = plt.subplots(rows, 4, figsize=(16, 4.2 * rows), dpi=160)
    if rows == 1:
        axes = axes[None, :]

    for col, s_idx in enumerate(chosen):
        if has_img:
            ax_img = axes[0, col]
            im, cam_lbl = _render_sample_cameras(ds, s_idx)
            ax_img.imshow(im)
            ax_img.set_title(f"Scene {ds.sample_ids[s_idx][-10:]} ({cam_lbl})", fontsize=8.5)
            ax_img.axis("off")

        ax_tr = axes[rows - 1, col]
        if "map" in ds.polylines:
            mp, mm = ds.polylines["map"]
            mp_np = mp[s_idx].numpy()
            mm_np = mm[s_idx].numpy()
            for p_i in range(mp_np.shape[0]):
                if mm_np[p_i].any():
                    pts = mp_np[p_i, mm_np[p_i], :2]
                    ax_tr.plot(pts[:, 0], pts[:, 1], color="#d1d5db", linewidth=0.7, zorder=1)

        if ds.state_seq is not None:
            sm = ds.state_mask[s_idx].numpy() if ds.state_mask is not None else np.ones(ds.state_seq.shape[1], dtype=bool)
            past_xy = ds.state_seq[s_idx].numpy()[sm, :2]
            ax_tr.plot(past_xy[:, 0], past_xy[:, 1], color="#4b5563", linestyle=":", linewidth=1.8, label="Past Ego", zorder=2)

        vi = np.where(msk[s_idx])[0]
        gt_xy = gt[s_idx, vi, :2]
        ax_tr.plot(gt_xy[:, 0], gt_xy[:, 1], color="#111827", linewidth=2.6, label="Ground Truth", zorder=5)

        b_xy = base_preds[s_idx, 0, vi, :2]
        ax_tr.plot(b_xy[:, 0], b_xy[:, 1], color="#ef4444", linestyle="--", linewidth=1.8, label="W0 Baseline", zorder=4)

        k_modes = champ_preds.shape[1]
        best_prob_k = int(np.argmax(champ_probs[s_idx]))
        for k in range(k_modes):
            c_xy = champ_preds[s_idx, k, vi, :2]
            if k == best_prob_k:
                ax_tr.plot(c_xy[:, 0], c_xy[:, 1], color="#10b981", linewidth=2.4, label=f"Champion ({champion_id})", zorder=6)
            else:
                ax_tr.plot(c_xy[:, 0], c_xy[:, 1], color="#34d399", linewidth=1.0, alpha=0.45, zorder=3)

        ax_tr.set_xlabel("Longitudinal X (m)")
        if col == 0:
            ax_tr.set_ylabel("Lateral Y (m)")
        focus_pts = [gt_xy, b_xy] + [champ_preds[s_idx, k, vi, :2] for k in range(k_modes)]
        if ds.state_seq is not None:
            focus_pts.append(past_xy)
        all_xy = np.concatenate(focus_pts, axis=0)
        x_min, y_min = all_xy.min(axis=0) - 8.0
        x_max, y_max = all_xy.max(axis=0) + 8.0
        span = max(x_max - x_min, y_max - y_min, 20.0)
        cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
        ax_tr.set_xlim(cx - 0.5 * span, cx + 0.5 * span)
        ax_tr.set_ylim(cy - 0.5 * span, cy + 0.5 * span)
        ax_tr.set_aspect("equal", adjustable="box")
        ax_tr.grid(True, alpha=0.25)
        if col == 0:
            ax_tr.legend(fontsize=7.5, loc="best")

    fig.suptitle(f"Held-Out ({split.upper()}) Action Trajectory Rollouts: Baseline vs Agentic Champion", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_campaign_report(
    campaign_name: str,
    dataset_profile: dict[str, Any],
    ledger: ExperimentLedger,
    run_dir: Path,
    data_dir: Path,
    report_dir: Path,
    total_campaign_seconds: float = 0.0,
) -> dict[str, Any]:
    report_dir.mkdir(parents=True, exist_ok=True)
    records = ledger.list_all()
    wave_summaries = ledger.get_wave_summaries()
    unit = str(dataset_profile.get("action_unit", "m"))

    neural_succ = [
        r for r in records if r.status == "succeeded" and r.exp_id != "w0_const_vel" and "composite_score" in r.val_metrics
    ]
    cv_rec = ledger.get("w0_const_vel")
    base_rec = ledger.get("w0_neural_baseline") or (neural_succ[0] if neural_succ else None)
    champion = min(neural_succ, key=lambda r: float(r.val_metrics["composite_score"])) if neural_succ else base_rec

    prog_png = report_dir / "ablation_progression.png"
    rollout_png = report_dir / "rollout_gallery.png"
    _plot_ablation_progression(records, prog_png, campaign_name, action_unit=unit)
    if base_rec and champion:
        _plot_rollout_gallery(data_dir, run_dir, base_rec.exp_id, champion.exp_id, rollout_png)
        champ_ckpt = run_dir / "artifacts" / champion.exp_id / "best_model.pt"
        if champ_ckpt.exists():
            shutil.copy2(champ_ckpt, report_dir / "champion_policy.pt")
        (report_dir / "champion_config.yaml").write_text(yaml.safe_dump(champion.config, sort_keys=False))

    lines = [
        f"# Agentic Action-Model Discovery Report: `{campaign_name}`",
        "",
        "## 1. Executive Summary",
        f"- **Dataset**: `{dataset_profile.get('dataset_name')}` — {dataset_profile.get('task_description')}",
        f"- **Action Space**: `{dataset_profile['action_space']['action_dim']}`-DoF x `{dataset_profile['action_space']['horizon_steps']}` steps (`dt={dataset_profile['action_space']['dt_seconds']}s`, unit=`{unit}`)",
        f"- **Splits**: Train={dataset_profile['splits']['train_samples']}, Val={dataset_profile['splits']['val_samples']}, Test={dataset_profile['splits']['test_samples']} (SHA-256 locked, episode-disjoint)",
        f"- **Total Experiments Executed**: {len(records)} ({len(neural_succ)} succeeded neural trials + 1 analytical baseline) in **{total_campaign_seconds:.1f}s**",
    ]

    if cv_rec and base_rec and champion:
        b_comp = float(base_rec.val_metrics["composite_score"])
        c_comp = float(champion.val_metrics["composite_score"])
        rel_gain = (b_comp - c_comp) / max(b_comp, 1e-6) * 100.0
        b_test_ade = float(base_rec.test_metrics.get("ADE", 0.0))
        c_test_ade = float(champion.test_metrics.get("ADE", 0.0))
        c_test_minade = float(champion.test_metrics.get("minADE_6", 0.0))
        lines.extend(
            [
                f"- **Zero-Order / Kinematic Hold Baseline**: Val ADE = `{cv_rec.val_metrics.get('ADE'):.4f} {unit}`, FDE = `{cv_rec.val_metrics.get('FDE'):.4f} {unit}` | Test ADE = `{cv_rec.test_metrics.get('ADE', 0.0):.4f} {unit}`",
                f"- **Wave 0 Naive Neural Baseline (`{base_rec.exp_id}`)**: Val Composite = `{b_comp:.4f} {unit}` (ADE = `{base_rec.val_metrics['ADE']:.4f} {unit}`, FDE = `{base_rec.val_metrics['FDE']:.4f} {unit}`) | Held-out Test ADE = `{b_test_ade:.4f} {unit}`",
                f"- **Winning Agentic Policy (`{champion.exp_id}` — {champion.title})**: Val Composite = **`{c_comp:.4f} {unit}`** (**`{rel_gain:+.1f}%` improvement** over neural baseline), ADE = **`{champion.val_metrics['ADE']:.4f} {unit}`**, minADE@6 = **`{champion.val_metrics['minADE_6']:.4f} {unit}`**, FDE = **`{champion.val_metrics['FDE']:.4f} {unit}`**",
                f"- **Held-Out Test Generalization (`{champion.exp_id}`)**: Test Composite = **`{champion.test_metrics.get('composite_score', 0.0):.4f} {unit}`**, Test ADE = **`{c_test_ade:.4f} {unit}`**, Test minADE@6 = **`{c_test_minade:.4f} {unit}`**, Test FDE = **`{champion.test_metrics.get('FDE', 0.0):.4f} {unit}`**",
            ]
        )

    closed_loop_file = report_dir / "closed_loop_eval.json"
    closed_loop_data = json.loads(closed_loop_file.read_text()) if closed_loop_file.exists() else None
    if closed_loop_data:
        lines.extend(["", "## 2. Closed-Loop MuJoCo Simulator Evaluation"])
        for policy_key, res in closed_loop_data.get("policies", {}).items():
            lines.append(
                f"- **`{policy_key}` ({res.get('exp_id', '')})**: "
                f"Cube Touch = `{res['touch_rate']*100:.1f}%`, "
                f"Cube Lift = `{res['lift_rate']*100:.1f}%`, "
                f"Bimanual Handoff Contact = `{res['transfer_contact_rate']*100:.1f}%`, "
                f"**Full Transfer Success = `{res['success_rate']*100:.1f}%`** "
                f"(Mean Max Stage Reward = `{res['mean_max_reward']:.2f} / 4.0` across {res['num_episodes']} unseen seeds)"
            )

    lines.extend(
        [
            "",
            "## 3. Visual Progression & Rollout Analysis",
            "- `ablation_progression.png`: Validation composite error across all waves and best-so-far frontier.",
            "- `rollout_gallery.png`: Held-out test action-chunk predictions comparing Wave 0 Baseline vs Final Agentic Champion.",
            "",
            "## 4. Wave-by-Wave Scientific Takeaways",
        ]
    )

    for ws in wave_summaries:
        lines.append(f"### Wave {ws['wave']} (`{ws['axis']}`) — Post-Wave Champion: `{ws['champion_exp_id']}`")
        for tk in ws["summary"].get("wave_takeaways", []):
            lines.append(f"- {tk}")
        lines.append("")

    lines.extend(
        [
            "## 5. Full Experiment Leaderboard (Sorted by Locked Val Composite Score)",
            "",
            "| Rank | Exp ID | Wave | Axis | Title | Val Composite | Val ADE | Val minADE@6 | Val FDE | ComfortJerk | Test ADE | Test minADE@6 | Params | Time (s) | Verdict |",
            "|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    ranked = sorted(
        [r for r in records if r.status == "succeeded" and "composite_score" in r.val_metrics],
        key=lambda r: float(r.val_metrics["composite_score"]),
    )
    for rank, r in enumerate(ranked, 1):
        vm = r.val_metrics
        tm = r.test_metrics or {}
        lines.append(
            f"| {rank} | `{r.exp_id}` | {r.wave} | `{r.ablation_axis}` | {r.title} | "
            f"{vm['composite_score']:.4f} | {vm['ADE']:.4f} | {vm['minADE_6']:.4f} | {vm['FDE']:.4f} | "
            f"{vm['ComfortJerk']:.2f} | "
            f"{tm.get('ADE', 0.0):.4f} | {tm.get('minADE_6', 0.0):.4f} | "
            f"{r.num_parameters:,} | {r.wall_time_s:.1f} | {r.decision} |"
        )

    if champion and champion.code_diff:
        lines.extend(
            [
                "",
                "## 6. Winning Policy Diff vs Parent Branch",
                "```diff",
                champion.code_diff[:4000],
                "```",
            ]
        )

    (report_dir / "REPORT.md").write_text("\n".join(lines) + "\n")

    summary_payload = {
        "campaign_name": campaign_name,
        "dataset": dataset_profile.get("dataset_name"),
        "action_unit": unit,
        "total_experiments": len(records),
        "total_campaign_seconds": total_campaign_seconds,
        "constant_velocity_baseline": cv_rec.val_metrics if cv_rec else None,
        "neural_baseline": {
            "exp_id": base_rec.exp_id,
            "val_metrics": base_rec.val_metrics,
            "test_metrics": base_rec.test_metrics,
        }
        if base_rec
        else None,
        "champion": {
            "exp_id": champion.exp_id,
            "title": champion.title,
            "hypothesis": champion.hypothesis,
            "config": champion.config,
            "val_metrics": champion.val_metrics,
            "test_metrics": champion.test_metrics,
        }
        if champion
        else None,
        "closed_loop_eval": closed_loop_data,
    }
    (report_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2))
    return summary_payload
