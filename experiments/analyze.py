"""Summarize NEXT_STEPS experiment outputs into JSON + Markdown under reports/next_steps/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "runs" / "next_steps"
REPORT = REPO / "reports" / "next_steps"


def mean_sd(xs: list[float]) -> str:
    a = np.asarray(xs, dtype=float)
    return f"{a.mean():.4f} ± {a.std(ddof=1):.4f}" if len(a) > 1 else f"{a.mean():.4f}"


def multiseed() -> tuple[dict[str, Any], list[str]]:
    data: dict[str, Any] = {}
    lines = [
        "## Multi-seed reruns",
        "",
        "Each row retrains the saved config with seeds 1–5 under the same 180 s budget, one job per GPU. "
        "The original seed-42 value comes from the campaign. Values are test composite error (mean ± sample SD).",
        "",
        "| Benchmark | Model | Seed 42 (campaign) | Seeds 1–5 test composite | Seeds 1–5 val composite | Epochs completed | Reduction vs baseline (mean of seeds 1–5) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for bench_dir in sorted((OUT / "multiseed").glob("*")):
        bench = bench_dir.name
        summary = json.loads((REPO / "reports" / bench / "summary.json").read_text())
        rows = {}
        for role in ("neural_baseline", "champion"):
            exp_id = summary[role]["exp_id"]
            runs = [json.loads(p.read_text()) for p in sorted((bench_dir / exp_id).glob("seed_*/train_summary.json"))]
            if not runs:
                continue
            test = [r["test_metrics"]["composite_score"] for r in runs]
            val = [r["val_metrics"]["composite_score"] for r in runs]
            epochs = [r["epochs_completed"] for r in runs]
            rows[role] = {
                "exp_id": exp_id,
                "seed42_test": summary[role]["test_metrics"]["composite_score"],
                "test": test,
                "val": val,
                "epochs": epochs,
                "configured_epochs": runs[0]["config"]["training"]["epochs"],
            }
        data[bench] = rows
        base_mean = np.mean(rows["neural_baseline"]["test"]) if "neural_baseline" in rows else None
        for role, r in rows.items():
            red = "—"
            if role == "champion" and base_mean:
                red = f"{100 * (1 - np.mean(r['test']) / base_mean):.1f}%"
            lines.append(
                f"| {bench} | {'baseline' if role == 'neural_baseline' else 'selected'} `{r['exp_id']}` | "
                f"{r['seed42_test']:.4f} | {mean_sd(r['test'])} | {mean_sd(r['val'])} | "
                f"{min(r['epochs'])}–{max(r['epochs'])} of {r['configured_epochs']} | {red} |"
            )
    return data, lines


def aloha() -> tuple[dict[str, Any], list[str]]:
    rows = []
    for d in sorted((OUT / "aloha_cube").glob("*")):
        res_p = d / "result.json"
        if not res_p.exists():
            continue
        res = json.loads(res_p.read_text())
        ts = json.loads((REPO / "runs" / "aloha_transfer_cube" / "artifacts" / d.name / "train_summary.json").read_text())
        rows.append({"exp_id": d.name, "val_composite": ts["val_metrics"]["composite_score"], **res["sets"]})

    lines = [
        "## ALOHA: does the policy respond to the cube?",
        "",
        "The arm always starts at the same pose, so at step 0 the only input that differs between episodes "
        "is the camera image. Grid = 25 cube positions on a 5×5 lattice over the spawn range "
        "(x 0–0.2 m, y 0.4–0.6 m). Dev = 20 spawns from seeds 2000–2019, disjoint from the original test seeds 1000–1019. "
        "Replanning every 35 steps, as in the saved evaluation.",
        "",
    ]

    # Historical pre-fix numbers from the stale worktree evaluator (zero-batch init) on seeds 1000–1019.
    prefix_zero_init = {
        "w0_neural_baseline": {"lifted": 3, "transferred": 1, "max_rewards": [0, 0, 0, 4, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0]},
        "w2_4_w2_resnet18_film": {"lifted": 4, "transferred": 0, "max_rewards": [1, 0, 1, 0, 1, 2, 1, 2, 0, 1, 0, 2, 0, 1, 2, 1, 0, 1, 0, 0]},
        "w3_6_w3_wta_cheb_k6": {"lifted": 10, "transferred": 0, "max_rewards": [0, 1, 2, 2, 2, 0, 2, 2, 2, 2, 0, 2, 0, 0, 0, 0, 1, 2, 2, 0]},
        "w4_2_w4_cheb_d6_temporal_conv": {"lifted": 5, "transferred": 1, "max_rewards": [0, 1, 0, 1, 2, 0, 0, 4, 2, 0, 0, 0, 2, 0, 1, 0, 2, 0, 0, 0]},
    }

    orig = [r for r in rows if "orig_test_seeds" in r]
    lines += [
        "### Pre-fix vs. corrected evaluation on the original 20 test seeds",
        "",
        "Only the baseline matched the original saved rollouts. Every ALOHA model from `w1_8` on uses "
        "`custom_input_transform`, whose feature normalizer (`_FEAT` in each worktree's `custom_modules.py`) is a "
        "module-level global, so its mean/std are not in `best_model.pt`; they are fitted on the first batch the "
        "process sees. Training fits them on the first training batch. The original `closed_loop_eval.json` was "
        "produced by each worktree's older copy of `aloha_mujoco_eval.py`, which materialized the model with a "
        "single all-zeros sample; with batch size 1 the fit is skipped (mean 0, std 1). Initializing with the "
        "first training batch — as the fixed repo evaluator does — reproduces each checkpoint's saved validation "
        "predictions exactly (max abs difference 0.0). With the zero-sample initialization, validation composite "
        "error rises from 0.209 to 0.323 (`w4_2`), 0.220 to 0.292 (`w3_6`), and 0.226 to 0.327 (`w2_4`).",
        "",
        "| Model | Lifted (pre-fix zero-init) | Lifted (corrected) | Transferred (pre-fix) | Transferred (corrected) | Per-seed rewards unchanged |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for r in orig:
        s = prefix_zero_init.get(r["exp_id"])
        o = r["orig_test_seeds"]
        if s is None:
            continue
        same = s["max_rewards"] == o["max_rewards"]
        lines.append(
            f"| `{r['exp_id']}` | {s['lifted']}/20 | {o['lifted']}/20 | "
            f"{s['transferred']}/20 | {o['transferred']}/20 | {'yes' if same else 'no'} |"
        )

    lines += [
        "",
        "### Matched cube grid and swap probes (all checkpoints)",
        "",
        "Image swap = mean change in the arm command chunk (radians, mean over time of the L2 norm over 12 arm joints) "
        "when the camera image is replaced by one from another episode at the same time step. "
        "State swap = the same when the 8-step arm-state history is replaced instead. "
        "At step 0 all state histories are identical, so the state swap is zero by construction. "
        "Rank corr = Spearman correlation between pairwise cube distance and pairwise first-command distance on the grid.",
        "",
        "| Model | Val composite | Grid lift | Grid transfer | Dev lift | Dev transfer | Rank corr (grid) | Image swap @0 | Image swap @70 | State swap @70 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda r: r["val_composite"]):
        g, dv = r["grid"], r["dev"]
        p0 = g["probes"].get("0", {})
        p70 = g["probes"].get("70", {})
        lines.append(
            f"| `{r['exp_id']}` | {r['val_composite']:.4f} | {g['lifted']}/25 | {g['transferred']}/25 | "
            f"{dv['lifted']}/20 | {dv['transferred']}/20 | {g['cube_command_rank_corr']:.2f} | "
            f"{p0.get('image_swap_arm', float('nan')):.4f} | {p70.get('image_swap_arm', float('nan')):.4f} | "
            f"{p70.get('state_swap_arm', float('nan')):.4f} |"
        )

    def corr(score_key: str, outcome: str, sign: float = 1.0) -> tuple[float, float]:
        xs = np.array([sign * score_key_fn(r, score_key) for r in rows])
        ys = np.array([r["dev"][outcome] for r in rows])
        res = spearmanr(xs, ys)
        return float(res.statistic), float(res.pvalue)

    def score_key_fn(r: dict[str, Any], key: str) -> float:
        if key == "neg_val_composite":
            return -r["val_composite"]
        if key == "dev_rank_corr":
            return r["dev"]["cube_command_rank_corr"]
        if key == "dev_image_swap_0":
            return r["dev"]["probes"]["0"]["image_swap_arm"]
        raise KeyError(key)

    corr_rows = {}
    lines += [
        "",
        "### Do offline scores predict rollout success? (dev spawns, across checkpoints)",
        "",
        f"Spearman correlation across {len(rows)} checkpoints. Scores are computed from step-0 images only "
        "(no rollout outcome); outcomes are counts on the 20 dev spawns. Higher score should mean better.",
        "",
        "| Offline score | vs dev lift (ρ, p) | vs dev touch (ρ, p) |",
        "|---|---:|---:|",
    ]
    for key, label in (
        ("neg_val_composite", "− validation composite error"),
        ("dev_rank_corr", "Cube–command rank correlation (dev)"),
        ("dev_image_swap_0", "Step-0 image-swap sensitivity (dev)"),
    ):
        lift = corr(key, "lifted")
        touch = corr(key, "touched")
        corr_rows[key] = {"lift": lift, "touch": touch}
        lines.append(f"| {label} | {lift[0]:+.2f} (p={lift[1]:.3f}) | {touch[0]:+.2f} (p={touch[1]:.3f}) |")

    return {"checkpoints": rows, "offline_score_correlations": corr_rows}, lines


def _relpath(val: Any) -> Any:
    if isinstance(val, str):
        p = Path(val)
        if p.is_absolute():
            try:
                return str(p.relative_to(REPO))
            except ValueError:
                return val
    return val


def libero() -> tuple[dict[str, Any], list[str]]:
    runs = []
    for p in sorted((OUT / "libero_residual").glob("*/*/summary.json")):
        s = json.loads(p.read_text())
        if isinstance(s.get("args"), dict):
            s["args"] = {k: _relpath(v) for k, v in s["args"].items()}
        runs.append({**s, "base_exp": p.parent.parent.name, "variant": p.parent.name})
    lines = [
        "## LIBERO: frozen base vs base + learned correction",
        "",
        "The head is trained on `demonstrated − base top-1 command` over training episodes and selected by "
        "validation ADE of the composed policy. Both columns are single predictions, so composite = ADE. "
        "Translation / rotation / gripper are mean L2 errors in the normalized command units, reported separately. "
        "No LIBERO simulator is installed here, so these are offline results only.",
        "",
    ]
    data: dict[str, Any] = {"runs": runs, "by_base": {}}
    for base in sorted({r["base_exp"] for r in runs}):
        rs = [r for r in runs if r["base_exp"] == base]
        best = min(rs, key=lambda r: r["composed"]["val"]["ADE"])
        base_test = rs[0]["base"]["test"]
        comp_test = [r["composed"]["test"] for r in rs]
        data["by_base"][base] = {"selected_variant": best["variant"], "base_test": base_test, "selected_test": best["composed"]["test"]}
        lines += [
            f"### Base `{base}`",
            "",
            f"Train residual mean L2 {rs[0]['base_residual_mean_l2']['train']:.3f} vs val "
            f"{rs[0]['base_residual_mean_l2']['val']:.3f}: the base fits its own training episodes more closely, "
            "so the head sees smaller corrections in training than it needs on held-out episodes.",
            "",
            "| Policy (test split) | ADE | FDE | Translation | Rotation | Gripper | ComfortJerk |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        def row(label: str, m: dict[str, Any]) -> str:
            return (
                f"| {label} | {m['ADE']:.4f} | {m['FDE']:.4f} | {m['translation_mean_l2']:.4f} | "
                f"{m['rotation_mean_l2']:.4f} | {m['gripper_mean_l2']:.4f} | {m['ComfortJerk']:.1f} |"
            )
        lines.append(row("Frozen base (top-1)", base_test))
        lines.append(row(f"Base + correction, val-selected (`{best['variant']}`)", best["composed"]["test"]))
        ade = [m["ADE"] for m in comp_test]
        jerk = [m["ComfortJerk"] for m in comp_test]
        lines.append(
            f"| All {len(rs)} variants (mean ± SD) | {mean_sd(ade)} | — | — | — | — | {np.mean(jerk):.1f} ± {np.std(jerk, ddof=1):.1f} |"
        )
        lines.append("")
    return data, lines


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    ms, ms_lines = multiseed()
    al, al_lines = aloha()
    lb, lb_lines = libero()
    (REPORT / "results.json").write_text(json.dumps({"multiseed": ms, "aloha": al, "libero": lb}, indent=2))
    md = ["# NEXT_STEPS experiments: results", ""] + al_lines + [""] + lb_lines + [""] + ms_lines + [""]
    (REPORT / "REPORT.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
