"""Immutable evaluation module.

IMPORTANT: The RSI Orchestrator verifies the SHA-256 hash of both this file and
the ground-truth validation/test .npz files before recording any experiment result.
Agents inside experiment worktrees cannot alter evaluation metrics or splits.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from rsi_action.data.schema import CanonicalActionDataset, compute_split_sha256


def evaluator_code_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def evaluate_predictions(
    pred_trajs: np.ndarray,
    gt_trajs: np.ndarray,
    gt_mask: np.ndarray,
    dt: float = 0.1,
    mode_probs: np.ndarray | None = None,
    miss_threshold_m: float = 2.0,
) -> dict[str, float]:
    """Evaluate unimodal or multimodal action trajectory predictions.

    Args:
        pred_trajs: [N, T, D] or [N, K, T, D] predicted action sequences.
        gt_trajs:   [N, T, D] ground-truth action sequences.
        gt_mask:    [N, T] boolean validity mask.
        dt:         timestep in seconds.
        mode_probs: optional [N, K] mode probabilities or unnormalized logits.
    """
    gt = np.asarray(gt_trajs, dtype=np.float64)
    mask = np.asarray(gt_mask, dtype=bool)
    preds = np.asarray(pred_trajs, dtype=np.float64)

    if preds.ndim == 3:
        preds = preds[:, None, :, :]  # [N, 1, T, D]
    if preds.ndim != 4:
        raise ValueError(f"Expected pred_trajs with shape [N, T, D] or [N, K, T, D], got {preds.shape}")

    n_samples, num_modes, t_steps, d_act = preds.shape
    if gt.shape != (n_samples, t_steps, d_act):
        raise ValueError(f"Prediction shape {preds.shape} incompatible with ground truth {gt.shape}")

    if not np.isfinite(preds).all():
        raise ValueError("Predictions contain NaN or Inf values")

    # Select top-1 mode per sample according to mode_probs (or mode 0 if uniform/omitted)
    if mode_probs is not None and num_modes > 1:
        probs = np.asarray(mode_probs, dtype=np.float64)
        top1_idx = np.argmax(probs, axis=-1)  # [N]
    else:
        top1_idx = np.zeros(n_samples, dtype=np.int64)

    # Cap K at 6 for standardized Waymo minADE@6 / minFDE@6 comparison
    if num_modes > 6:
        if mode_probs is not None:
            top6_idx = np.argsort(-np.asarray(mode_probs), axis=-1)[:, :6]
            preds_k6 = np.take_along_axis(preds, top6_idx[:, :, None, None], axis=1)
        else:
            preds_k6 = preds[:, :6]
    else:
        preds_k6 = preds

    # Stepwise Euclidean action error: [N, K, T]
    diff_all = preds - gt[:, None, :, :]
    l2_all = np.linalg.norm(diff_all, axis=-1)

    diff_k6 = preds_k6 - gt[:, None, :, :]
    l2_k6 = np.linalg.norm(diff_k6, axis=-1)

    ade_top1_list: list[float] = []
    fde_top1_list: list[float] = []
    ade_short_list: list[float] = []
    min_ade6_list: list[float] = []
    min_fde6_list: list[float] = []
    misses: list[float] = []
    lon_err_list: list[float] = []
    lat_err_list: list[float] = []
    jerk_list: list[float] = []

    short_steps = max(1, t_steps // 3)

    for i in range(n_samples):
        valid_idx = np.where(mask[i])[0]
        if len(valid_idx) == 0:
            continue
        last_t = valid_idx[-1]
        best1 = int(top1_idx[i])

        # Top-1 single-action execution metrics
        ade1 = float(l2_all[i, best1, valid_idx].mean())
        fde1 = float(l2_all[i, best1, last_t])
        ade_top1_list.append(ade1)
        fde_top1_list.append(fde1)

        short_valid = valid_idx[valid_idx < short_steps]
        if len(short_valid) > 0:
            ade_short_list.append(float(l2_all[i, best1, short_valid].mean()))

        if d_act >= 2:
            lon_err_list.append(float(np.abs(diff_all[i, best1, valid_idx, 0]).mean()))
            lat_err_list.append(float(np.abs(diff_all[i, best1, valid_idx, 1]).mean()))

        # Multimodal K<=6 metrics (pick mode with lowest ADE across valid horizon)
        mode_ades = l2_k6[i, :, valid_idx].mean(axis=0) if valid_idx.ndim > 1 else l2_k6[i][:, valid_idx].mean(axis=-1)
        best_k = int(np.argmin(mode_ades))
        min_ade = float(mode_ades[best_k])
        min_fde = float(l2_k6[i, best_k, last_t])
        min_ade6_list.append(min_ade)
        min_fde6_list.append(min_fde)
        misses.append(1.0 if min_fde > miss_threshold_m else 0.0)

        # Physical smoothness: mean jerk magnitude (3rd derivative) on contiguous prefix
        if t_steps >= 4 and mask[i, :4].all():
            contig_end = int(np.argmin(mask[i])) if not mask[i].all() else t_steps
            if contig_end >= 4:
                traj1 = preds[i, best1, :contig_end]
                jerk = np.diff(traj1, n=3, axis=0) / max(dt**3, 1e-6)
                jerk_list.append(float(np.linalg.norm(jerk, axis=-1).mean()))

    ade = float(np.mean(ade_top1_list))
    fde = float(np.mean(fde_top1_list))
    min_ade6 = float(np.mean(min_ade6_list))
    min_fde6 = float(np.mean(min_fde6_list))
    miss_rate = float(np.mean(misses))
    ade_short = float(np.mean(ade_short_list)) if ade_short_list else ade
    comfort_jerk = float(np.mean(jerk_list)) if jerk_list else 0.0

    # Primary composite objective: rewards both accurate top-1 execution and multimodal coverage
    composite_score = 0.5 * ade + 0.5 * min_ade6

    return {
        "composite_score": round(composite_score, 5),
        "ADE": round(ade, 5),
        "FDE": round(fde, 5),
        "minADE_6": round(min_ade6, 5),
        "minFDE_6": round(min_fde6, 5),
        "MissRate_2m": round(miss_rate, 5),
        "ADE_short": round(ade_short, 5),
        "LonError": round(float(np.mean(lon_err_list)), 5) if lon_err_list else 0.0,
        "LatError": round(float(np.mean(lat_err_list)), 5) if lat_err_list else 0.0,
        "ComfortJerk": round(comfort_jerk, 4),
        "num_modes": int(num_modes),
    }


def evaluate_prediction_file(
    pred_npz_path: str | Path,
    cache_dir: str | Path,
    split: str = "val",
    expected_split_sha256: str | None = None,
) -> dict[str, Any]:
    """Load saved predictions from a trial worktree and verify ground-truth split integrity."""
    actual_sha = compute_split_sha256(cache_dir, split=split)
    if expected_split_sha256 is not None and actual_sha != expected_split_sha256:
        raise RuntimeError(
            f"TAMPER DETECTED: {split}.npz SHA-256 mismatch ({actual_sha} != {expected_split_sha256})"
        )

    ds = CanonicalActionDataset(cache_dir, split=split)
    pred_data = np.load(pred_npz_path, allow_pickle=False)
    pred_trajs = pred_data["pred_trajs"]
    mode_probs = pred_data["mode_probs"] if "mode_probs" in pred_data.files else None

    metrics = evaluate_predictions(
        pred_trajs=pred_trajs,
        gt_trajs=ds.actions.numpy(),
        gt_mask=ds.action_mask.numpy(),
        dt=ds.dt,
        mode_probs=mode_probs,
    )
    metrics["split"] = split
    metrics["split_sha256"] = actual_sha
    metrics["evaluator_sha256"] = evaluator_code_sha256()
    return metrics
