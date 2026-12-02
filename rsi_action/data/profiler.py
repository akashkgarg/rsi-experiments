"""Automated dataset profiler that summarizes modalities, kinematics, and inductive bias cues."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rsi_action.data.schema import CanonicalActionDataset, compute_split_sha256


def profile_dataset(cache_dir: str | Path) -> dict[str, Any]:
    """Inspect a canonicalized dataset cache and emit a rich structured profile for agents."""
    cache_path = Path(cache_dir)
    train_ds = CanonicalActionDataset(cache_path, "train")
    val_ds = CanonicalActionDataset(cache_path, "val")
    test_exists = (cache_path / "test.npz").exists()
    test_ds = CanonicalActionDataset(cache_path, "test") if test_exists else None

    actions = train_ds.actions.numpy()  # [N, T_fut, D_act]
    action_mask = train_ds.action_mask.numpy()  # [N, T_fut]
    dt = train_ds.dt
    n_train, t_fut, d_act = actions.shape

    valid_actions = actions[action_mask]
    endpoint_list = []
    path_lengths = []
    vel_norms = []
    acc_norms = []
    heading_changes = []

    for i in range(n_train):
        m = action_mask[i]
        valid_idx = np.where(m)[0]
        if len(valid_idx) == 0:
            continue
        last_idx = valid_idx[-1]
        endpoint_list.append(actions[i, last_idx])
        if d_act >= 2 and len(valid_idx) >= 3:
            coord_space = str(train_ds.metadata.get("coord_space", "se2_planar"))
            traj = actions[i, : last_idx + 1, :2] if coord_space == "se2_planar" else actions[i, : last_idx + 1]
            diffs = np.diff(traj, axis=0)
            seg_len = np.linalg.norm(diffs, axis=-1)
            path_lengths.append(float(seg_len.sum()))
            vels = diffs / max(dt, 1e-4)
            vel_norms.extend(np.linalg.norm(vels, axis=-1).tolist())
            accs = np.diff(vels, axis=0) / max(dt, 1e-4)
            acc_norms.extend(np.linalg.norm(accs, axis=-1).tolist())
            if coord_space == "se2_planar":
                yaw_0 = np.arctan2(diffs[0, 1], diffs[0, 0] + 1e-8)
                yaw_end = np.arctan2(diffs[-1, 1], diffs[-1, 0] + 1e-8)
                dyaw = np.arctan2(np.sin(yaw_end - yaw_0), np.cos(yaw_end - yaw_0))
                heading_changes.append(float(np.abs(dyaw)))

    endpoints = np.stack(endpoint_list, axis=0) if endpoint_list else np.zeros((1, d_act))

    # Quantify spatial spread / multimodality of future action endpoints
    lateral_std = float(np.std(endpoints[:, 1])) if d_act >= 2 else 0.0
    longitudinal_std = float(np.std(endpoints[:, 0]))

    modalities: dict[str, Any] = {}
    if train_ds.state_seq is not None:
        s = train_ds.state_seq.numpy()
        sm = train_ds.state_mask.numpy() if train_ds.state_mask is not None else np.ones(s.shape[:2], dtype=bool)
        modalities["state_seq"] = {
            "shape_per_sample": list(s.shape[1:]),
            "valid_fraction": round(float(sm.mean()), 4),
            "feature_means": [round(float(x), 4) for x in s[sm].mean(axis=0).tolist()],
            "feature_stds": [round(float(x), 4) for x in s[sm].std(axis=0).tolist()],
        }

    if train_ds.polylines:
        modalities["polylines"] = {}
        for name, (pts, msk) in train_ds.polylines.items():
            modalities["polylines"][name] = {
                "shape_per_sample": list(pts.shape[1:]),
                "valid_point_fraction": round(float(msk.float().mean().item()), 4),
                "active_polylines_per_sample_mean": round(
                    float(msk.any(dim=-1).float().sum(dim=-1).mean().item()), 2
                ),
            }

    if train_ds.images:
        modalities["images"] = {}
        for cam, img in train_ds.images.items():
            modalities["images"][cam] = {
                "shape_per_sample": list(img.shape[1:]),
                "dtype": str(img.dtype),
            }

    if train_ds.context:
        modalities["context"] = {}
        for cname, cval in train_ds.context.items():
            info: dict[str, Any] = {"shape_per_sample": list(cval.shape[1:]), "dtype": str(cval.dtype)}
            if cval.dtype == train_ds.actions.dtype:
                info["mean"] = round(float(cval.mean().item()), 4)
            else:
                uniq, counts = np.unique(cval.numpy(), return_counts=True)
                info["class_distribution"] = {str(int(u)): int(c) for u, c in zip(uniq, counts)}
            modalities["context"][cname] = info

    # Constant-velocity / zero-hold analytical baseline on val split for immediate reference
    cv_ade_list = []
    cv_fde_list = []
    if "pos0" in val_ds.ego_kinematics and "vel0" in val_ds.ego_kinematics and d_act >= 2:
        pos0 = val_ds.ego_kinematics["pos0"].numpy()  # [N_val, D_k]
        vel0 = val_ds.ego_kinematics["vel0"].numpy()  # [N_val, D_k]
        d_k = min(pos0.shape[-1], d_act)
        t_grid = (np.arange(1, t_fut + 1, dtype=np.float32) * dt)[None, :, None]
        cv_pred = pos0[:, None, :d_k] + vel0[:, None, :d_k] * t_grid
        gt_val = val_ds.actions.numpy()[:, :, :d_k]
        msk_val = val_ds.action_mask.numpy()
        l2 = np.linalg.norm(cv_pred - gt_val, axis=-1)
        for i in range(len(val_ds)):
            vi = np.where(msk_val[i])[0]
            if len(vi) > 0:
                cv_ade_list.append(float(l2[i, vi].mean()))
                cv_fde_list.append(float(l2[i, vi[-1]]))

    coord_space = str(train_ds.metadata.get("coord_space", "se2_planar"))
    profile = {
        "dataset_name": train_ds.metadata.get("dataset_name", cache_path.name),
        "task_description": train_ds.metadata.get("description", "Action trajectory prediction"),
        "coord_space": coord_space,
        "action_unit": train_ds.metadata.get("action_unit", "m" if coord_space == "se2_planar" else "rad"),
        "splits": {
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "test_samples": len(test_ds) if test_ds is not None else 0,
            "val_sha256": compute_split_sha256(cache_path, "val"),
            "test_sha256": compute_split_sha256(cache_path, "test") if test_exists else None,
        },
        "action_space": {
            "horizon_steps": t_fut,
            "action_dim": d_act,
            "dt_seconds": dt,
            "horizon_seconds": round(t_fut * dt, 2),
            "valid_step_fraction": round(float(action_mask.mean()), 4),
            "target_min": [round(float(x), 4) for x in valid_actions.min(axis=0).tolist()],
            "target_max": [round(float(x), 4) for x in valid_actions.max(axis=0).tolist()],
            "endpoint_mean": [round(float(x), 4) for x in endpoints.mean(axis=0).tolist()],
            "endpoint_std": [round(float(x), 4) for x in endpoints.std(axis=0).tolist()],
            "lateral_endpoint_std_m": round(lateral_std, 4),
            "longitudinal_endpoint_std_m": round(longitudinal_std, 4),
            "mean_path_length_m": round(float(np.mean(path_lengths)), 4) if path_lengths else None,
            "speed_quantiles_mps": (
                {
                    "p10": round(float(np.percentile(vel_norms, 10)), 3),
                    "p50": round(float(np.percentile(vel_norms, 50)), 3),
                    "p90": round(float(np.percentile(vel_norms, 90)), 3),
                }
                if vel_norms
                else None
            ),
            "accel_p90_mps2": round(float(np.percentile(acc_norms, 90)), 3) if acc_norms else None,
            "turning_fraction_gt_15deg": (
                round(float(np.mean(np.array(heading_changes) > np.deg2rad(15.0))), 4) if heading_changes else None
            ),
        },
        "input_modalities": modalities,
        "kinematic_constant_velocity_val_baseline": (
            {
                "ADE": round(float(np.mean(cv_ade_list)), 4),
                "FDE": round(float(np.mean(cv_fde_list)), 4),
            }
            if cv_ade_list
            else None
        ),
        "recommended_ablation_cues": _infer_cues(
            modalities, t_fut, d_act, coord_space, lateral_std, heading_changes
        ),
    }

    out_path = cache_path / "dataset_profile.json"
    out_path.write_text(json.dumps(profile, indent=2))
    return profile


def _infer_cues(
    modalities: dict[str, Any],
    t_fut: int,
    d_act: int,
    coord_space: str,
    lateral_std: float,
    heading_changes: list[float],
) -> list[str]:
    cues: list[str] = []
    if coord_space == "ndof":
        cues.append(
            f"{d_act}-DoF robot manipulation action chunking (`coord_space=ndof`): ablate joint-residual chunking (`ego_center_origin: true` vs `false`), proprioceptive velocity/Fourier state features, multi-camera fusion (workspace + wrist views if available), FiLM conditioning on task/proprioception, and smooth Chebyshev/Flow-Matching/Multimodal-WTA action chunks."
        )
    if "polylines" in modalities:
        cues.append(
            "Dataset contains structured multi-entity polylines (agents/map): ablate ego-centric SE(2) frame normalization, polyline vector differences, PointNet vs Cross-Attention/Transformer fusion."
        )
    if "images" in modalities:
        cues.append(
            "Dataset contains camera images: ablate multi-camera fusion vs front-only, image resolution/horizon crop, pretrained ConvNeXt/ResNet/ViT backbones, and FiLM/Cross-Attention conditioning with ego kinematics & intent."
        )
    if t_fut >= 15:
        cues.append(
            f"Long {t_fut}-step action horizon: smooth low-dimensional trajectory parameterizations (Chebyshev/Bezier basis, cumulative velocity deltas, kinematic bicycle rollout) can strongly regularize high-frequency jitter."
        )
    if lateral_std > 2.0 or (heading_changes and float(np.mean(np.array(heading_changes) > 0.25)) > 0.15):
        cues.append(
            "Significant lateral variance and turning maneuvers: unimodal L2/Huber regression suffers mode-averaging; ablate Multimodal K-head Winner-Takes-All (MTP) and Flow Matching heads."
        )
    return cues
