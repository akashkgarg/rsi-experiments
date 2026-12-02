"""Waymo Open Motion Dataset adapter (saeedrmd/trajectory-prediction-waymo on HuggingFace)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download


REPO_ID = "saeedrmd/trajectory-prediction-waymo"
DT_PAST = 0.4   # 21 steps covering 8.0s history (step ratio 4x vs 10Hz future)
DT_FUT = 0.1    # 60 steps covering 6.0s future @ 10Hz


def prepare_waymo_motion(
    cache_dir: str | Path,
    raw_dir: str | Path | None = None,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """Download and build canonical train/val/test .npz caches for Waymo Motion."""
    out_dir = Path(cache_dir)
    if not force and (out_dir / "train.npz").exists() and (out_dir / "val.npz").exists():
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = Path(
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            local_dir=str(raw_dir) if raw_dir else None,
        )
    )

    pkl_files = sorted(dl_dir.glob("sample_*.pkl"))
    if not pkl_files:
        raise RuntimeError(f"No sample_*.pkl files found in {dl_dir}")

    sample_ids: list[str] = []
    state_seq_list: list[np.ndarray] = []
    state_mask_list: list[np.ndarray] = []
    poly_agents_list: list[np.ndarray] = []
    poly_agents_mask_list: list[np.ndarray] = []
    poly_map_list: list[np.ndarray] = []
    poly_map_mask_list: list[np.ndarray] = []
    actions_list: list[np.ndarray] = []
    action_mask_list: list[np.ndarray] = []
    focal_idx_list: list[int] = []
    pos0_list: list[np.ndarray] = []
    vel0_list: list[np.ndarray] = []
    speed0_list: list[float] = []
    yaw0_list: list[float] = []

    for pkl_path in pkl_files:
        with pkl_path.open("rb") as f:
            s = pickle.load(f)

        obj_trajs = np.asarray(s["obj_trajs"], dtype=np.float32)          # (32, 21, 2)
        obj_mask = np.asarray(s["obj_trajs_mask"], dtype=np.float32) > 0.5  # (32, 21)
        map_poly = np.asarray(s["map_polylines"], dtype=np.float32)       # (128, 20, 2)
        map_mask = np.asarray(s["map_polylines_mask"], dtype=np.float32) > 0.5  # (128, 20)
        gt_trajs = np.asarray(s["center_gt_trajs"], dtype=np.float32)     # (60, 2)
        gt_mask = np.asarray(s["center_gt_trajs_mask"], dtype=np.float32) > 0.5  # (60,)
        ti = int(s.get("track_index_to_predict", 0))

        if not gt_mask.any():
            continue

        # Ensure focal agent is placed at slot 0 of poly_agents for consistent ordering
        if ti != 0 and 0 <= ti < obj_trajs.shape[0]:
            obj_trajs = obj_trajs.copy()
            obj_mask = obj_mask.copy()
            obj_trajs[[0, ti]] = obj_trajs[[ti, 0]]
            obj_mask[[0, ti]] = obj_mask[[ti, 0]]
            ti = 0

        ego_past = obj_trajs[0]       # (21, 2)
        ego_past_mask = obj_mask[0]   # (21,)

        # Estimate initial position, velocity, speed, and heading from valid past history
        valid_t = np.where(ego_past_mask)[0]
        if len(valid_t) >= 2:
            t_last, t_prev = valid_t[-1], valid_t[-2]
            pos0 = ego_past[t_last]
            dt_step = max((t_last - t_prev) * DT_PAST, 1e-3)
            vel0 = (ego_past[t_last] - ego_past[t_prev]) / dt_step
        elif len(valid_t) == 1:
            pos0 = ego_past[valid_t[-1]]
            vel0 = np.zeros(2, dtype=np.float32)
        else:
            pos0 = np.zeros(2, dtype=np.float32)
            vel0 = np.zeros(2, dtype=np.float32)

        speed0 = float(np.linalg.norm(vel0))
        yaw0 = float(np.arctan2(vel0[1], vel0[0])) if speed0 > 0.1 else 0.0

        # Enrich focal state_seq with velocity finite differences [x, y, vx, vy]
        vel_seq = np.zeros_like(ego_past)
        vel_seq[1:] = (ego_past[1:] - ego_past[:-1]) / DT_PAST
        vel_seq[0] = vel_seq[1]
        vel_seq[~ego_past_mask] = 0.0
        ego_state = np.concatenate([ego_past, vel_seq], axis=-1).astype(np.float32)  # (21, 4)

        sample_ids.append(pkl_path.stem)
        state_seq_list.append(ego_state)
        state_mask_list.append(ego_past_mask)
        poly_agents_list.append(obj_trajs)
        poly_agents_mask_list.append(obj_mask)
        poly_map_list.append(map_poly)
        poly_map_mask_list.append(map_mask)
        actions_list.append(gt_trajs)
        action_mask_list.append(gt_mask)
        focal_idx_list.append(ti)
        pos0_list.append(pos0.astype(np.float32))
        vel0_list.append(vel0.astype(np.float32))
        speed0_list.append(speed0)
        yaw0_list.append(yaw0)

    n_total = len(sample_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    n_val = max(100, int(0.15 * n_total))
    n_test = max(100, int(0.15 * n_total))
    n_train = n_total - n_val - n_test

    splits = {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }

    all_arrays: dict[str, Any] = {
        "sample_id": np.array(sample_ids),
        "state_seq": np.stack(state_seq_list, axis=0),
        "state_mask": np.stack(state_mask_list, axis=0),
        "poly_agents": np.stack(poly_agents_list, axis=0),
        "poly_agents_mask": np.stack(poly_agents_mask_list, axis=0),
        "poly_map": np.stack(poly_map_list, axis=0),
        "poly_map_mask": np.stack(poly_map_mask_list, axis=0),
        "actions": np.stack(actions_list, axis=0),
        "action_mask": np.stack(action_mask_list, axis=0),
        "ctx_focal_idx": np.array(focal_idx_list, dtype=np.int64),
        "ego_pos0": np.stack(pos0_list, axis=0),
        "ego_vel0": np.stack(vel0_list, axis=0),
        "ego_speed0": np.array(speed0_list, dtype=np.float32),
        "ego_yaw0": np.array(yaw0_list, dtype=np.float32),
    }

    for split_name, idx in splits.items():
        split_dict = {k: v[idx] for k, v in all_arrays.items()}
        np.savez_compressed(out_dir / f"{split_name}.npz", **split_dict)

    metadata = {
        "dataset_name": "waymo_motion",
        "source_repo": REPO_ID,
        "description": "Waymo Open Motion multi-agent + HD lane polyline 6.0s (60-step @ 10Hz) trajectory action prediction",
        "dt": DT_FUT,
        "dt_past": DT_PAST,
        "num_total": n_total,
        "splits": {k: int(len(v)) for k, v in splits.items()},
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return out_dir
