"""LeRobot Parquet+Image adapters for multi-DoF robot manipulator benchmarks.

Supports:
1. `aloha_transfer_cube` (`lerobot/aloha_sim_transfer_cube_human_image`):
   14-DoF bimanual ViperX 300s arms (6 revolute joints + gripper x 2) + overhead RGB (`top`) @ 50Hz.
2. `libero_spatial` (`lerobot/libero_spatial_image`):
   7-DoF Franka Panda arm (6-DoF EEF delta + gripper) + dual RGB (`front` workspace + `wrist` eye-in-hand)
   + 8-D proprioceptive state + 10 discrete spatial task intents @ 10Hz.

All splits (`train`, `val`, `test`) are strictly disjoint by `episode_index` so neighboring frames from
the same demonstration trajectory never leak across splits.
"""

from __future__ import annotations

import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


ALOHA_REPO_ID = "lerobot/aloha_sim_transfer_cube_human_image"
LIBERO_REPO_ID = "lerobot/libero_spatial_image"

ALOHA_ACTION_NAMES = [
    "left_waist",
    "left_shoulder",
    "left_elbow",
    "left_forearm_roll",
    "left_wrist_angle",
    "left_wrist_rotate",
    "left_gripper",
    "right_waist",
    "right_shoulder",
    "right_elbow",
    "right_forearm_roll",
    "right_wrist_angle",
    "right_wrist_rotate",
    "right_gripper",
]

LIBERO_ACTION_NAMES = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]


def _download_bytes(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "rsi-action/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _list_parquet_shards(repo_id: str) -> list[str]:
    api_url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main/data/chunk-000"
    entries = json.loads(_download_bytes(api_url, timeout=20).decode())
    return sorted(e["path"] for e in entries if e["path"].endswith(".parquet"))


def _decode_and_resize_rgb(img_cell: dict[str, Any], hw: tuple[int, int]) -> np.ndarray:
    """Decode embedded PNG/JPEG bytes into CHW uint8 [3, H, W]."""
    h, w = hw
    with Image.open(io.BytesIO(img_cell["bytes"])) as im:
        rgb = im.convert("RGB")
        if rgb.size != (w, h):
            rgb = rgb.resize((w, h), Image.BILINEAR)
        arr = np.asarray(rgb, dtype=np.uint8)  # [H, W, 3]
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def prepare_aloha_transfer_cube(
    cache_dir: str | Path,
    image_size: tuple[int, int] = (180, 240),
    t_past: int = 8,
    t_fut: int = 50,
    stride: int = 6,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """Download and canonicalize 14-DoF bimanual ALOHA Transfer Cube demonstrations."""
    out_dir = Path(cache_dir)
    if not force and (out_dir / "train.npz").exists() and (out_dir / "val.npz").exists():
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    shards = _list_parquet_shards(ALOHA_REPO_ID)
    if not shards:
        raise RuntimeError(f"No Parquet shards found in {ALOHA_REPO_ID}")

    print(f"[aloha_transfer_cube] Downloading {len(shards)} Parquet shards from {ALOHA_REPO_ID}...", flush=True)

    def fetch_table(rel_path: str) -> pq.Table:
        url = f"https://huggingface.co/datasets/{ALOHA_REPO_ID}/resolve/main/{rel_path}"
        return pq.read_table(io.BytesIO(_download_bytes(url, timeout=120)))

    with ThreadPoolExecutor(max_workers=min(6, len(shards))) as pool:
        tables = list(pool.map(fetch_table, shards))

    # Group frames strictly by episode_index
    episodes: dict[int, list[tuple[int, np.ndarray, np.ndarray, dict[str, Any]]]] = {}
    for tbl in tables:
        ep_col = tbl["episode_index"].to_pylist()
        fr_col = tbl["frame_index"].to_pylist()
        st_col = tbl["observation.state"].to_pylist()
        ac_col = tbl["action"].to_pylist()
        im_col = tbl["observation.images.top"].to_pylist()
        for ep, fr, st, ac, im in zip(ep_col, fr_col, st_col, ac_col, im_col):
            episodes.setdefault(int(ep), []).append(
                (int(fr), np.asarray(st, dtype=np.float32), np.asarray(ac, dtype=np.float32), im)
            )

    for ep in episodes:
        episodes[ep].sort(key=lambda x: x[0])

    ep_ids = sorted(episodes.keys())
    rng = np.random.default_rng(seed)
    perm_eps = rng.permutation(ep_ids).tolist()
    n_eps = len(perm_eps)
    n_val_ep = max(5, int(round(0.14 * n_eps)))   # 7 episodes
    n_test_ep = max(5, int(round(0.14 * n_eps)))  # 7 episodes
    n_train_ep = n_eps - n_val_ep - n_test_ep     # 36 episodes

    split_episodes = {
        "train": sorted(perm_eps[:n_train_ep]),
        "val": sorted(perm_eps[n_train_ep : n_train_ep + n_val_ep]),
        "test": sorted(perm_eps[n_train_ep + n_val_ep :]),
    }

    dt = 0.02  # 50 Hz native control rate
    # Revolute joints [0..5, 7..12] match state_t in radians; grippers [6, 13] use [0, 1] actuator squeeze
    anchor_mask = np.array([1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0], dtype=np.float32)

    train_states_for_stats: list[np.ndarray] = []

    for split_name, ep_list in split_episodes.items():
        sample_ids: list[str] = []
        state_seqs: list[np.ndarray] = []
        state_masks: list[np.ndarray] = []
        actions_list: list[np.ndarray] = []
        action_masks: list[np.ndarray] = []
        imgs_top: list[np.ndarray] = []
        pos0_list: list[np.ndarray] = []
        vel0_list: list[np.ndarray] = []
        speed0_list: list[float] = []

        for ep in ep_list:
            frames = episodes[ep]
            ep_len = len(frames)
            st_arr = np.stack([f[1] for f in frames], axis=0)  # [L, 14]
            ac_arr = np.stack([f[2] for f in frames], axis=0)  # [L, 14]
            if split_name == "train":
                train_states_for_stats.append(st_arr)

            for t in range(0, max(1, ep_len - 8), stride):
                # History [t - t_past + 1 .. t], edge-repeating frame 0 when t < t_past - 1 (matches MuJoCo ring buffer)
                hist_idx = [max(0, t - (t_past - 1 - k)) for k in range(t_past)]
                s_win = st_arr[hist_idx]  # [t_past, 14]
                s_msk = np.ones(t_past, dtype=bool)

                # Action chunk [t .. t + t_fut - 1], holding final pose at episode end
                fut_idx = [min(ep_len - 1, t + k) for k in range(t_fut)]
                a_win = ac_arr[fut_idx]  # [t_fut, 14]
                a_msk = np.ones(t_fut, dtype=bool)

                im_chw = _decode_and_resize_rgb(frames[t][3], image_size)[None, :, :, :]  # [1, 3, H, W]

                # Anchor 12 arm joints at current qpos; zero-velocity hold baseline avoids open-loop runaway
                pos0 = (st_arr[t] * anchor_mask).astype(np.float32)
                # For w0_const_vel, hold current qpos (vel0 = 0); current joint velocity is still captured in state_seq
                vel0 = np.zeros(14, dtype=np.float32)
                dq_inst = (s_win[-1] - s_win[-2]) / dt if t_past >= 2 else np.zeros(14, dtype=np.float32)
                speed0 = float(np.linalg.norm(dq_inst * anchor_mask))

                sample_ids.append(f"ep{ep:03d}_f{t:03d}")
                state_seqs.append(s_win)
                state_masks.append(s_msk)
                actions_list.append(a_win)
                action_masks.append(a_msk)
                imgs_top.append(im_chw)
                pos0_list.append(pos0)
                vel0_list.append(vel0)
                speed0_list.append(speed0)

        np.savez_compressed(
            out_dir / f"{split_name}.npz",
            sample_id=np.array(sample_ids),
            state_seq=np.stack(state_seqs, axis=0),
            state_mask=np.stack(state_masks, axis=0),
            actions=np.stack(actions_list, axis=0),
            action_mask=np.stack(action_masks, axis=0),
            img_top=np.stack(imgs_top, axis=0),
            ego_pos0=np.stack(pos0_list, axis=0),
            ego_vel0=np.stack(vel0_list, axis=0),
            ego_speed0=np.array(speed0_list, dtype=np.float32),
        )
        print(f"[aloha_transfer_cube] Wrote {split_name}.npz ({len(sample_ids)} chunks from {len(ep_list)} episodes)", flush=True)

    all_train_st = np.concatenate(train_states_for_stats, axis=0)
    state_mean = all_train_st.mean(axis=0).tolist()
    state_std = np.maximum(all_train_st.std(axis=0), 1e-2).tolist()

    metadata = {
        "dataset_name": "aloha_sim_transfer_cube",
        "source_repo": ALOHA_REPO_ID,
        "description": (
            "14-DoF Bimanual ViperX 300s Manipulator Cube Transfer (ALOHA Sim, 50 human demo episodes @ 50Hz): "
            "overhead RGB camera (180x240) + 8-step 14-D proprioceptive joint/gripper history -> 50-step (1.0s) 14-D action chunk."
        ),
        "coord_space": "ndof",
        "action_unit": "rad",
        "dt": dt,
        "dt_past": dt,
        "t_past": t_past,
        "t_fut": t_fut,
        "image_size": list(image_size),
        "action_names": ALOHA_ACTION_NAMES,
        "gripper_indices": [6, 13],
        "anchor_mask": anchor_mask.tolist(),
        "state_mean": [round(float(x), 6) for x in state_mean],
        "state_std": [round(float(x), 6) for x in state_std],
        "split_episodes": split_episodes,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return out_dir


def prepare_libero_spatial(
    cache_dir: str | Path,
    image_size: tuple[int, int] = (96, 96),
    t_past: int = 8,
    t_fut: int = 16,
    stride: int = 4,
    num_shards: int = 20,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """Download and canonicalize 7-DoF LIBERO Spatial Dual-Camera Franka manipulation demonstrations."""
    out_dir = Path(cache_dir)
    if not force and (out_dir / "train.npz").exists() and (out_dir / "val.npz").exists():
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_tbl = pq.read_table(
        io.BytesIO(
            _download_bytes(
                f"https://huggingface.co/datasets/{LIBERO_REPO_ID}/resolve/main/meta/tasks.parquet",
                timeout=30,
            )
        )
    )
    task_map = {
        int(ti): str(desc)
        for ti, desc in zip(tasks_tbl["task_index"].to_pylist(), tasks_tbl["task"].to_pylist())
    }

    all_shards = _list_parquet_shards(LIBERO_REPO_ID)
    n_pick = min(num_shards, len(all_shards))
    picked_shards = [all_shards[i * len(all_shards) // n_pick] for i in range(n_pick)]
    print(f"[libero_spatial] Downloading {len(picked_shards)}/{len(all_shards)} evenly spaced shards from {LIBERO_REPO_ID}...", flush=True)

    def fetch_shard(rel_path: str) -> pq.Table:
        url = f"https://huggingface.co/datasets/{LIBERO_REPO_ID}/resolve/main/{rel_path}"
        return pq.read_table(io.BytesIO(_download_bytes(url, timeout=120)))

    with ThreadPoolExecutor(max_workers=8) as pool:
        tables = list(pool.map(fetch_shard, picked_shards))

    # Group frames by episode_index (only keep complete episodes fully contained within downloaded shards)
    episodes: dict[int, list[tuple[int, int, np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]]] = {}
    for tbl in tables:
        ep_col = tbl["episode_index"].to_pylist()
        fr_col = tbl["frame_index"].to_pylist()
        tk_col = tbl["task_index"].to_pylist()
        st_col = tbl["observation.state"].to_pylist()
        ac_col = tbl["action"].to_pylist()
        im_front_col = tbl["observation.images.image"].to_pylist()
        im_wrist_col = tbl["observation.images.wrist_image"].to_pylist()
        for ep, fr, tk, st, ac, im_f, im_w in zip(
            ep_col, fr_col, tk_col, st_col, ac_col, im_front_col, im_wrist_col
        ):
            episodes.setdefault(int(ep), []).append(
                (
                    int(fr),
                    int(tk),
                    np.asarray(st, dtype=np.float32),
                    np.asarray(ac, dtype=np.float32),
                    im_f,
                    im_w,
                )
            )

    clean_episodes: dict[int, list[Any]] = {}
    by_task: dict[int, list[int]] = {}
    for ep, rows in episodes.items():
        rows.sort(key=lambda x: x[0])
        if rows[0][0] == 0 and len(rows) >= t_fut + 4:
            clean_episodes[ep] = rows
            by_task.setdefault(rows[0][1], []).append(ep)

    # Stratified episode-disjoint split per task_index so all 10 tasks appear in train, val, and test
    rng = np.random.default_rng(seed)
    split_episodes: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for tk in sorted(by_task.keys()):
        eps = rng.permutation(sorted(by_task[tk])).tolist()
        if len(eps) >= 4:
            n_v = max(1, int(round(0.15 * len(eps))))
            n_te = max(1, int(round(0.15 * len(eps))))
            n_tr = len(eps) - n_v - n_te
            split_episodes["train"].extend(eps[:n_tr])
            split_episodes["val"].extend(eps[n_tr : n_tr + n_v])
            split_episodes["test"].extend(eps[n_tr + n_v :])
        else:
            split_episodes["train"].extend(eps)

    for k in split_episodes:
        split_episodes[k].sort()

    dt = 0.1  # 10 Hz control rate
    train_states_for_stats: list[np.ndarray] = []

    for split_name, ep_list in split_episodes.items():
        sample_ids: list[str] = []
        state_seqs: list[np.ndarray] = []
        state_masks: list[np.ndarray] = []
        actions_list: list[np.ndarray] = []
        action_masks: list[np.ndarray] = []
        imgs_front: list[np.ndarray] = []
        imgs_wrist: list[np.ndarray] = []
        intents: list[int] = []
        pos0_list: list[np.ndarray] = []
        vel0_list: list[np.ndarray] = []
        speed0_list: list[float] = []

        for ep in ep_list:
            frames = clean_episodes[ep]
            ep_len = len(frames)
            task_id = int(frames[0][1])
            st_arr = np.stack([f[2] for f in frames], axis=0)  # [L, 8]
            ac_arr = np.stack([f[3] for f in frames], axis=0)  # [L, 7]
            if split_name == "train":
                train_states_for_stats.append(st_arr)

            for t in range(0, max(1, ep_len - 6), stride):
                hist_idx = [max(0, t - (t_past - 1 - k)) for k in range(t_past)]
                s_win = st_arr[hist_idx]  # [t_past, 8]
                s_msk = np.ones(t_past, dtype=bool)

                a_win = np.zeros((t_fut, 7), dtype=np.float32)
                a_msk = np.zeros(t_fut, dtype=bool)
                for k in range(t_fut):
                    if t + k < ep_len:
                        a_win[k] = ac_arr[t + k]
                        a_msk[k] = True
                    else:
                        # Zero EEF motion + hold final gripper state beyond episode end
                        a_win[k, 6] = ac_arr[-1, 6]
                        a_msk[k] = False

                im_f = _decode_and_resize_rgb(frames[t][4], image_size)[None, :, :, :]
                im_w = _decode_and_resize_rgb(frames[t][5], image_size)[None, :, :, :]

                # Observation-only zero-order baseline: 0 EEF delta + inferred current gripper open(-1)/closed(+1)
                grip_open = float(st_arr[t, 6]) > 0.022
                pos0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0 if grip_open else 1.0], dtype=np.float32)
                vel0 = np.zeros(7, dtype=np.float32)
                eef_vel = (s_win[-1, :3] - s_win[-2, :3]) / dt if t_past >= 2 else np.zeros(3, dtype=np.float32)
                speed0 = float(np.linalg.norm(eef_vel))

                sample_ids.append(f"t{task_id}_ep{ep:03d}_f{t:03d}")
                state_seqs.append(s_win)
                state_masks.append(s_msk)
                actions_list.append(a_win)
                action_masks.append(a_msk)
                imgs_front.append(im_f)
                imgs_wrist.append(im_w)
                intents.append(task_id)
                pos0_list.append(pos0)
                vel0_list.append(vel0)
                speed0_list.append(speed0)

        np.savez_compressed(
            out_dir / f"{split_name}.npz",
            sample_id=np.array(sample_ids),
            state_seq=np.stack(state_seqs, axis=0),
            state_mask=np.stack(state_masks, axis=0),
            actions=np.stack(actions_list, axis=0),
            action_mask=np.stack(action_masks, axis=0),
            img_front=np.stack(imgs_front, axis=0),
            img_wrist=np.stack(imgs_wrist, axis=0),
            ctx_intent=np.array(intents, dtype=np.int64),
            ego_pos0=np.stack(pos0_list, axis=0),
            ego_vel0=np.stack(vel0_list, axis=0),
            ego_speed0=np.array(speed0_list, dtype=np.float32),
        )
        print(f"[libero_spatial] Wrote {split_name}.npz ({len(sample_ids)} chunks from {len(ep_list)} episodes)", flush=True)

    all_train_st = np.concatenate(train_states_for_stats, axis=0)
    state_mean = all_train_st.mean(axis=0).tolist()
    state_std = np.maximum(all_train_st.std(axis=0), 1e-3).tolist()

    metadata = {
        "dataset_name": "libero_spatial_franka",
        "source_repo": LIBERO_REPO_ID,
        "description": (
            "7-DoF Franka Panda Spatial Manipulation (LIBERO-Spatial, 10 spatial bowl-placing tasks @ 10Hz): "
            "dual RGB cameras (`front` workspace + `wrist` eye-in-hand, 96x96) + 8-step 8-D EEF/gripper proprioception "
            "+ discrete task intent (0..9) -> 16-step (1.6s) 7-D EEF-delta + gripper action chunk."
        ),
        "coord_space": "ndof",
        "action_unit": "norm_delta",
        "num_intents": max(10, len(task_map)),
        "task_descriptions": task_map,
        "dt": dt,
        "dt_past": dt,
        "t_past": t_past,
        "t_fut": t_fut,
        "image_size": list(image_size),
        "action_names": LIBERO_ACTION_NAMES,
        "gripper_indices": [6],
        "state_mean": [round(float(x), 6) for x in state_mean],
        "state_std": [round(float(x), 6) for x in state_std],
        "split_episodes": split_episodes,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return out_dir
