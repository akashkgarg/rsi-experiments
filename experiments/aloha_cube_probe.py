"""Closed-loop ALOHA rollouts at controlled cube poses, plus image-swap / state-swap command probes.

Run with the experiment worktree on PYTHONPATH so the checkpoint's own `workspace_template` code is used.
The rollout loop mirrors `rsi_action/eval/aloha_mujoco_eval.py` (same inputs, crossfade, and replanning)
so results are comparable with `reports/aloha_transfer_cube/closed_loop_eval.json`.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import deque
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from PIL import Image

PROBE_EVERY = 35
NUM_PROBE_POINTS = 4


class Policy:
    def __init__(self, ckpt_path: Path, metadata_path: Path):
        from rsi_action.data.schema import CanonicalActionDataset
        from workspace_template.train import ActionPolicyModel

        meta = json.loads(metadata_path.read_text())
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = payload["config"]
        self.t_past = int(meta.get("t_past", 8))
        self.t_fut = int(meta.get("t_fut", 50))
        self.dt = float(meta.get("dt", 0.02))
        self.img_h, self.img_w = meta.get("image_size", [180, 240])
        self.anchor_mask = np.asarray(
            meta.get("anchor_mask", [1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0]), dtype=np.float32
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ActionPolicyModel(cfg=cfg, dataset_meta=meta, horizon=self.t_fut, action_dim=14, dt=self.dt).to(
            self.device
        )
        train_ds = CanonicalActionDataset(metadata_path.parent, "train")
        seed = int(cfg.get("training", {}).get("seed", 42))
        bsz = int(cfg.get("training", {}).get("batch_size", 64))
        init_batch = next(iter(train_ds.make_loader(batch_size=bsz, shuffle=True, seed=seed))).to(self.device)
        with torch.no_grad():
            self.model.forward_eval(init_batch)
        missing, unexpected = self.model.load_state_dict(payload["state_dict"], strict=False)
        self.load_report = {"missing_keys": len(missing), "unexpected_keys": len(unexpected)}
        self.model.eval()

    def resize(self, raw_top: np.ndarray) -> np.ndarray:
        pil_im = Image.fromarray(raw_top).resize((self.img_w, self.img_h), Image.BILINEAR)
        return np.ascontiguousarray(np.asarray(pil_im, dtype=np.uint8).transpose(2, 0, 1))

    @torch.no_grad()
    def commands(self, states: np.ndarray, images: np.ndarray) -> np.ndarray:
        """states [B, t_past, 14], images [B, 3, H, W] uint8 -> top-1 command chunks [B, t_fut, 14]."""
        from rsi_action.data.schema import CanonicalActionBatch

        b = states.shape[0]
        pos0 = states[:, -1] * self.anchor_mask
        dq = (states[:, -1] - states[:, -2]) / self.dt
        spd0 = np.linalg.norm(dq * self.anchor_mask, axis=-1).astype(np.float32)
        d = self.device
        batch = CanonicalActionBatch(
            sample_id=[f"probe_{i}" for i in range(b)],
            actions=torch.zeros(b, self.t_fut, 14, device=d),
            action_mask=torch.ones(b, self.t_fut, dtype=torch.bool, device=d),
            state_seq=torch.from_numpy(states.astype(np.float32)).to(d),
            state_mask=torch.ones(b, self.t_past, dtype=torch.bool, device=d),
            images={"top": torch.from_numpy(images[:, None]).to(d)},
            ego_kinematics={
                "pos0": torch.from_numpy(pos0.astype(np.float32)).to(d),
                "vel0": torch.zeros(b, 14, device=d),
                "speed0": torch.from_numpy(spd0).to(d),
            },
            dt=self.dt,
        )
        with torch.amp.autocast(device_type=d.type, dtype=torch.bfloat16, enabled=d.type == "cuda"):
            pred_trajs, mode_probs = self.model.forward_eval(batch)
        best_k = torch.argmax(mode_probs, dim=-1)
        chunks = pred_trajs[torch.arange(b, device=d), best_k]
        return chunks.float().cpu().numpy()


def rollout(env: Any, policy: Policy, pose: np.ndarray, replan_every: int, max_steps: int) -> dict[str, Any]:
    import gym_aloha.env as ga_env

    ga_env.sample_box_pose = lambda seed=None: pose.copy()
    obs, _ = env.reset(seed=0)
    q0 = np.asarray(obs["agent_pos"], dtype=np.float32)
    state_hist: deque[np.ndarray] = deque([q0.copy() for _ in range(policy.t_past)], maxlen=policy.t_past)

    active_chunk: np.ndarray | None = None
    prev_tail: np.ndarray | None = None
    chunk_step = 0
    max_rew = 0
    first_chunk: np.ndarray | None = None
    snapshots: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    steps = max_steps

    for step in range(max_steps):
        if step % PROBE_EVERY == 0 and step // PROBE_EVERY < NUM_PROBE_POINTS:
            snapshots[step // PROBE_EVERY] = (np.stack(list(state_hist)), policy.resize(obs["pixels"]["top"]))
        if active_chunk is None or chunk_step >= replan_every:
            if active_chunk is not None and chunk_step < len(active_chunk):
                prev_tail = active_chunk[chunk_step].copy()
            s_np = np.stack(list(state_hist))
            new_chunk = policy.commands(s_np[None], policy.resize(obs["pixels"]["top"])[None])[0]
            if first_chunk is None:
                first_chunk = new_chunk.copy()
            if prev_tail is not None:
                new_chunk[0] = 0.5 * prev_tail + 0.5 * new_chunk[0]
            active_chunk = new_chunk
            chunk_step = 0
        act = active_chunk[min(chunk_step, len(active_chunk) - 1)]
        chunk_step += 1
        obs, rew, terminated, truncated, _ = env.step(act)
        max_rew = max(max_rew, int(rew))
        state_hist.append(np.asarray(obs["agent_pos"], dtype=np.float32))
        if terminated or truncated:
            steps = step + 1
            break

    return {"max_reward": max_rew, "steps": steps, "first_chunk": first_chunk, "snapshots": snapshots}


def chunk_dist(a: np.ndarray, b: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """Mean over time of the L2 norm over the selected command dims. a, b: [..., T, 14]."""
    return np.linalg.norm(a[..., dims] - b[..., dims], axis=-1).mean(axis=-1)


def swap_probes(policy: Policy, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """For each probe time, compare command change from swapping the image vs swapping the arm-state history."""
    arm_dims = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
    grip_dims = np.array([6, 13])
    out: dict[str, Any] = {}
    for k in range(NUM_PROBE_POINTS):
        idx = [i for i, ep in enumerate(episodes) if k in ep["snapshots"]]
        if len(idx) < 2:
            continue
        states = np.stack([episodes[i]["snapshots"][k][0] for i in idx])
        images = np.stack([episodes[i]["snapshots"][k][1] for i in idx])
        n = len(idx)
        own = policy.commands(states, images)
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        mask = ii != jj
        ii, jj = ii[mask], jj[mask]
        img_swapped = np.concatenate(
            [policy.commands(states[ii[s : s + 256]], images[jj[s : s + 256]]) for s in range(0, len(ii), 256)]
        )
        state_swapped = np.concatenate(
            [policy.commands(states[jj[s : s + 256]], images[ii[s : s + 256]]) for s in range(0, len(ii), 256)]
        )
        rec: dict[str, Any] = {"num_episodes": n, "num_pairs": int(len(ii))}
        for name, dims in (("arm", arm_dims), ("gripper", grip_dims)):
            img_sens = chunk_dist(img_swapped, own[ii], dims)
            st_sens = chunk_dist(state_swapped, own[ii], dims)
            rec[f"image_swap_{name}"] = round(float(img_sens.mean()), 5)
            rec[f"state_swap_{name}"] = round(float(st_sens.mean()), 5)
        out[str(k * PROBE_EVERY)] = rec
    return out


def cube_command_rank_corr(poses: np.ndarray, first_chunks: np.ndarray) -> float:
    """Spearman correlation between pairwise cube distance and pairwise first-command distance."""
    from scipy.stats import spearmanr

    n = len(poses)
    iu = np.triu_indices(n, k=1)
    cube_d = np.linalg.norm(poses[:, None, :2] - poses[None, :, :2], axis=-1)[iu]
    cmd_d = np.linalg.norm((first_chunks[:, None] - first_chunks[None]).reshape(n, n, -1), axis=-1)[iu]
    if np.allclose(cmd_d, cmd_d[0]):
        return 0.0
    return float(spearmanr(cube_d, cmd_d).statistic)


def main() -> None:
    import gymnasium as gym
    import gym_aloha  # noqa: F401

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--poses-json", required=True, help='{"set_name": [[x, y, z], ...], ...}')
    ap.add_argument("--replan-every", type=int, default=35)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    torch.manual_seed(0)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = Policy(Path(args.ckpt), Path(args.metadata))
    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
    pose_sets = json.loads(Path(args.poses_json).read_text())

    result: dict[str, Any] = {"ckpt": args.ckpt, "replan_every": args.replan_every, "load": policy.load_report, "sets": {}}
    arrays: dict[str, np.ndarray] = {}
    for set_name, xyz_list in pose_sets.items():
        poses = np.asarray(xyz_list, dtype=np.float64)
        episodes = []
        for xyz in poses:
            pose = np.concatenate([xyz, [1.0, 0.0, 0.0, 0.0]])
            episodes.append(rollout(env, policy, pose, args.replan_every, args.max_steps))
        rews = np.array([ep["max_reward"] for ep in episodes])
        first = np.stack([ep["first_chunk"] for ep in episodes])
        arrays[f"{set_name}_first_chunks"] = first.astype(np.float32)
        arrays[f"{set_name}_poses"] = poses.astype(np.float32)
        result["sets"][set_name] = {
            "num_episodes": len(episodes),
            "max_rewards": rews.tolist(),
            "touched": int((rews >= 1).sum()),
            "lifted": int((rews >= 2).sum()),
            "handoff_contact": int((rews >= 3).sum()),
            "transferred": int((rews >= 4).sum()),
            "cube_command_rank_corr": round(cube_command_rank_corr(poses, first), 4),
            "probes": swap_probes(policy, episodes),
        }
        print(set_name, result["sets"][set_name]["lifted"], "lifted /", len(episodes), flush=True)

    env.close()
    np.savez_compressed(out_dir / "first_chunks.npz", **arrays)
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
