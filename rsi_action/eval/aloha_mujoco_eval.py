"""Closed-loop MuJoCo simulator evaluation for 14-DoF Bimanual ALOHA Transfer Cube.

Runs trained RSI-Action checkpoints inside `gym_aloha/AlohaTransferCube-v0` (headless EGL)
using receding-horizon action-chunk execution and records physical manipulation stage metrics:
  - Stage 1 (`reward >= 1`): Right gripper touches red cube
  - Stage 2 (`reward >= 2`): Right arm grasps & lifts red cube off table
  - Stage 3 (`reward >= 3`): Left arm contacts cube during mid-air bimanual handoff
  - Stage 4 (`reward == 4`): Full bimanual transfer completed (left arm holds cube cleanly in air)

NOTE: Kept separate from `rsi_action/eval/evaluator.py` so the locked open-loop evaluator's
SHA-256 digest remains immutable across all datasets.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def evaluate_checkpoint_in_aloha_sim(
    ckpt_path: str | Path,
    metadata_path: str | Path,
    num_episodes: int = 20,
    max_steps: int = 400,
    replan_every: int = 25,
    seed_start: int = 1000,
    save_filmstrip_path: str | Path | None = None,
) -> dict[str, Any]:
    """Roll out a single trained ActionPolicyModel checkpoint in MuJoCo AlohaTransferCube-v0."""
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    from rsi_action.data.schema import CanonicalActionBatch, CanonicalActionDataset
    from workspace_template.train import ActionPolicyModel

    meta_file = Path(metadata_path)
    meta = json.loads(meta_file.read_text())
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    state_dict = payload["state_dict"]

    t_past = int(meta.get("t_past", 8))
    t_fut = int(meta.get("t_fut", 50))
    dt = float(meta.get("dt", 0.02))
    img_h, img_w = meta.get("image_size", [180, 240])
    anchor_mask = np.asarray(
        meta.get("anchor_mask", [1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0]),
        dtype=np.float32,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActionPolicyModel(
        cfg=cfg,
        dataset_meta=meta,
        horizon=t_fut,
        action_dim=14,
        dt=dt,
    ).to(device)

    # Materialize LazyLinear & any custom first-batch feature normalizers using exact train seed batch
    cache_dir = meta_file.parent
    if (cache_dir / "train.npz").exists():
        train_ds = CanonicalActionDataset(cache_dir, "train")
        seed = int(cfg.get("training", {}).get("seed", 42))
        bsz = int(cfg.get("training", {}).get("batch_size", 64))
        init_batch = next(iter(train_ds.make_loader(batch_size=bsz, shuffle=True, seed=seed))).to(device)
        with torch.no_grad():
            _ = model.forward_eval(init_batch)
    else:
        dummy_batch = CanonicalActionBatch(
            sample_id=["init"],
            actions=torch.zeros(1, t_fut, 14, device=device),
            action_mask=torch.ones(1, t_fut, dtype=torch.bool, device=device),
            state_seq=torch.zeros(1, t_past, 14, device=device),
            state_mask=torch.ones(1, t_past, dtype=torch.bool, device=device),
            images={"top": torch.zeros(1, 1, 3, img_h, img_w, dtype=torch.uint8, device=device)},
            ego_kinematics={
                "pos0": torch.zeros(1, 14, device=device),
                "vel0": torch.zeros(1, 14, device=device),
                "speed0": torch.zeros(1, device=device),
            },
            dt=dt,
        )
        with torch.no_grad():
            _ = model.forward_eval(dummy_batch)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")

    max_rewards: list[int] = []
    episode_lengths: list[int] = []
    best_frames: list[tuple[int, int, np.ndarray]] = []
    best_ep_score = -1

    for ep_i in range(num_episodes):
        seed = seed_start + ep_i
        obs, _ = env.reset(seed=seed)
        q0 = np.asarray(obs["agent_pos"], dtype=np.float32)
        state_hist: deque[np.ndarray] = deque([q0.copy() for _ in range(t_past)], maxlen=t_past)

        active_chunk: np.ndarray | None = None
        prev_tail_action: np.ndarray | None = None
        chunk_step = 0
        ep_max_rew = 0
        ep_frames: list[tuple[int, int, np.ndarray]] = []

        for step in range(max_steps):
            raw_top = obs["pixels"]["top"]  # [480, 640, 3] uint8
            if step % 80 == 0 or step == max_steps - 1:
                ep_frames.append((step, ep_max_rew, raw_top.copy()))

            if active_chunk is None or chunk_step >= replan_every:
                if active_chunk is not None and chunk_step < len(active_chunk):
                    prev_tail_action = active_chunk[chunk_step].copy()

                # Resize identically to training cache
                pil_im = Image.fromarray(raw_top).resize((img_w, img_h), Image.BILINEAR)
                im_chw = np.ascontiguousarray(np.asarray(pil_im, dtype=np.uint8).transpose(2, 0, 1))

                s_np = np.stack(list(state_hist), axis=0)  # [t_past, 14]
                pos0_np = (s_np[-1] * anchor_mask).astype(np.float32)
                dq = (s_np[-1] - s_np[-2]) / dt if t_past >= 2 else np.zeros(14, dtype=np.float32)
                spd0 = float(np.linalg.norm(dq * anchor_mask))

                batch = CanonicalActionBatch(
                    sample_id=[f"sim_{seed}_{step}"],
                    actions=torch.zeros(1, t_fut, 14, device=device),
                    action_mask=torch.ones(1, t_fut, dtype=torch.bool, device=device),
                    state_seq=torch.from_numpy(s_np[None]).to(device),
                    state_mask=torch.ones(1, t_past, dtype=torch.bool, device=device),
                    images={"top": torch.from_numpy(im_chw[None, None]).to(device)},
                    ego_kinematics={
                        "pos0": torch.from_numpy(pos0_np[None]).to(device),
                        "vel0": torch.zeros(1, 14, device=device),
                        "speed0": torch.tensor([spd0], dtype=torch.float32, device=device),
                    },
                    dt=dt,
                )
                with torch.no_grad(), torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    pred_trajs, mode_probs = model.forward_eval(batch)
                best_k = int(torch.argmax(mode_probs[0]).item())
                new_chunk = pred_trajs[0, best_k].float().cpu().numpy()  # [t_fut, 14]

                # Smooth 2-step boundary crossfade to avoid torque impulse at replanning boundaries
                if prev_tail_action is not None and len(new_chunk) >= 2:
                    new_chunk[0] = 0.5 * prev_tail_action + 0.5 * new_chunk[0]
                active_chunk = new_chunk
                chunk_step = 0

            act = active_chunk[min(chunk_step, len(active_chunk) - 1)]
            chunk_step += 1

            obs, rew, terminated, truncated, _ = env.step(act)
            r_int = int(rew)
            if r_int > ep_max_rew:
                ep_max_rew = r_int
                ep_frames.append((step + 1, ep_max_rew, obs["pixels"]["top"].copy()))

            state_hist.append(np.asarray(obs["agent_pos"], dtype=np.float32))
            if terminated or truncated:
                episode_lengths.append(step + 1)
                break
        else:
            episode_lengths.append(max_steps)

        max_rewards.append(ep_max_rew)
        if ep_max_rew > best_ep_score:
            best_ep_score = ep_max_rew
            best_frames = ep_frames

    env.close()

    rews = np.asarray(max_rewards, dtype=np.float32)
    result = {
        "num_episodes": num_episodes,
        "replan_every": replan_every,
        "touch_rate": round(float((rews >= 1).mean()), 4),
        "lift_rate": round(float((rews >= 2).mean()), 4),
        "transfer_contact_rate": round(float((rews >= 3).mean()), 4),
        "success_rate": round(float((rews >= 4).mean()), 4),
        "mean_max_reward": round(float(rews.mean()), 4),
        "max_rewards_per_seed": [int(x) for x in max_rewards],
        "mean_episode_steps": round(float(np.mean(episode_lengths)), 1),
    }

    if save_filmstrip_path and best_frames:
        # Pick up to 5 representative frames spanning the episode progression
        idxs = np.linspace(0, len(best_frames) - 1, min(5, len(best_frames))).astype(int)
        chosen = [best_frames[i] for i in idxs]
        fig, axes = plt.subplots(1, len(chosen), figsize=(3.4 * len(chosen), 3.0), dpi=150)
        if len(chosen) == 1:
            axes = [axes]
        stage_names = {0: "Approach", 1: "Cube Contact", 2: "Lifted!", 3: "Bimanual Handoff", 4: "Transferred!"}
        for ax, (st_num, rw, frm) in zip(axes, chosen):
            ax.imshow(frm)
            ax.set_title(f"t={st_num*dt:.2f}s | Stage {rw} ({stage_names.get(rw, '')})", fontsize=8.5)
            ax.axis("off")
        fig.suptitle(
            f"Closed-Loop MuJoCo Rollout (AlohaTransferCube-v0) — Success={result['success_rate']*100:.0f}%, Lift={result['lift_rate']*100:.0f}%",
            fontsize=10.5,
        )
        fig.tight_layout()
        Path(save_filmstrip_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_filmstrip_path)
        plt.close(fig)

    return result


def run_campaign_closed_loop_eval(
    repo_root: Path,
    data_dir: Path,
    run_dir: Path,
    report_dir: Path,
    baseline_exp_id: str,
    champion_exp_id: str,
    num_episodes: int = 20,
    gpu_id: int = 0,
    replan_every: int = 25,
) -> dict[str, Any]:
    """Evaluate baseline & champion checkpoints inside isolated subprocesses honoring worktree custom code."""
    meta_path = data_dir / "metadata.json"
    policies_out: dict[str, Any] = {}

    targets = [("w0_neural_baseline", baseline_exp_id, False)]
    if champion_exp_id != baseline_exp_id:
        targets.append(("agentic_champion", champion_exp_id, True))
    else:
        targets[0] = ("agentic_champion", champion_exp_id, True)

    eval_script = Path(__file__).resolve()

    for label, exp_id, save_strip in targets:
        ckpt = run_dir / "artifacts" / exp_id / "best_model.pt"
        wt = run_dir / "worktrees" / exp_id
        if not ckpt.exists():
            continue
        out_json = report_dir / f"_sim_{label}.json"
        strip_png = report_dir / "mujoco_closed_loop_rollout.png" if save_strip else None

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
        env["MUJOCO_GL"] = "egl"
        # Put worktree first so its custom workspace_template is imported, while running the current evaluator script.
        env["PYTHONPATH"] = f"{wt}{os.pathsep}{repo_root}" if wt.exists() else str(repo_root)

        cmd = [
            sys.executable,
            str(eval_script),
            "--ckpt",
            str(ckpt),
            "--metadata",
            str(meta_path),
            "--num-episodes",
            str(num_episodes),
            "--replan-every",
            str(replan_every),
            "--output-json",
            str(out_json),
        ]
        if strip_png is not None:
            cmd.extend(["--filmstrip", str(strip_png)])

        proc = subprocess.run(cmd, cwd=str(wt if wt.exists() else repo_root), env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Closed-loop MuJoCo eval failed for {exp_id}: {proc.stderr[-800:]}")
        res = json.loads(out_json.read_text())
        out_json.unlink(missing_ok=True)
        res["exp_id"] = exp_id
        policies_out[label] = res

    payload = {
        "simulator": f"gym_aloha/AlohaTransferCube-v0 (MuJoCo 3.8 headless EGL, replan_every={replan_every})",
        "policies": policies_out,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "closed_loop_eval.json").write_text(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an ALOHA policy checkpoint in closed-loop MuJoCo")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--replan-every", type=int, default=25)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--filmstrip", default=None)
    args = parser.parse_args()

    res = evaluate_checkpoint_in_aloha_sim(
        ckpt_path=args.ckpt,
        metadata_path=args.metadata,
        num_episodes=args.num_episodes,
        replan_every=args.replan_every,
        save_filmstrip_path=args.filmstrip,
    )
    Path(args.output_json).write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
