"""Launch the NEXT_STEPS experiments across local GPUs.

Expects pre-existing `data/` and `runs/` caches from the completed benchmark campaigns.
Phase 1 retrains baselines and selected models with new seeds, one job per GPU so the 180 s training
budget matches the original campaigns. Phase 2 runs ALOHA cube-pose rollouts and LIBERO residual heads,
several jobs per GPU. Completed jobs are skipped on restart.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_queue import Job, run_jobs  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
BENCHMARKS = ["waymo_motion", "waymo_e2e", "aloha_transfer_cube", "libero_spatial"]
PREVIOUSLY_SIMULATED = {
    "w0_neural_baseline", "w2_4_w2_resnet18_film", "w3_6_w3_wta_cheb_k6", "w4_2_w4_cheb_d6_temporal_conv",
}


def sample_box_xyz(seed: int) -> list[float]:
    rng = np.random.RandomState(seed)
    return rng.uniform([0.0, 0.4, 0.05], [0.2, 0.6, 0.05]).tolist()


def multiseed_jobs(out: Path, seeds: list[int]) -> list[Job]:
    jobs = []
    for bench in BENCHMARKS:
        summary = json.loads((REPO / "reports" / bench / "summary.json").read_text())
        for role in ("neural_baseline", "champion"):
            exp_id = summary[role]["exp_id"]
            for seed in seeds:
                job_dir = out / "multiseed" / bench / exp_id / f"seed_{seed}"
                jobs.append(
                    Job(
                        name=f"multiseed/{bench}/{exp_id}/seed_{seed}",
                        cmd=[
                            PY, str(REPO / "experiments" / "multiseed_train.py"),
                            "--worktree", str(REPO / "runs" / bench / "worktrees" / exp_id),
                            "--source-summary", str(REPO / "runs" / bench / "artifacts" / exp_id / "train_summary.json"),
                            "--seed", str(seed),
                            "--data-dir", str(REPO / "data" / bench),
                            "--output-dir", str(job_dir),
                        ],
                        log_path=job_dir / "log.txt",
                        done_marker=job_dir / "DONE",
                        cwd=REPO,
                    )
                )
    return jobs


def aloha_jobs(out: Path) -> list[Job]:
    xs = np.linspace(0.0, 0.2, 5)
    ys = np.linspace(0.4, 0.6, 5)
    grid = [[float(x), float(y), 0.05] for x, y in itertools.product(xs, ys)]
    dev = [sample_box_xyz(s) for s in range(2000, 2020)]
    orig = [sample_box_xyz(s) for s in range(1000, 1020)]

    run_dir = REPO / "runs" / "aloha_transfer_cube"
    jobs = []
    for art in sorted((run_dir / "artifacts").iterdir()):
        ckpt = art / "best_model.pt"
        if not ckpt.exists():
            continue
        pose_sets = {"grid": grid, "dev": dev}
        if art.name in PREVIOUSLY_SIMULATED:
            pose_sets["orig_test_seeds"] = orig
        job_dir = out / "aloha_cube" / art.name
        job_dir.mkdir(parents=True, exist_ok=True)
        poses_path = job_dir / "poses.json"
        poses_path.write_text(json.dumps(pose_sets))
        wt = run_dir / "worktrees" / art.name
        jobs.append(
            Job(
                name=f"aloha_cube/{art.name}",
                cmd=[
                    PY, str(REPO / "experiments" / "aloha_cube_probe.py"),
                    "--ckpt", str(ckpt),
                    "--metadata", str(REPO / "data" / "aloha_transfer_cube" / "metadata.json"),
                    "--poses-json", str(poses_path),
                    "--replan-every", "35",
                    "--output-dir", str(job_dir),
                ],
                log_path=job_dir / "log.txt",
                done_marker=job_dir / "DONE",
                cwd=wt,
                env={"PYTHONPATH": str(wt), "MUJOCO_GL": "egl"},
            )
        )
    return jobs


def libero_jobs(out: Path) -> list[Job]:
    run_dir = REPO / "runs" / "libero_spatial"
    summary = json.loads((REPO / "reports" / "libero_spatial" / "summary.json").read_text())
    bases = [summary["neural_baseline"]["exp_id"], summary["champion"]["exp_id"]]
    jobs = []
    for base, hidden, wd, seed in itertools.product(bases, [256, 512], [1e-4, 1e-2], [0, 1, 2]):
        job_dir = out / "libero_residual" / base / f"h{hidden}_wd{wd:g}_s{seed}"
        wt = run_dir / "worktrees" / base
        jobs.append(
            Job(
                name=f"libero_residual/{base}/h{hidden}_wd{wd:g}_s{seed}",
                cmd=[
                    PY, str(REPO / "experiments" / "libero_residual.py"),
                    "--base-ckpt", str(run_dir / "artifacts" / base / "best_model.pt"),
                    "--data-dir", str(REPO / "data" / "libero_spatial"),
                    "--output-dir", str(job_dir),
                    "--hidden", str(hidden),
                    "--weight-decay", str(wd),
                    "--seed", str(seed),
                    "--epochs", "300",
                ],
                log_path=job_dir / "log.txt",
                done_marker=job_dir / "DONE",
                cwd=wt,
                env={"PYTHONPATH": str(wt)},
            )
        )
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "runs" / "next_steps"))
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--phase2-slots", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("== phase 1: multi-seed retraining ==", flush=True)
    r1 = run_jobs(multiseed_jobs(out, args.seeds), args.num_gpus, 1, out / "status_phase1.json")
    print("== phase 2: ALOHA cube poses + LIBERO residual heads ==", flush=True)
    r2 = run_jobs(aloha_jobs(out) + libero_jobs(out), args.num_gpus, args.phase2_slots, out / "status_phase2.json")
    failed = sorted(k for k, v in {**r1, **r2}.items() if v != 0)
    print(f"done; {len(failed)} failed: {failed}", flush=True)


if __name__ == "__main__":
    main()
