"""Run a list of subprocess jobs across local GPUs with a fixed number of slots per GPU."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Job:
    name: str
    cmd: list[str]
    log_path: Path
    done_marker: Path
    cwd: Path
    env: dict[str, str] = field(default_factory=dict)


def run_jobs(jobs: list[Job], num_gpus: int, slots_per_gpu: int, status_path: Path) -> dict[str, int]:
    pending = [j for j in jobs if not j.done_marker.exists()]
    running: list[tuple[Job, int, subprocess.Popen, float]] = []
    results: dict[str, int] = {j.name: 0 for j in jobs if j.done_marker.exists()}
    gpu_load = [0] * num_gpus

    def write_status() -> None:
        status_path.write_text(
            json.dumps(
                {
                    "pending": len(pending),
                    "running": [r[0].name for r in running],
                    "finished": len(results),
                    "failed": sorted(k for k, v in results.items() if v != 0),
                },
                indent=2,
            )
        )

    while pending or running:
        while pending and min(gpu_load) < slots_per_gpu:
            gpu = gpu_load.index(min(gpu_load))
            job = pending.pop(0)
            job.log_path.parent.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.setdefault("OMP_NUM_THREADS", "8")
            env.update(job.env)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
            with open(job.log_path, "w") as log_f:
                proc = subprocess.Popen(job.cmd, cwd=str(job.cwd), env=env, stdout=log_f, stderr=subprocess.STDOUT)
            running.append((job, gpu, proc, time.time()))
            gpu_load[gpu] += 1
            write_status()

        time.sleep(2.0)
        still: list[tuple[Job, int, subprocess.Popen, float]] = []
        for job, gpu, proc, t0 in running:
            rc = proc.poll()
            if rc is None:
                still.append((job, gpu, proc, t0))
                continue
            gpu_load[gpu] -= 1
            results[job.name] = rc
            if rc == 0:
                job.done_marker.parent.mkdir(parents=True, exist_ok=True)
                job.done_marker.write_text(json.dumps({"wall_s": round(time.time() - t0, 1), "gpu": gpu}))
            print(f"[{'ok' if rc == 0 else f'FAIL rc={rc}'}] {job.name} ({time.time() - t0:.0f}s, gpu {gpu})", flush=True)
        running = still
        write_status()

    return results
