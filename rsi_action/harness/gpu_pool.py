"""Parallel NVIDIA H200 GPU lease scheduler for concurrent isolated experiment trials."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable


def discover_free_gpus(max_used_mib: int = 2000) -> list[int]:
    """Query nvidia-smi for available GPUs with low memory utilization."""
    env_vis = os.environ.get("RSI_GPU_IDS")
    if env_vis:
        return [int(x.strip()) for x in env_vis.split(",") if x.strip()]

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            free_ids = []
            all_ids = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2:
                    idx, mem = int(parts[0]), int(parts[1])
                    all_ids.append(idx)
                    if mem < max_used_mib:
                        free_ids.append(idx)
            return free_ids if free_ids else all_ids
    except Exception:
        pass
    return [0]


class H200GpuScheduler:
    """Schedules waves of isolated worktree training jobs across all free H200 GPUs."""

    def __init__(
        self,
        python_executable: str | Path | None = None,
        gpu_ids: list[int] | None = None,
        trial_timeout_s: int = 300,
    ):
        self.python_executable = str(python_executable or sys.executable)
        self.gpu_ids = gpu_ids if gpu_ids is not None else discover_free_gpus()
        self.trial_timeout_s = trial_timeout_s

    def run_single_trial(
        self,
        wt_path: Path,
        data_dir: Path,
        output_dir: Path,
        log_path: Path,
        gpu_id: int,
    ) -> tuple[int, str]:
        """Run workspace_template/train.py on a single leased H200 GPU with PYTHONPATH isolated to wt_path."""
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["PYTHONPATH"] = str(wt_path)
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            self.python_executable,
            "-m",
            "workspace_template.train",
            "--config",
            str(wt_path / "workspace_template" / "experiment.yaml"),
            "--data-dir",
            str(data_dir.resolve()),
            "--output-dir",
            str(output_dir.resolve()),
        ]

        t0 = time.time()
        with log_path.open("a") as log_f:
            log_f.write(f"\n=== Launch on GPU {gpu_id} at {time.strftime('%H:%M:%S')} ===\n")
            log_f.write("CMD: " + " ".join(cmd) + "\n")
            log_f.flush()
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(wt_path),
                    env=env,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    timeout=self.trial_timeout_s,
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                log_f.write(f"\nERROR: Trial exceeded timeout of {self.trial_timeout_s}s\n")
                rc = 124
            log_f.write(f"\n=== Finished rc={rc} in {time.time() - t0:.1f}s ===\n")

        tail_txt = log_path.read_text()[-3500:] if log_path.exists() else ""
        return rc, tail_txt

    def run_wave_parallel(
        self,
        tasks: list[Any],
        worker_fn: Callable[[Any, int], Any],
    ) -> list[Any]:
        """Execute a batch of trial tasks concurrently, leasing one GPU per active worker."""
        if not tasks:
            return []

        n_workers = max(1, min(len(self.gpu_ids), len(tasks)))
        gpu_queue: queue.Queue[int] = queue.Queue()
        for gid in self.gpu_ids[:n_workers]:
            gpu_queue.put(gid)

        def _leased_call(idx_and_task: tuple[int, Any]) -> tuple[int, Any]:
            idx, task = idx_and_task
            gid = gpu_queue.get()
            try:
                res = worker_fn(task, gid)
                return idx, res
            finally:
                gpu_queue.put(gid)

        ordered_results: list[Any] = [None] * len(tasks)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_leased_call, (i, t)) for i, t in enumerate(tasks)]
            for fut in as_completed(futures):
                idx, res = fut.result()
                ordered_results[idx] = res
        return ordered_results
