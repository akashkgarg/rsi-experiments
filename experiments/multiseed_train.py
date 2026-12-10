"""Retrain a completed experiment with a different seed, using its saved config and worktree code."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--source-summary", required=True, help="train_summary.json of the original run")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    cfg = json.loads(Path(args.source_summary).read_text())["config"]
    cfg.setdefault("training", {})["seed"] = args.seed
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "experiment.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    cmd = [
        sys.executable, "-m", "workspace_template.train",
        "--config", str(cfg_path), "--data-dir", args.data_dir, "--output-dir", str(out),
    ]
    subprocess.run(cmd, cwd=args.worktree, check=True)


if __name__ == "__main__":
    main()
