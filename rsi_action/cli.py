"""CLI entrypoint (`rsi-action`) for dataset ingestion, profiling, single runs, and full agentic RSI campaigns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rsi_action.data.generic_folder import prepare_generic_dataset
from rsi_action.data.lerobot_manipulator import (
    prepare_aloha_transfer_cube,
    prepare_libero_spatial,
)
from rsi_action.data.profiler import profile_dataset
from rsi_action.data.waymo_e2e import prepare_waymo_e2e
from rsi_action.data.waymo_motion import prepare_waymo_motion
from rsi_action.harness.orchestrator import RSICampaignOrchestrator


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rsi-action",
        description="Agentic Action-Prediction Training & Multi-Axis Ablation Framework",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-data", help="Download or ingest a dataset into canonical cache")
    p_prep.add_argument(
        "--dataset",
        choices=["waymo_motion", "waymo_e2e", "aloha_transfer_cube", "libero_spatial", "custom"],
        required=True,
    )
    p_prep.add_argument("--source", default=None, help="Path to custom dataset dir/file when --dataset custom")
    p_prep.add_argument("--cache-dir", required=True, help="Output canonical cache directory")
    p_prep.add_argument("--force", action="store_true")

    p_prof = sub.add_parser("profile", help="Run automated dataset profiler on a canonical cache")
    p_prof.add_argument("--data-dir", required=True)

    p_run = sub.add_parser("campaign", help="Launch autonomous multi-wave agentic training & ablation campaign")
    p_run.add_argument("--data-dir", required=True, help="Path to canonical cache or custom raw dataset dir")
    p_run.add_argument("--campaign-name", required=True)
    p_run.add_argument("--waves", type=int, default=4)
    p_run.add_argument("--proposals-per-wave", type=int, default=6)
    p_run.add_argument("--timeout", type=int, default=300)

    sub.add_parser("videos", help="Render 1080p MP4 progression videos across all completed RSI campaigns")

    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent

    if args.cmd == "prepare-data":
        if args.dataset == "waymo_motion":
            out = prepare_waymo_motion(args.cache_dir, force=args.force)
        elif args.dataset == "waymo_e2e":
            out = prepare_waymo_e2e(args.cache_dir, force=args.force)
        elif args.dataset == "aloha_transfer_cube":
            out = prepare_aloha_transfer_cube(args.cache_dir, force=args.force)
        elif args.dataset == "libero_spatial":
            out = prepare_libero_spatial(args.cache_dir, force=args.force)
        else:
            if not args.source:
                raise SystemExit("--source is required when --dataset custom")
            out = prepare_generic_dataset(args.source, args.cache_dir)
        prof = profile_dataset(out)
        print(json.dumps(prof, indent=2))

    elif args.cmd == "profile":
        prof = profile_dataset(args.data_dir)
        print(json.dumps(prof, indent=2))

    elif args.cmd == "campaign":
        data_path = Path(args.data_dir)
        if not (data_path / "metadata.json").exists():
            auto_cache = repo_root / "data" / f"auto_{data_path.stem}"
            data_path = prepare_generic_dataset(data_path, auto_cache)
        orch = RSICampaignOrchestrator(
            repo_root=repo_root,
            data_dir=data_path,
            campaign_name=args.campaign_name,
            proposals_per_wave=args.proposals_per_wave,
            num_waves=args.waves,
            trial_timeout_s=args.timeout,
        )
        summary = orch.run_campaign()
        print(json.dumps(summary, indent=2))

    elif args.cmd == "videos":
        from rsi_action.harness.video_showcase import generate_all_showcase_videos

        out_videos = generate_all_showcase_videos(repo_root)
        print(json.dumps(out_videos, indent=2))


if __name__ == "__main__":
    main()
