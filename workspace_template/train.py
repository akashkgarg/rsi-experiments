"""End-to-end bf16 H200 training and evaluation entrypoint inside isolated experiment worktrees."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.nn.parameter import UninitializedParameter
import yaml

from rsi_action.data.schema import CanonicalActionDataset
from rsi_action.eval.evaluator import evaluate_predictions
from workspace_template.architecture import ActionBackbone
from workspace_template.input_repr import InputRepresentation
from workspace_template.output_param import ActionOutputHead


class ActionPolicyModel(nn.Module):
    def __init__(self, cfg: dict[str, Any], dataset_meta: dict[str, Any], horizon: int, action_dim: int, dt: float):
        super().__init__()
        self.input_repr = InputRepresentation(cfg, dataset_meta)
        self.backbone = ActionBackbone(cfg)
        self.output_head = ActionOutputHead(cfg, horizon=horizon, action_dim=action_dim, dt=dt)

    def forward_train(
        self, batch: Any, progress: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_aug = self.input_repr.apply_train_se2_augmentation(batch)
        rep = self.input_repr(batch_aug)
        b_out = self.backbone(rep)
        return self.output_head.compute_loss_and_predictions(
            b_out, rep["frame_transform"], batch_aug.actions, batch_aug.action_mask, progress=progress
        )

    @torch.no_grad()
    def forward_eval(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        rep = self.input_repr(batch)
        b_out = self.backbone(rep)
        return self.output_head.predict_modes(b_out, rep["frame_transform"])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def run_inference(
    model: ActionPolicyModel,
    dataset: CanonicalActionDataset,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    loader = dataset.make_loader(batch_size=batch_size, shuffle=False)
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    latencies_ms: list[float] = []

    for batch in loader:
        batch_gpu = batch.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred_trajs, mode_probs = model.forward_eval(batch_gpu)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        all_preds.append(pred_trajs.float().cpu().numpy())
        all_probs.append(mode_probs.float().cpu().numpy())

    pred_arr = np.concatenate(all_preds, axis=0)
    prob_arr = np.concatenate(all_probs, axis=0)
    median_lat = float(np.median(latencies_ms)) if latencies_ms else 0.0
    return pred_arr, prob_arr, median_lat


def train_experiment(
    config_path: str | Path,
    data_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text())
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_cfg = cfg.get("training", {})
    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(train_cfg.get("bf16", True)) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)

    train_ds = CanonicalActionDataset(data_dir, "train")
    val_ds = CanonicalActionDataset(data_dir, "val")
    test_exists = (Path(data_dir) / "test.npz").exists()
    test_ds = CanonicalActionDataset(data_dir, "test") if test_exists else None

    horizon = train_ds.actions.shape[1]
    action_dim = train_ds.actions.shape[2]

    model = ActionPolicyModel(
        cfg=cfg,
        dataset_meta=train_ds.metadata,
        horizon=horizon,
        action_dim=action_dim,
        dt=train_ds.dt,
    ).to(device)

    batch_size = int(train_cfg.get("batch_size", 64))
    epochs = int(train_cfg.get("epochs", 45))
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip", 2.0))
    warmup_frac = float(train_cfg.get("warmup_frac", 0.1))
    max_wall_seconds = float(train_cfg.get("max_wall_seconds", 240.0))
    eval_every = max(1, int(train_cfg.get("eval_every_epochs", max(1, epochs // 10))))

    train_loader = train_ds.make_loader(batch_size=batch_size, shuffle=True, seed=seed)

    # Dry-run 1 batch to materialize LazyLinear modules before counting parameters & building optimizer
    init_batch = next(iter(train_loader)).to(device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        _ = model.forward_train(init_batch, progress=0.0)

    active_params = [
        p for p in model.parameters() if p.requires_grad and not isinstance(p, UninitializedParameter)
    ]
    num_params = sum(p.numel() for p in active_params)

    opt_type = str(train_cfg.get("optimizer", "adamw")).lower()
    if opt_type == "sgd":
        optimizer: torch.optim.Optimizer = torch.optim.SGD(
            active_params, lr=lr, momentum=0.9, weight_decay=weight_decay
        )
    else:
        optimizer = torch.optim.AdamW(
            active_params,
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, float(train_cfg.get("beta2", 0.99))),
        )

    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = int(total_steps * warmup_frac)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = float("inf")
    best_val_metrics: dict[str, Any] = {}
    best_val_preds: tuple[np.ndarray, np.ndarray] | None = None
    best_state_dict: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    t_start = time.time()
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses: list[float] = []
        for batch in train_loader:
            batch_gpu = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            progress = global_step / float(total_steps)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, _, _ = model.forward_train(batch_gpu, progress=progress)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss encountered at epoch {epoch}, step {global_step}")

            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(float(loss.item()))
            global_step += 1

        elapsed = time.time() - t_start
        should_eval = (epoch % eval_every == 0) or (epoch == epochs) or (elapsed >= max_wall_seconds)
        if should_eval:
            val_preds, val_probs, lat_ms = run_inference(model, val_ds, batch_size * 2, device, use_bf16)
            val_metrics = evaluate_predictions(
                pred_trajs=val_preds,
                gt_trajs=val_ds.actions.numpy(),
                gt_mask=val_ds.action_mask.numpy(),
                dt=val_ds.dt,
                mode_probs=val_probs,
            )
            train_loss_mean = float(np.mean(epoch_losses))
            rec = {
                "epoch": epoch,
                "elapsed_s": round(elapsed, 2),
                "train_loss": round(train_loss_mean, 5),
                "val_composite_score": val_metrics["composite_score"],
                "val_ADE": val_metrics["ADE"],
                "val_FDE": val_metrics["FDE"],
                "val_minADE_6": val_metrics["minADE_6"],
                "latency_ms": round(lat_ms, 3),
            }
            history.append(rec)
            if val_metrics["composite_score"] < best_score:
                best_score = val_metrics["composite_score"]
                best_val_metrics = dict(val_metrics)
                best_val_metrics["inference_batch_latency_ms"] = round(lat_ms, 3)
                best_val_preds = (val_preds, val_probs)
                best_state_dict = {
                    k: v.detach().cpu()
                    for k, v in model.state_dict().items()
                    if not isinstance(v, UninitializedParameter)
                }

        if elapsed >= max_wall_seconds:
            break

    total_wall_s = round(time.time() - t_start, 2)
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1)
        if device.type == "cuda"
        else 0.0
    )

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict, strict=False)
        torch.save({"config": cfg, "state_dict": best_state_dict}, out_path / "best_model.pt")

    if best_val_preds is not None:
        np.savez_compressed(
            out_path / "val_predictions.npz",
            pred_trajs=best_val_preds[0],
            mode_probs=best_val_preds[1],
        )

    test_metrics = None
    if test_ds is not None:
        test_preds, test_probs, _ = run_inference(model, test_ds, batch_size * 2, device, use_bf16)
        np.savez_compressed(
            out_path / "test_predictions.npz",
            pred_trajs=test_preds,
            mode_probs=test_probs,
        )
        test_metrics = evaluate_predictions(
            pred_trajs=test_preds,
            gt_trajs=test_ds.actions.numpy(),
            gt_mask=test_ds.action_mask.numpy(),
            dt=test_ds.dt,
            mode_probs=test_probs,
        )

    summary = {
        "status": "succeeded",
        "num_parameters": num_params,
        "wall_time_s": total_wall_s,
        "peak_vram_mib": peak_vram_mib,
        "epochs_completed": history[-1]["epoch"] if history else 0,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "config": cfg,
    }
    (out_path / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate an RSI-Action experiment")
    parser.add_argument("--config", required=True, help="Path to experiment.yaml")
    parser.add_argument("--data-dir", required=True, help="Path to canonical dataset cache")
    parser.add_argument("--output-dir", required=True, help="Directory to write checkpoints and predictions")
    args = parser.parse_args()
    summary = train_experiment(args.config, args.data_dir, args.output_dir)
    print(json.dumps(summary["val_metrics"]))


if __name__ == "__main__":
    main()
