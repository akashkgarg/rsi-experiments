"""Train a small correction head on top of a frozen LIBERO base policy and score the composed policy.

The head predicts `demonstrated command - base top-1 command` from normalized proprioception, the task
id, and the base command itself. Its last layer starts at zero, so the composed policy starts as the base.
Run with the base checkpoint's worktree on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

GROUPS = {"translation": [0, 1, 2], "rotation": [3, 4, 5], "gripper": [6]}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def base_top1(model: nn.Module, ds: Any, device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    for batch in ds.make_loader(batch_size=256, shuffle=False):
        b = batch.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            trajs, probs = model.forward_eval(b)
        k = torch.argmax(probs, dim=-1)
        out.append(trajs[torch.arange(trajs.shape[0], device=device), k].float().cpu().numpy())
    return np.concatenate(out)


def load_base(ckpt: Path, data_dir: Path, device: torch.device) -> nn.Module:
    from rsi_action.data.schema import CanonicalActionDataset
    from workspace_template.train import ActionPolicyModel

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    train_ds = CanonicalActionDataset(data_dir, "train")
    model = ActionPolicyModel(
        cfg=cfg,
        dataset_meta=train_ds.metadata,
        horizon=train_ds.actions.shape[1],
        action_dim=train_ds.actions.shape[2],
        dt=train_ds.dt,
    ).to(device)
    seed = int(cfg.get("training", {}).get("seed", 42))
    bsz = int(cfg.get("training", {}).get("batch_size", 64))
    init = next(iter(train_ds.make_loader(batch_size=bsz, shuffle=True, seed=seed))).to(device)
    with torch.no_grad():
        model.forward_eval(init)
    model.load_state_dict(payload["state_dict"], strict=False)
    return model


def features(ds: Any, base: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
    mean = np.asarray(meta["state_mean"], dtype=np.float32)
    std = np.asarray(meta["state_std"], dtype=np.float32)
    state = ((ds.state_seq.numpy() - mean) / std).reshape(len(ds), -1)
    intent = np.eye(int(meta["num_intents"]), dtype=np.float32)[ds.context["intent"].numpy()]
    return np.concatenate([state, intent, base.reshape(len(ds), -1)], axis=1).astype(np.float32)


class ResidualHead(nn.Module):
    def __init__(self, in_dim: int, out_shape: tuple[int, int], hidden: int, dropout: float):
        super().__init__()
        self.out_shape = out_shape
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_shape[0] * out_shape[1]),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1, *self.out_shape)


def group_errors(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    m = mask.astype(bool)
    return {
        f"{name}_mean_l2": round(float(np.linalg.norm(pred[..., dims] - gt[..., dims], axis=-1)[m].mean()), 5)
        for name, dims in GROUPS.items()
    }


def score(pred: np.ndarray, ds: Any) -> dict[str, Any]:
    from rsi_action.eval.evaluator import evaluate_predictions

    gt = ds.actions.numpy()
    mask = ds.action_mask.numpy()
    m = evaluate_predictions(pred_trajs=pred, gt_trajs=gt, gt_mask=mask, dt=ds.dt)
    keep = ("composite_score", "ADE", "FDE", "ComfortJerk", "split_sha256", "evaluator_sha256")
    out = {k: m[k] for k in keep if k in m}
    out.update(group_errors(pred, gt, mask))
    return out


def main() -> None:
    from rsi_action.data.schema import CanonicalActionDataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = {s: CanonicalActionDataset(data_dir, s) for s in ("train", "val", "test")}
    meta = splits["train"].metadata
    base_model = load_base(Path(args.base_ckpt), data_dir, device)
    base = {s: base_top1(base_model, ds, device) for s, ds in splits.items()}
    del base_model

    x = {s: torch.from_numpy(features(ds, base[s], meta)).to(device) for s, ds in splits.items()}
    resid_target = torch.from_numpy(splits["train"].actions.numpy() - base["train"]).to(device)
    train_mask = splits["train"].action_mask.to(device).float()

    x_mean = x["train"].mean(0, keepdim=True)
    x_std = x["train"].std(0, keepdim=True).clamp_min(1e-4)
    xn = {s: (v - x_mean) / x_std for s, v in x.items()}

    horizon, act_dim = splits["train"].actions.shape[1:]
    head = ResidualHead(xn["train"].shape[1], (horizon, act_dim), args.hidden, args.dropout).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.HuberLoss(reduction="none", delta=1.0)

    @torch.no_grad()
    def composed(split: str) -> np.ndarray:
        head.eval()
        return base[split] + head(xn[split]).float().cpu().numpy()

    from rsi_action.eval.evaluator import evaluate_predictions

    def val_ade() -> float:
        ds = splits["val"]
        return float(
            evaluate_predictions(
                pred_trajs=composed("val"), gt_trajs=ds.actions.numpy(), gt_mask=ds.action_mask.numpy(), dt=ds.dt
            )["ADE"]
        )

    best_val = val_ade()
    best_epoch = 0
    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    history = [{"epoch": 0, "val_ADE": round(best_val, 5)}]
    n = xn["train"].shape[0]
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    for epoch in range(1, args.epochs + 1):
        head.train()
        perm = torch.randperm(n, generator=gen).to(device)
        losses = []
        for s in range(0, n, args.batch_size):
            idx = perm[s : s + args.batch_size]
            pred = head(xn["train"][idx])
            per = loss_fn(pred, resid_target[idx]).mean(-1)
            loss = (per * train_mask[idx]).sum() / train_mask[idx].sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        if epoch % 5 == 0 or epoch == args.epochs:
            v = val_ade()
            history.append({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 6), "val_ADE": round(v, 5)})
            if v < best_val:
                best_val, best_epoch = v, epoch
                best_state = {k: v_.detach().clone() for k, v_ in head.state_dict().items()}

    head.load_state_dict(best_state)
    resid_l2 = {
        s: round(float(np.linalg.norm(splits[s].actions.numpy() - base[s], axis=-1).mean()), 5) for s in splits
    }
    summary = {
        "args": vars(args),
        "best_epoch": best_epoch,
        "base_residual_mean_l2": resid_l2,
        "base": {s: score(base[s], splits[s]) for s in ("val", "test")},
        "composed": {s: score(composed(s), splits[s]) for s in ("val", "test")},
        "history": history,
    }
    torch.save({"args": vars(args), "state_dict": best_state, "x_mean": x_mean.cpu(), "x_std": x_std.cpu()}, out_dir / "residual_head.pt")
    np.savez_compressed(out_dir / "test_predictions.npz", composed=composed("test"), base=base["test"])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("best_epoch", "base", "composed")}, indent=1))


if __name__ == "__main__":
    main()
