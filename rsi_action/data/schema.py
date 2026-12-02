"""Canonical schema and PyTorch Dataset for arbitrary action-prediction datasets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class CanonicalActionBatch:
    """Unified batch representation across state, polyline/map, and vision-to-action datasets."""

    sample_id: list[str]
    actions: torch.Tensor  # [B, T_fut, D_act] float32
    action_mask: torch.Tensor  # [B, T_fut] bool
    state_seq: torch.Tensor | None = None  # [B, T_past, D_state] float32
    state_mask: torch.Tensor | None = None  # [B, T_past] bool
    polylines: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    images: dict[str, torch.Tensor] = field(default_factory=dict)  # cam -> [B, T_img, 3, H, W] uint8 or float32
    context: dict[str, torch.Tensor] = field(default_factory=dict)  # key -> [B, ...]
    ego_kinematics: dict[str, torch.Tensor] = field(default_factory=dict)  # pos0, vel0, speed0, yaw0
    dt: float = 0.1

    def to(self, device: torch.device | str, non_blocking: bool = True) -> "CanonicalActionBatch":
        return CanonicalActionBatch(
            sample_id=self.sample_id,
            actions=self.actions.to(device, non_blocking=non_blocking),
            action_mask=self.action_mask.to(device, non_blocking=non_blocking),
            state_seq=self.state_seq.to(device, non_blocking=non_blocking) if self.state_seq is not None else None,
            state_mask=self.state_mask.to(device, non_blocking=non_blocking) if self.state_mask is not None else None,
            polylines={
                k: (v[0].to(device, non_blocking=non_blocking), v[1].to(device, non_blocking=non_blocking))
                for k, v in self.polylines.items()
            },
            images={k: v.to(device, non_blocking=non_blocking) for k, v in self.images.items()},
            context={k: v.to(device, non_blocking=non_blocking) for k, v in self.context.items()},
            ego_kinematics={k: v.to(device, non_blocking=non_blocking) for k, v in self.ego_kinematics.items()},
            dt=self.dt,
        )


class CanonicalActionDataset(Dataset):
    """Memory-resident / cached canonical dataset backed by standardized .npz split files."""

    def __init__(self, cache_dir: str | Path, split: str = "train"):
        self.cache_dir = Path(cache_dir)
        self.split = split
        meta_path = self.cache_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing dataset metadata at {meta_path}")
        self.metadata: dict[str, Any] = json.loads(meta_path.read_text())
        self.dt = float(self.metadata.get("dt", 0.1))

        split_path = self.cache_dir / f"{split}.npz"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing split file at {split_path}")

        raw = np.load(split_path, allow_pickle=False)
        self.arrays: dict[str, np.ndarray] = {k: raw[k] for k in raw.files}

        self.actions = torch.from_numpy(self.arrays["actions"]).float()
        self.action_mask = torch.from_numpy(self.arrays["action_mask"]).bool()
        n = self.actions.shape[0]

        if "sample_id" in self.arrays:
            self.sample_ids = [str(x) for x in self.arrays["sample_id"].tolist()]
        else:
            self.sample_ids = [f"{split}_{i:06d}" for i in range(n)]

        self.state_seq = (
            torch.from_numpy(self.arrays["state_seq"]).float() if "state_seq" in self.arrays else None
        )
        self.state_mask = (
            torch.from_numpy(self.arrays["state_mask"]).bool() if "state_mask" in self.arrays else None
        )

        self.polylines: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for key in list(self.arrays.keys()):
            if key.startswith("poly_") and not key.endswith("_mask"):
                name = key[len("poly_") :]
                mask_key = f"poly_{name}_mask"
                pts = torch.from_numpy(self.arrays[key]).float()
                msk = (
                    torch.from_numpy(self.arrays[mask_key]).bool()
                    if mask_key in self.arrays
                    else torch.ones(pts.shape[:-1], dtype=torch.bool)
                )
                self.polylines[name] = (pts, msk)

        self.images: dict[str, torch.Tensor] = {}
        for key in list(self.arrays.keys()):
            if key.startswith("img_"):
                cam = key[len("img_") :]
                # Keep uint8 in host RAM; convert on GPU in representation module
                self.images[cam] = torch.from_numpy(self.arrays[key])

        self.context: dict[str, torch.Tensor] = {}
        for key in list(self.arrays.keys()):
            if key.startswith("ctx_"):
                cname = key[len("ctx_") :]
                arr = self.arrays[key]
                t = torch.from_numpy(arr)
                if arr.dtype.kind in ("i", "u"):
                    t = t.long()
                else:
                    t = t.float()
                self.context[cname] = t

        self.ego_kinematics: dict[str, torch.Tensor] = {}
        for key in ("pos0", "vel0", "speed0", "yaw0"):
            ekey = f"ego_{key}"
            if ekey in self.arrays:
                self.ego_kinematics[key] = torch.from_numpy(self.arrays[ekey]).float()

    def __len__(self) -> int:
        return self.actions.shape[0]

    def __getitem__(self, idx: int) -> int:
        return idx

    def collate_indices(self, indices: list[int]) -> CanonicalActionBatch:
        idx = torch.as_tensor(indices, dtype=torch.long)
        return CanonicalActionBatch(
            sample_id=[self.sample_ids[i] for i in indices],
            actions=self.actions[idx],
            action_mask=self.action_mask[idx],
            state_seq=self.state_seq[idx] if self.state_seq is not None else None,
            state_mask=self.state_mask[idx] if self.state_mask is not None else None,
            polylines={k: (v[0][idx], v[1][idx]) for k, v in self.polylines.items()},
            images={k: v[idx] for k, v in self.images.items()},
            context={k: v[idx] for k, v in self.context.items()},
            ego_kinematics={k: v[idx] for k, v in self.ego_kinematics.items()},
            dt=self.dt,
        )

    def make_loader(
        self,
        batch_size: int = 64,
        shuffle: bool = False,
        num_workers: int = 0,
        drop_last: bool = False,
        seed: int = 42,
    ) -> DataLoader:
        gen = torch.Generator()
        gen.manual_seed(seed)
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            drop_last=drop_last,
            collate_fn=self.collate_indices,
            pin_memory=torch.cuda.is_available(),
            generator=gen if shuffle else None,
        )


def compute_split_sha256(cache_dir: str | Path, split: str = "val") -> str:
    """Compute cryptographic digest of ground-truth split targets to prevent evaluation tampering."""
    split_path = Path(cache_dir) / f"{split}.npz"
    h = hashlib.sha256()
    with split_path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()
