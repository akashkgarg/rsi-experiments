"""Generic dataset directory / NPZ / Parquet adapter for custom user-supplied action datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq


def prepare_generic_dataset(
    source_path: str | Path,
    cache_dir: str | Path,
    dt: float = 0.1,
    seed: int = 42,
) -> Path:
    """Ingest a user-supplied folder of .npz or .parquet files into the canonical RSI-Action cache."""
    src = Path(source_path)
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pass-through if already canonicalized
    if (src / "metadata.json").exists() and (src / "train.npz").exists() and (src / "val.npz").exists():
        if src.resolve() != out_dir.resolve():
            for p in src.glob("*"):
                if p.is_file():
                    (out_dir / p.name).write_bytes(p.read_bytes())
        return out_dir

    records: dict[str, list[np.ndarray]] = {}
    if src.is_file() and src.suffix == ".npz":
        npz_files = [src]
    else:
        npz_files = sorted(src.glob("*.npz"))

    if npz_files:
        for f in npz_files:
            d = np.load(f, allow_pickle=False)
            for k in d.files:
                records.setdefault(k, []).append(d[k])
        merged = {k: np.concatenate(v, axis=0) if v[0].ndim > 0 else np.array(v) for k, v in records.items()}
    else:
        pq_files = [src] if (src.is_file() and src.suffix == ".parquet") else sorted(src.glob("*.parquet"))
        if not pq_files:
            raise ValueError(f"Unsupported dataset source at {src}: expected canonical dir, .npz, or .parquet")
        tables = [pq.read_table(f) for f in pq_files]
        df_dict = {col: np.stack(tables[0][col].to_pylist()) for col in tables[0].column_names}
        merged = df_dict

    action_key = next((k for k in ("actions", "action", "future_traj", "target", "y") if k in merged), None)
    if action_key is None:
        raise ValueError(f"Could not auto-detect target action array in keys: {list(merged.keys())}")

    actions = np.asarray(merged[action_key], dtype=np.float32)
    if actions.ndim == 2:
        actions = actions[:, None, :]
    n_total, t_fut, _ = actions.shape

    action_mask = (
        np.asarray(merged["action_mask"], dtype=bool)
        if "action_mask" in merged
        else np.ones((n_total, t_fut), dtype=bool)
    )

    canonical: dict[str, Any] = {
        "sample_id": np.array([f"sample_{i:06d}" for i in range(n_total)]),
        "actions": actions,
        "action_mask": action_mask,
    }

    state_key = next((k for k in ("state_seq", "obs", "state", "past_traj", "x") if k in merged), None)
    if state_key is not None:
        s = np.asarray(merged[state_key], dtype=np.float32)
        if s.ndim == 2:
            s = s[:, None, :]
        canonical["state_seq"] = s
        canonical["state_mask"] = np.ones(s.shape[:2], dtype=bool)
        if s.shape[-1] >= 2 and s.shape[1] >= 2:
            pos0 = s[:, -1, :2]
            vel0 = (s[:, -1, :2] - s[:, -2, :2]) / max(dt, 1e-4)
            canonical["ego_pos0"] = pos0.astype(np.float32)
            canonical["ego_vel0"] = vel0.astype(np.float32)
            canonical["ego_speed0"] = np.linalg.norm(vel0, axis=-1).astype(np.float32)
            canonical["ego_yaw0"] = np.arctan2(vel0[:, 1], vel0[:, 0]).astype(np.float32)

    for k, v in merged.items():
        if k.startswith(("img_", "poly_", "ctx_")) and k not in canonical:
            canonical[k] = v

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    n_val = max(1, int(0.15 * n_total))
    n_test = max(1, int(0.15 * n_total))
    n_train = max(1, n_total - n_val - n_test)
    splits = {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }

    for sname, idx in splits.items():
        np.savez_compressed(out_dir / f"{sname}.npz", **{k: v[idx] for k, v in canonical.items()})

    metadata = {
        "dataset_name": src.stem,
        "source_path": str(src),
        "description": f"Auto-ingested action dataset from {src}",
        "dt": dt,
        "splits": {k: int(len(v)) for k, v in splits.items()},
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return out_dir
