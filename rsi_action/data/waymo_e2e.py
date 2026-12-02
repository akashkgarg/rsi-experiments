"""Waymo Open Dataset End-to-End Driving (WOD-E2E) pure-Python streaming TFRecord/Protobuf adapter."""

from __future__ import annotations

import io
import json
import os
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image


REPO_ID = "syp115/waymo_e2e"
DT_E2E = 0.25  # 4 Hz past (16 steps = 4.0s) and future (20 steps = 5.0s)

# CameraName.Name enum from waymo_open_dataset/dataset.proto
CAM_FRONT = 1
CAM_FRONT_LEFT = 2
CAM_FRONT_RIGHT = 3
SELECTED_CAMS = {
    CAM_FRONT: "front",
    CAM_FRONT_LEFT: "front_left",
    CAM_FRONT_RIGHT: "front_right",
}


def _iter_proto_fields(data: bytes | memoryview) -> Iterator[tuple[int, int, Any]]:
    """Minimal zero-dependency Protobuf wire-format reader."""
    mv = memoryview(data)
    pos = 0
    n = len(mv)
    while pos < n:
        tag = 0
        shift = 0
        while True:
            if pos >= n:
                return
            b = mv[pos]
            pos += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 0:  # varint
            val = 0
            shift = 0
            while True:
                b = mv[pos]
                pos += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            yield field_num, wire_type, val
        elif wire_type == 1:  # 64-bit
            yield field_num, wire_type, mv[pos : pos + 8]
            pos += 8
        elif wire_type == 2:  # length-delimited
            ln = 0
            shift = 0
            while True:
                b = mv[pos]
                pos += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            yield field_num, wire_type, mv[pos : pos + ln]
            pos += ln
        elif wire_type == 5:  # 32-bit
            yield field_num, wire_type, mv[pos : pos + 4]
            pos += 4
        else:
            return


def _parse_ego_trajectory_states(buf: memoryview) -> dict[int, np.ndarray]:
    """Decode EgoTrajectoryStates (pos_x=1, pos_y=2, pos_z=3, vel_x=4, vel_y=5, accel_x=6, accel_y=7)."""
    raw: dict[int, list[float]] = {}
    packed: dict[int, np.ndarray] = {}
    for fn, wt, val in _iter_proto_fields(buf):
        if 1 <= fn <= 7:
            if wt == 2:
                arr = np.frombuffer(val, dtype="<f4").astype(np.float32, copy=True)
                if fn in packed:
                    packed[fn] = np.concatenate([packed[fn], arr])
                else:
                    packed[fn] = arr
            elif wt == 5:
                raw.setdefault(fn, []).append(struct.unpack("<f", val)[0])
    out: dict[int, np.ndarray] = dict(packed)
    for fn, vals in raw.items():
        arr = np.asarray(vals, dtype=np.float32)
        out[fn] = np.concatenate([out[fn], arr]) if fn in out else arr
    return out


def decode_e2ed_record(
    record_bytes: bytes | memoryview,
    image_size: tuple[int, int] = (96, 160),  # (H, W)
) -> dict[str, Any] | None:
    """Decode one Waymo E2EDFrame record into numpy arrays + resized surround camera images."""
    context_name = ""
    cam_jpegs: dict[str, bytes] = {}
    past_states: dict[int, np.ndarray] = {}
    future_states: dict[int, np.ndarray] = {}
    intent = 0

    for fn, wt, val in _iter_proto_fields(record_bytes):
        if fn == 1 and wt == 2:  # Frame
            for ffn, fwt, fval in _iter_proto_fields(val):
                if ffn == 1 and fwt == 2:  # Context
                    for cfn, cwt, cval in _iter_proto_fields(fval):
                        if cfn == 1 and cwt == 2:
                            context_name = bytes(cval).decode("utf-8", errors="ignore")
                elif ffn == 4 and fwt == 2:  # CameraImage
                    cname = 0
                    img_bytes: memoryview | None = None
                    for ifn, iwt, ival in _iter_proto_fields(fval):
                        if ifn == 1 and iwt == 0:
                            cname = int(ival)
                        elif ifn == 2 and iwt == 2:
                            img_bytes = ival
                    if cname in SELECTED_CAMS and img_bytes is not None:
                        cam_jpegs[SELECTED_CAMS[cname]] = bytes(img_bytes)
        elif fn == 5 and wt == 2:
            future_states = _parse_ego_trajectory_states(val)
        elif fn == 6 and wt == 2:
            past_states = _parse_ego_trajectory_states(val)
        elif fn == 7 and wt == 0:
            intent = int(val)

    if 1 not in future_states or 2 not in future_states:
        return None
    if 1 not in past_states or 2 not in past_states:
        return None
    if not all(c in cam_jpegs for c in ("front", "front_left", "front_right")):
        return None

    fut_x, fut_y = future_states[1], future_states[2]
    t_fut = min(len(fut_x), len(fut_y))
    if t_fut < 20:
        return None
    fut_xy = np.stack([fut_x[:20], fut_y[:20]], axis=-1).astype(np.float32)  # (20, 2)

    px = past_states[1]
    py = past_states[2]
    vx = past_states.get(4, np.zeros_like(px))
    vy = past_states.get(5, np.zeros_like(py))
    ax = past_states.get(6, np.zeros_like(px))
    ay = past_states.get(7, np.zeros_like(py))
    t_past = min(len(px), len(py), len(vx), len(vy), len(ax), len(ay))
    if t_past < 16:
        return None
    past_kin = np.stack(
        [px[-16:], py[-16:], vx[-16:], vy[-16:], ax[-16:], ay[-16:]],
        axis=-1,
    ).astype(np.float32)  # (16, 6)

    h, w = image_size
    decoded_cams: dict[str, np.ndarray] = {}
    for cname in ("front", "front_left", "front_right"):
        with Image.open(io.BytesIO(cam_jpegs[cname])) as im:
            im_rgb = im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
            arr = np.asarray(im_rgb, dtype=np.uint8).transpose(2, 0, 1)[None, ...]  # (1, 3, H, W)
            decoded_cams[cname] = arr

    pos0 = past_kin[-1, :2].copy()
    vel0 = past_kin[-1, 2:4].copy()
    speed0 = float(np.linalg.norm(vel0))
    yaw0 = float(np.arctan2(vel0[1], vel0[0])) if speed0 > 0.2 else 0.0

    return {
        "sample_id": context_name or "unknown",
        "segment_id": context_name.rsplit("-", 1)[0] if "-" in context_name else context_name,
        "past_kin": past_kin,
        "fut_xy": fut_xy,
        "intent": intent,
        "cams": decoded_cams,
        "pos0": pos0,
        "vel0": vel0,
        "speed0": speed0,
        "yaw0": yaw0,
    }


def iter_tfrecord_records_from_stream(
    url: str,
    max_records: int,
    max_bytes: int = 450 * 1024 * 1024,
    headers: dict[str, str] | None = None,
) -> Iterator[bytes]:
    """Stream complete TFRecord entries over HTTP Range without downloading multi-GB unused tails."""
    req_headers = dict(headers or {})
    req_headers["Range"] = f"bytes=0-{max_bytes - 1}"
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token and "Authorization" not in req_headers:
        req_headers["Authorization"] = f"Bearer {hf_token}"

    req = urllib.request.Request(url, headers=req_headers)
    count = 0
    with urllib.request.urlopen(req, timeout=60) as resp:
        while count < max_records:
            hdr = resp.read(12)
            if len(hdr) < 12:
                break
            length = struct.unpack("<Q", hdr[:8])[0]
            if length == 0 or length > 25 * 1024 * 1024:
                break
            payload = bytearray()
            remaining = length
            while remaining > 0:
                chunk = resp.read(min(remaining, 1024 * 1024))
                if not chunk:
                    break
                payload.extend(chunk)
                remaining -= len(chunk)
            if len(payload) < length:
                break
            crc_tail = resp.read(4)
            if len(crc_tail) < 4:
                break
            count += 1
            yield bytes(payload)


def _list_hf_shards() -> tuple[list[str], list[str]]:
    url = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main"
    req = urllib.request.Request(url)
    files = json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
    train_shards = sorted(f["path"] for f in files if f["path"].startswith("training_") and ".tfrecord-" in f["path"])
    val_shards = sorted(f["path"] for f in files if f["path"].startswith("val_") and ".tfrecord-" in f["path"])
    return train_shards, val_shards


def _fetch_shard_samples(
    shard_path: str,
    max_records: int,
    image_size: tuple[int, int],
) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/{shard_path}"
    max_bytes = max(35 * 1024 * 1024, max_records * 2_500_000)
    out: list[dict[str, Any]] = []
    for raw_rec in iter_tfrecord_records_from_stream(url, max_records=max_records, max_bytes=max_bytes):
        parsed = decode_e2ed_record(raw_rec, image_size=image_size)
        if parsed is not None:
            out.append(parsed)
    return out


def prepare_waymo_e2e(
    cache_dir: str | Path,
    num_train: int = 1600,
    num_val: int = 320,
    num_test: int = 320,
    image_size: tuple[int, int] = (96, 160),
    force: bool = False,
) -> Path:
    """Stream diverse multi-shard Waymo End-to-End Driving records into fast canonical .npz caches."""
    out_dir = Path(cache_dir)
    if not force and (out_dir / "train.npz").exists() and (out_dir / "val.npz").exists():
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    train_shards, val_shards = _list_hf_shards()
    if not train_shards or not val_shards:
        raise RuntimeError(f"Could not list shards from {REPO_ID}")

    # Sample evenly spaced shards across the full dataset for weather/city/maneuver diversity
    n_train_shards = min(16, len(train_shards))
    picked_train = [train_shards[i * len(train_shards) // n_train_shards] for i in range(n_train_shards)]
    per_train_shard = int(np.ceil(num_train / n_train_shards)) + 4

    n_eval_shards = min(12, len(val_shards))
    picked_eval = [val_shards[i * len(val_shards) // n_eval_shards] for i in range(n_eval_shards)]
    per_eval_shard = int(np.ceil((num_val + num_test) / n_eval_shards)) + 4

    with ThreadPoolExecutor(max_workers=8) as pool:
        train_futures = [pool.submit(_fetch_shard_samples, sp, per_train_shard, image_size) for sp in picked_train]
        eval_futures = [pool.submit(_fetch_shard_samples, sp, per_eval_shard, image_size) for sp in picked_eval]
        train_samples = [item for fut in train_futures for item in fut.result()][:num_train]
        # Disjoint shards for val vs test so driving segments never overlap
        half = n_eval_shards // 2
        val_samples = [item for fut in eval_futures[:half] for item in fut.result()][:num_val]
        test_samples = [item for fut in eval_futures[half:] for item in fut.result()][:num_test]

    def _pack_split(samples: list[dict[str, Any]], split_name: str) -> None:
        n = len(samples)
        if n == 0:
            raise RuntimeError(f"Collected 0 samples for split {split_name}")
        split_arrays = {
            "sample_id": np.array([s["sample_id"] for s in samples]),
            "state_seq": np.stack([s["past_kin"] for s in samples], axis=0),
            "state_mask": np.ones((n, 16), dtype=bool),
            "img_front": np.stack([s["cams"]["front"] for s in samples], axis=0),
            "img_front_left": np.stack([s["cams"]["front_left"] for s in samples], axis=0),
            "img_front_right": np.stack([s["cams"]["front_right"] for s in samples], axis=0),
            "ctx_intent": np.array([s["intent"] for s in samples], dtype=np.int64),
            "actions": np.stack([s["fut_xy"] for s in samples], axis=0),
            "action_mask": np.ones((n, 20), dtype=bool),
            "ego_pos0": np.stack([s["pos0"] for s in samples], axis=0),
            "ego_vel0": np.stack([s["vel0"] for s in samples], axis=0),
            "ego_speed0": np.array([s["speed0"] for s in samples], dtype=np.float32),
            "ego_yaw0": np.array([s["yaw0"] for s in samples], dtype=np.float32),
        }
        np.savez_compressed(out_dir / f"{split_name}.npz", **split_arrays)

    _pack_split(train_samples, "train")
    _pack_split(val_samples, "val")
    _pack_split(test_samples, "test")

    metadata = {
        "dataset_name": "waymo_e2e",
        "source_repo": REPO_ID,
        "description": "Waymo End-to-End Driving (WOD-E2E): 3 surround cameras (front, front_left, front_right) + 4s ego kinematics + route intent -> 5.0s (20-step @ 4Hz) future ego trajectory actions",
        "dt": DT_E2E,
        "dt_past": DT_E2E,
        "image_size": list(image_size),
        "splits": {
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples),
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return out_dir
