"""Modular and agent-editable input representation module."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsi_action.data.schema import CanonicalActionBatch
from workspace_template.custom_modules import custom_input_transform


def build_fourier_features(x: torch.Tensor, num_bands: int = 4) -> torch.Tensor:
    """Multi-scale sinusoidal positional encoding over continuous coordinates."""
    if num_bands <= 0:
        return x
    freqs = (2.0 ** torch.arange(num_bands, device=x.device, dtype=x.dtype)) * math.pi * 0.05
    # x: [..., D] -> [..., D, B]
    scaled = x.unsqueeze(-1) * freqs
    feats = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1).flatten(-2)
    return torch.cat([x, feats], dim=-1)


def rotate_2d(xy: torch.Tensor, cos_a: torch.Tensor, sin_a: torch.Tensor) -> torch.Tensor:
    """Rotate 2D vectors [..., 2] by angle a where cos_a, sin_a broadcast to [...]."""
    x = xy[..., 0]
    y = xy[..., 1]
    rx = x * cos_a - y * sin_a
    ry = x * sin_a + y * cos_a
    return torch.stack([rx, ry], dim=-1)


class InputRepresentation(nn.Module):
    """Transforms CanonicalActionBatch into structured neural representations + inverse frame metadata."""

    def __init__(self, cfg: dict[str, Any], dataset_meta: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        rep_cfg = cfg.get("representation", {})
        self.ego_se2_align: bool = bool(rep_cfg.get("ego_se2_align", False))
        self.ego_center_origin: bool = bool(rep_cfg.get("ego_center_origin", True))
        self.state_features: str = str(rep_cfg.get("state_features", "pos_only"))  # pos_only | kinematic | fourier_kinematic
        self.num_fourier_bands: int = int(rep_cfg.get("num_fourier_bands", 4))
        self.polyline_features: str = str(rep_cfg.get("polyline_features", "none"))  # none | endpoints | point_vectors
        self.top_k_map_polylines: int = int(rep_cfg.get("top_k_map_polylines", 64))
        self.camera_mode: str = str(rep_cfg.get("camera_mode", "auto"))  # auto | none | front_only | surround_3cam | panoramic_concat
        self.image_crop_top_frac: float = float(rep_cfg.get("image_crop_top_frac", 0.0))
        self.image_scale: float = float(rep_cfg.get("image_scale", 1.0))
        self.kinematic_noise_std: float = float(rep_cfg.get("kinematic_noise_std", 0.0))
        self.se2_aug_deg: float = float(rep_cfg.get("se2_aug_deg", 0.0))
        self.dt_past: float = float(dataset_meta.get("dt_past", dataset_meta.get("dt", 0.1)))

        # ImageNet normalization buffers
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def apply_train_se2_augmentation(self, batch: CanonicalActionBatch) -> CanonicalActionBatch:
        """Optional global SE(2) rotation augmentation for purely geometric scenes (no unrotated cameras)."""
        if not self.training or self.se2_aug_deg <= 0.0 or len(batch.images) > 0:
            return batch
        b = batch.actions.shape[0]
        device = batch.actions.device
        max_rad = math.radians(self.se2_aug_deg)
        ang = (torch.rand(b, device=device) * 2.0 - 1.0) * max_rad
        ca, sa = torch.cos(ang), torch.sin(ang)

        new_actions = batch.actions.clone()
        if new_actions.shape[-1] >= 2:
            new_actions[..., :2] = rotate_2d(new_actions[..., :2], ca[:, None], sa[:, None])

        new_state = None
        if batch.state_seq is not None:
            new_state = batch.state_seq.clone()
            for sl in (slice(0, 2), slice(2, 4), slice(4, 6)):
                if new_state.shape[-1] >= sl.stop:
                    new_state[..., sl] = rotate_2d(new_state[..., sl], ca[:, None], sa[:, None])

        new_polys = {}
        for k, (pts, msk) in batch.polylines.items():
            p2 = pts.clone()
            if p2.shape[-1] >= 2:
                p2[..., :2] = rotate_2d(p2[..., :2], ca[:, None, None], sa[:, None, None])
            new_polys[k] = (p2, msk)

        new_ego = dict(batch.ego_kinematics)
        if "pos0" in new_ego:
            new_ego["pos0"] = rotate_2d(new_ego["pos0"], ca, sa)
        if "vel0" in new_ego:
            new_ego["vel0"] = rotate_2d(new_ego["vel0"], ca, sa)
        if "yaw0" in new_ego:
            new_ego["yaw0"] = new_ego["yaw0"] + ang

        return CanonicalActionBatch(
            sample_id=batch.sample_id,
            actions=new_actions,
            action_mask=batch.action_mask,
            state_seq=new_state,
            state_mask=batch.state_mask,
            polylines=new_polys,
            images=batch.images,
            context=batch.context,
            ego_kinematics=new_ego,
            dt=batch.dt,
        )

    def forward(self, batch: CanonicalActionBatch) -> dict[str, Any]:
        device = batch.actions.device
        bsz = batch.actions.shape[0]

        pos0 = batch.ego_kinematics.get("pos0", torch.zeros(bsz, 2, device=device))
        vel0 = batch.ego_kinematics.get("vel0", torch.zeros(bsz, 2, device=device))
        speed0 = batch.ego_kinematics.get("speed0", torch.zeros(bsz, device=device))
        yaw0 = batch.ego_kinematics.get("yaw0", torch.zeros(bsz, device=device))

        origin = pos0 if self.ego_center_origin else torch.zeros_like(pos0)
        align_yaw = yaw0 if self.ego_se2_align else torch.zeros_like(yaw0)
        cos_neg = torch.cos(-align_yaw)
        sin_neg = torch.sin(-align_yaw)

        # 1. State sequence encoding: [B, T_past, D_s]
        state_tensor = None
        state_mask = batch.state_mask
        if batch.state_seq is not None:
            s = batch.state_seq.clone()
            if self.training and self.kinematic_noise_std > 0.0:
                s = s + torch.randn_like(s) * self.kinematic_noise_std
            if s.shape[-1] >= 2:
                s[..., :2] = rotate_2d(s[..., :2] - origin[:, None, :], cos_neg[:, None], sin_neg[:, None])
            if s.shape[-1] >= 4:
                s[..., 2:4] = rotate_2d(s[..., 2:4], cos_neg[:, None], sin_neg[:, None])
            if s.shape[-1] >= 6:
                s[..., 4:6] = rotate_2d(s[..., 4:6], cos_neg[:, None], sin_neg[:, None])

            if self.state_features == "pos_only":
                state_tensor = s[..., :2]
            else:
                xy = s[..., :2]
                t_past = xy.shape[1]
                if s.shape[-1] >= 4:
                    vel = s[..., 2:4]
                else:
                    vel = torch.zeros_like(xy)
                    vel[:, 1:] = (xy[:, 1:] - xy[:, :-1]) / max(self.dt_past, 1e-3)
                    vel[:, 0] = vel[:, 1]
                if s.shape[-1] >= 6:
                    acc = s[..., 4:6]
                else:
                    acc = torch.zeros_like(vel)
                    acc[:, 1:] = (vel[:, 1:] - vel[:, :-1]) / max(self.dt_past, 1e-3)
                    acc[:, 0] = acc[:, 1]

                spd = torch.linalg.norm(vel, dim=-1, keepdim=True)
                hdg = torch.atan2(vel[..., 1:2], vel[..., 0:1] + 1e-6)
                t_rel = torch.linspace(-1.0, 0.0, t_past, device=device, dtype=xy.dtype).view(1, t_past, 1).expand(bsz, -1, -1)
                kin = torch.cat([xy, vel, acc, spd, torch.cos(hdg), torch.sin(hdg), t_rel], dim=-1)
                if self.state_features == "fourier_kinematic":
                    xy_f = build_fourier_features(xy, self.num_fourier_bands)
                    state_tensor = torch.cat([kin, xy_f[..., 2:]], dim=-1)
                else:
                    state_tensor = kin

            if state_mask is not None:
                state_tensor = state_tensor * state_mask.unsqueeze(-1).to(state_tensor.dtype)

        # 2. Polyline encoding (agents + map): [B, N_poly, P, D_poly], mask [B, N_poly, P]
        poly_tokens = None
        poly_mask = None
        if self.polyline_features != "none" and len(batch.polylines) > 0:
            encoded_groups = []
            encoded_masks = []
            max_p = max(v[0].shape[2] for v in batch.polylines.values())

            for g_idx, (gname, (pts_raw, msk_raw)) in enumerate(sorted(batch.polylines.items())):
                pts = pts_raw.clone()
                msk = msk_raw.clone()
                if pts.shape[-1] >= 2:
                    pts[..., :2] = rotate_2d(pts[..., :2] - origin[:, None, None, :], cos_neg[:, None, None], sin_neg[:, None, None])

                # Filter top-K closest map polylines to ego origin
                if "map" in gname and self.top_k_map_polylines > 0 and pts.shape[1] > self.top_k_map_polylines:
                    valid_any = msk.any(dim=-1)  # [B, N]
                    dist_pts = torch.linalg.norm(pts[..., :2], dim=-1)  # [B, N, P]
                    dist_pts = dist_pts.masked_fill(~msk, 1e6)
                    min_dist = dist_pts.min(dim=-1).values.masked_fill(~valid_any, 1e6)  # [B, N]
                    topk_idx = torch.topk(min_dist, k=self.top_k_map_polylines, dim=-1, largest=False).indices
                    pts = torch.gather(pts, 1, topk_idx[:, :, None, None].expand(-1, -1, pts.shape[2], pts.shape[3]))
                    msk = torch.gather(msk, 1, topk_idx[:, :, None].expand(-1, -1, msk.shape[2]))

                # Pad point axis P to max_p across groups so agents (21) and map (20) share tensor width
                p_cur = pts.shape[2]
                if p_cur < max_p:
                    pad_p = max_p - p_cur
                    pts = F.pad(pts, (0, 0, 0, pad_p))
                    msk = F.pad(msk, (0, pad_p), value=False)

                xy = pts[..., :2]
                if self.polyline_features == "endpoints":
                    # Compact summary replicated across 3 canonical points [start, mid, last]
                    d_ego = torch.linalg.norm(xy, dim=-1, keepdim=True)
                    type_id = torch.full_like(d_ego, float(g_idx))
                    feat = torch.cat([xy, d_ego, type_id], dim=-1) * msk.unsqueeze(-1).to(xy.dtype)
                else:
                    # Rich VectorNet polyline features: (x, y, dx, dy, seg_len, cos_h, sin_h, dist_ego, rel_idx, type_id)
                    dxy = torch.zeros_like(xy)
                    dxy[..., 1:, :] = xy[..., 1:, :] - xy[..., :-1, :]
                    seg_len = torch.linalg.norm(dxy, dim=-1, keepdim=True)
                    seg_yaw = torch.atan2(dxy[..., 1:2], dxy[..., 0:1] + 1e-6)
                    dist_ego = torch.linalg.norm(xy, dim=-1, keepdim=True)
                    p_lin = torch.linspace(0.0, 1.0, max_p, device=device, dtype=xy.dtype).view(1, 1, max_p, 1).expand_as(dist_ego)
                    type_oh = F.one_hot(torch.tensor(min(g_idx, 1), device=device), num_classes=2).to(xy.dtype)
                    type_feat = type_oh.view(1, 1, 1, 2).expand(bsz, xy.shape[1], max_p, 2)
                    feat = torch.cat(
                        [xy, dxy, seg_len, torch.cos(seg_yaw), torch.sin(seg_yaw), dist_ego, p_lin, type_feat],
                        dim=-1,
                    )
                    feat = feat * msk.unsqueeze(-1).to(xy.dtype)

                encoded_groups.append(feat)
                encoded_masks.append(msk)

            poly_tokens = torch.cat(encoded_groups, dim=1)  # [B, N_tot, P, D_poly]
            poly_mask = torch.cat(encoded_masks, dim=1)     # [B, N_tot, P]

        # 3. Camera vision encoding: [B, N_views, 3, H', W']
        vision_tensor = None
        cam_mode = self.camera_mode
        if cam_mode == "auto":
            cam_mode = "surround_3cam" if len(batch.images) >= 3 else ("front_only" if len(batch.images) >= 1 else "none")

        if cam_mode != "none" and len(batch.images) > 0:
            if cam_mode == "front_only":
                cam_keys = ["front"] if "front" in batch.images else [sorted(batch.images.keys())[0]]
            else:
                ordered = [c for c in ("front_left", "front", "front_right") if c in batch.images]
                cam_keys = ordered if ordered else sorted(batch.images.keys())

            views = []
            for ck in cam_keys:
                raw_img = batch.images[ck]  # [B, T_img, 3, H, W]
                img = raw_img[:, -1]        # latest frame [B, 3, H, W]
                if img.dtype == torch.uint8:
                    img = img.float().div_(255.0)
                if self.image_crop_top_frac > 0.0:
                    crop_px = int(img.shape[-2] * min(self.image_crop_top_frac, 0.5))
                    img = img[:, :, crop_px:, :]
                if abs(self.image_scale - 1.0) > 1e-3:
                    nh = max(32, int(round(img.shape[-2] * self.image_scale)))
                    nw = max(32, int(round(img.shape[-1] * self.image_scale)))
                    img = F.interpolate(img, size=(nh, nw), mode="bilinear", align_corners=False)
                img = (img - self.img_mean.to(img.dtype)) / self.img_std.to(img.dtype)
                views.append(img)

            if cam_mode == "panoramic_concat" and len(views) > 1:
                # Stitch left | front | right horizontally into a continuous wide FoV image
                pano = torch.cat(views, dim=-1)  # [B, 3, H, sum_W]
                vision_tensor = pano.unsqueeze(1)  # [B, 1, 3, H, sum_W]
            else:
                vision_tensor = torch.stack(views, dim=1)  # [B, N_views, 3, H, W]

        # 4. Context conditioning vector (intent + scalar ego speed/yaw features)
        vel0_local = rotate_2d(vel0, cos_neg, sin_neg)
        yaw0_local = align_yaw * 0.0 if self.ego_se2_align else yaw0
        ctx_parts = [
            vel0_local,
            speed0.unsqueeze(-1),
            torch.cos(yaw0_local).unsqueeze(-1),
            torch.sin(yaw0_local).unsqueeze(-1),
        ]
        if "intent" in batch.context:
            intent_oh = F.one_hot(batch.context["intent"].clamp(0, 3), num_classes=4).to(vel0.dtype)
            ctx_parts.append(intent_oh)
        context_vec = torch.cat(ctx_parts, dim=-1)  # [B, D_ctx]

        out_repr = {
            "state_tensor": state_tensor,
            "state_mask": state_mask,
            "poly_tokens": poly_tokens,
            "poly_mask": poly_mask,
            "vision_tensor": vision_tensor,
            "context_vec": context_vec,
            "frame_transform": {
                "origin": origin,               # [B, 2]
                "align_yaw": align_yaw,         # [B]
                "cos_pos": torch.cos(align_yaw),
                "sin_pos": torch.sin(align_yaw),
                "cos_neg": cos_neg,
                "sin_neg": sin_neg,
                "pos0_local": rotate_2d(pos0 - origin, cos_neg, sin_neg),
                "vel0_local": vel0_local,
                "speed0": speed0,
                "yaw0_local": yaw0_local,
                "dt": batch.dt,
            },
        }
        if bool(self.cfg.get("representation", {}).get("use_custom_transform", False)):
            out_repr = custom_input_transform(out_repr, self.cfg)
        return out_repr
