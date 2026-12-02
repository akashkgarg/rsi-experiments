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
        self.dataset_meta = dataset_meta
        rep_cfg = cfg.get("representation", {})
        self.coord_space: str = str(dataset_meta.get("coord_space", "se2_planar"))  # se2_planar | ndof
        self.num_intents: int = int(dataset_meta.get("num_intents", 4))
        self.ego_se2_align: bool = bool(rep_cfg.get("ego_se2_align", False))
        self.ego_center_origin: bool = bool(rep_cfg.get("ego_center_origin", True))
        self.state_features: str = str(rep_cfg.get("state_features", "pos_only"))  # pos_only | kinematic | fourier_kinematic
        self.num_fourier_bands: int = int(rep_cfg.get("num_fourier_bands", 4))
        self.polyline_features: str = str(rep_cfg.get("polyline_features", "none"))  # none | endpoints | point_vectors
        self.top_k_map_polylines: int = int(rep_cfg.get("top_k_map_polylines", 64))
        self.camera_mode: str = str(rep_cfg.get("camera_mode", "auto"))  # auto | none | front_only | wrist_only | surround_3cam | panoramic_concat
        self.image_crop_top_frac: float = float(rep_cfg.get("image_crop_top_frac", 0.0))
        self.image_scale: float = float(rep_cfg.get("image_scale", 1.0))
        self.kinematic_noise_std: float = float(rep_cfg.get("kinematic_noise_std", 0.0))
        self.se2_aug_deg: float = float(rep_cfg.get("se2_aug_deg", 0.0))
        self.dt_past: float = float(dataset_meta.get("dt_past", dataset_meta.get("dt", 0.1)))

        # Optional per-dimension proprioceptive normalization stats for N-DoF manipulators
        s_mean = dataset_meta.get("state_mean")
        s_std = dataset_meta.get("state_std")
        if s_mean is not None and s_std is not None:
            self.register_buffer("state_mean", torch.tensor(s_mean, dtype=torch.float32), persistent=False)
            self.register_buffer(
                "state_std",
                torch.tensor(s_std, dtype=torch.float32).clamp_min(1e-3),
                persistent=False,
            )
        else:
            self.state_mean = None
            self.state_std = None

        # ImageNet normalization buffers
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def apply_train_se2_augmentation(self, batch: CanonicalActionBatch) -> CanonicalActionBatch:
        """Optional global SE(2) rotation augmentation for purely geometric planar scenes (no unrotated cameras)."""
        if (
            not self.training
            or self.coord_space != "se2_planar"
            or self.se2_aug_deg <= 0.0
            or len(batch.images) > 0
        ):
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

    def _encode_vision(self, batch: CanonicalActionBatch) -> torch.Tensor | None:
        cam_mode = self.camera_mode
        if cam_mode == "auto":
            cam_mode = "surround_3cam" if len(batch.images) >= 2 else ("front_only" if len(batch.images) >= 1 else "none")

        if cam_mode == "none" or len(batch.images) == 0:
            return None

        keys_set = set(batch.images.keys())
        if cam_mode == "front_only":
            if "front" in batch.images:
                cam_keys = ["front"]
            elif "top" in batch.images:
                cam_keys = ["top"]
            else:
                cam_keys = [sorted(batch.images.keys())[0]]
        elif cam_mode == "wrist_only":
            wrist_candidates = [c for c in sorted(batch.images.keys()) if "wrist" in c]
            cam_keys = [wrist_candidates[0]] if wrist_candidates else [sorted(batch.images.keys())[-1]]
        else:
            # Multi-camera ordering: preserve driving L-F-R when strictly driving views, else canonical robot/general views
            if keys_set.issubset({"front_left", "front", "front_right"}):
                cam_keys = [c for c in ("front_left", "front", "front_right") if c in batch.images]
            else:
                preferred = ["front", "top", "wrist", "wrist_left", "wrist_right"]
                cam_keys = [c for c in preferred if c in batch.images] + [
                    c for c in sorted(batch.images.keys()) if c not in preferred
                ]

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
            target_h = views[0].shape[-2]
            aligned = [
                v if v.shape[-2] == target_h else F.interpolate(v, size=(target_h, v.shape[-1]), mode="bilinear", align_corners=False)
                for v in views
            ]
            pano = torch.cat(aligned, dim=-1)  # [B, 3, H, sum_W]
            return pano.unsqueeze(1)            # [B, 1, 3, H, sum_W]

        # Ensure uniform spatial shape when stacking heterogeneous cameras
        target_hw = views[0].shape[-2:]
        aligned = [
            v if v.shape[-2:] == target_hw else F.interpolate(v, size=target_hw, mode="bilinear", align_corners=False)
            for v in views
        ]
        return torch.stack(aligned, dim=1)  # [B, N_views, 3, H, W]

    def _forward_ndof(self, batch: CanonicalActionBatch) -> dict[str, Any]:
        """General N-DoF proprioceptive + multi-view vision representation (manipulator arms & general control)."""
        device = batch.actions.device
        bsz, _, d_act = batch.actions.shape

        pos0 = batch.ego_kinematics.get("pos0", torch.zeros(bsz, d_act, device=device))
        vel0 = batch.ego_kinematics.get("vel0", torch.zeros(bsz, d_act, device=device))
        speed0 = batch.ego_kinematics.get("speed0", torch.linalg.norm(vel0, dim=-1))

        origin = pos0 if self.ego_center_origin else torch.zeros_like(pos0)
        pos0_local = pos0 - origin  # [B, D_act]

        state_tensor = None
        state_mask = batch.state_mask
        cur_state_norm = torch.zeros(bsz, 1, device=device)

        if batch.state_seq is not None:
            s = batch.state_seq.clone()
            if self.training and self.kinematic_noise_std > 0.0:
                s = s + torch.randn_like(s) * self.kinematic_noise_std

            if self.state_mean is not None and self.state_std is not None and self.state_mean.numel() == s.shape[-1]:
                s_norm = (s - self.state_mean.to(s.dtype)) / self.state_std.to(s.dtype)
            else:
                s_norm = s

            cur_state_norm = s_norm[:, -1, :]  # [B, D_s]
            t_past, d_s = s_norm.shape[1], s_norm.shape[2]

            if self.state_features == "pos_only":
                state_tensor = s_norm
            else:
                s_rel = s_norm - s_norm[:, -1:, :]
                vel = torch.zeros_like(s_norm)
                if t_past >= 2:
                    vel[:, 1:] = (s_norm[:, 1:] - s_norm[:, :-1]) / max(self.dt_past, 1e-3)
                    vel[:, 0] = vel[:, 1]
                acc = torch.zeros_like(vel)
                if t_past >= 3:
                    acc[:, 1:] = (vel[:, 1:] - vel[:, :-1]) / max(self.dt_past, 1e-3)
                    acc[:, 0] = acc[:, 1]
                # Scale finite differences smoothly to O(1)
                vel_scaled = vel * min(self.dt_past * 5.0, 1.0)
                acc_scaled = acc * min((self.dt_past * 5.0) ** 2, 1.0)
                t_rel = torch.linspace(-1.0, 0.0, t_past, device=device, dtype=s_norm.dtype).view(1, t_past, 1).expand(bsz, -1, -1)
                kin = torch.cat([s_norm, s_rel, vel_scaled, acc_scaled, t_rel], dim=-1)
                if self.state_features == "fourier_kinematic":
                    s_f = build_fourier_features(s_norm, self.num_fourier_bands)
                    state_tensor = torch.cat([kin, s_f[..., d_s:]], dim=-1)
                else:
                    state_tensor = kin

            if state_mask is not None:
                state_tensor = state_tensor * state_mask.unsqueeze(-1).to(state_tensor.dtype)

        vision_tensor = self._encode_vision(batch)

        ctx_parts = [cur_state_norm, vel0, speed0.unsqueeze(-1)]
        if "intent" in batch.context:
            n_cls = max(2, self.num_intents)
            intent_oh = F.one_hot(batch.context["intent"].clamp(0, n_cls - 1), num_classes=n_cls).to(vel0.dtype)
            ctx_parts.append(intent_oh)
        context_vec = torch.cat(ctx_parts, dim=-1)

        out_repr = {
            "state_tensor": state_tensor,
            "state_mask": state_mask,
            "poly_tokens": None,
            "poly_mask": None,
            "vision_tensor": vision_tensor,
            "context_vec": context_vec,
            "frame_transform": {
                "is_ndof": True,
                "origin": origin,               # [B, D_act]
                "align_yaw": torch.zeros(bsz, device=device),
                "cos_pos": torch.ones(bsz, device=device),
                "sin_pos": torch.zeros(bsz, device=device),
                "cos_neg": torch.ones(bsz, device=device),
                "sin_neg": torch.zeros(bsz, device=device),
                "pos0_local": pos0_local,       # [B, D_act]
                "vel0_local": vel0,             # [B, D_act]
                "speed0": speed0,               # [B]
                "yaw0_local": torch.zeros(bsz, device=device),
                "dt": batch.dt,
                "gripper_indices": list(self.dataset_meta.get("gripper_indices", [])),
            },
        }
        if bool(self.cfg.get("representation", {}).get("use_custom_transform", False)):
            out_repr = custom_input_transform(out_repr, self.cfg)
        return out_repr

    def forward(self, batch: CanonicalActionBatch) -> dict[str, Any]:
        if self.coord_space == "ndof":
            return self._forward_ndof(batch)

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

                p_cur = pts.shape[2]
                if p_cur < max_p:
                    pad_p = max_p - p_cur
                    pts = F.pad(pts, (0, 0, 0, pad_p))
                    msk = F.pad(msk, (0, pad_p), value=False)

                xy = pts[..., :2]
                if self.polyline_features == "endpoints":
                    d_ego = torch.linalg.norm(xy, dim=-1, keepdim=True)
                    type_id = torch.full_like(d_ego, float(g_idx))
                    feat = torch.cat([xy, d_ego, type_id], dim=-1) * msk.unsqueeze(-1).to(xy.dtype)
                else:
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

        # 3. Camera vision encoding
        vision_tensor = self._encode_vision(batch)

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
            n_cls = max(4, self.num_intents)
            intent_oh = F.one_hot(batch.context["intent"].clamp(0, n_cls - 1), num_classes=n_cls).to(vel0.dtype)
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
                "is_ndof": False,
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
