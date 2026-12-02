"""Modular and agent-editable neural architecture module."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from workspace_template.custom_modules import CustomBackbone


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return x + self.drop(h)


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation conditioned on route intent + kinematic context."""

    def __init__(self, cond_dim: int, feat_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(cond_dim, feat_dim * 2),
            nn.SiLU(),
            nn.Linear(feat_dim * 2, feat_dim * 2),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.proj(cond)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        while gamma.ndim < x.ndim:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return x * (1.0 + gamma) + beta


class SubgraphPointNet(nn.Module):
    """Two-stage VectorNet/PointNet polyline encoder producing one token per agent/map polyline."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.LazyLinear(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.mlp2 = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, poly: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # poly: [B, N, P, D], mask: [B, N, P]
        bsz, n_poly, n_pts, _ = poly.shape
        valid_poly = mask.any(dim=-1)  # [B, N]
        h = self.mlp1(poly)            # [B, N, P, H]
        neg_inf = torch.finfo(h.dtype).min / 2
        h_masked = h.masked_fill(~mask.unsqueeze(-1), neg_inf)
        pooled = h_masked.max(dim=2, keepdim=True).values
        pooled = torch.where(valid_poly.view(bsz, n_poly, 1, 1), pooled, torch.zeros_like(pooled))
        h2 = self.mlp2(torch.cat([h, pooled.expand(-1, -1, n_pts, -1)], dim=-1))
        h2_masked = h2.masked_fill(~mask.unsqueeze(-1), neg_inf)
        out = h2_masked.max(dim=2).values  # [B, N, H]
        out = torch.where(valid_poly.unsqueeze(-1), out, torch.zeros_like(out))
        return out, valid_poly


class VisionStem(nn.Module):
    """Multi-view camera encoder outputting spatial patch tokens + pooled representation."""

    def __init__(self, backbone_name: str, hidden_dim: int, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone_name
        self.hidden_dim = hidden_dim

        if backbone_name == "resnet18":
            weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
            m = tv_models.resnet18(weights=weights)
            self.features = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
            out_ch = 512
        elif backbone_name == "convnext_tiny":
            weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            m = tv_models.convnext_tiny(weights=weights)
            self.features = m.features
            out_ch = 768
        else:  # tiny_cnn
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm2d(32),
                nn.SiLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.SiLU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.SiLU(),
                nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(256),
                nn.SiLU(),
            )
            out_ch = 256

        self.proj = nn.Linear(out_ch + 4, hidden_dim)
        self.view_embed = nn.Embedding(8, hidden_dim)

    def forward(self, vision_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # vision_tensor: [B, V, 3, H, W]
        bsz, n_views, c, h, w = vision_tensor.shape
        flat = vision_tensor.reshape(bsz * n_views, c, h, w)
        fmap = self.features(flat)  # [B*V, C_out, Hf, Wf]
        _, c_out, hf, wf = fmap.shape

        # Add normalized 2D spatial coordinate channels (u, v, sin(u), cos(v)) so spatial geometry is preserved!
        u = torch.linspace(-1.0, 1.0, wf, device=fmap.device, dtype=fmap.dtype).view(1, 1, 1, wf).expand(bsz * n_views, 1, hf, wf)
        v = torch.linspace(-1.0, 1.0, hf, device=fmap.device, dtype=fmap.dtype).view(1, 1, hf, 1).expand(bsz * n_views, 1, hf, wf)
        pos2d = torch.cat([u, v, torch.sin(math.pi * u), torch.cos(math.pi * v)], dim=1)
        fmap_pos = torch.cat([fmap, pos2d], dim=1)  # [B*V, C_out+4, Hf, Wf]

        tokens = fmap_pos.flatten(2).transpose(1, 2)  # [B*V, Hf*Wf, C_out+4]
        tokens = self.proj(tokens).reshape(bsz, n_views, hf * wf, self.hidden_dim)
        v_ids = torch.arange(n_views, device=fmap.device).view(1, n_views, 1)
        tokens = tokens + self.view_embed(v_ids)
        spatial_tokens = tokens.reshape(bsz, n_views * hf * wf, self.hidden_dim)
        pooled = spatial_tokens.mean(dim=1)
        return spatial_tokens, pooled


class ActionBackbone(nn.Module):
    """Configurable multimodal backbone producing global latent [B, H] and token memory [B, L, H]."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        arch_cfg = cfg.get("architecture", {})
        self.backbone_type: str = str(arch_cfg.get("backbone_type", "mlp"))
        # Options: mlp | temporal_conv | gru_seq | pointnet_transformer | perceiver_cross_attn
        self.hidden_dim: int = int(arch_cfg.get("hidden_dim", 256))
        self.num_layers: int = int(arch_cfg.get("num_layers", 3))
        self.num_heads: int = int(arch_cfg.get("num_heads", 8))
        self.dropout: float = float(arch_cfg.get("dropout", 0.1))
        self.fusion_mode: str = str(arch_cfg.get("fusion_mode", "concat"))  # concat | film
        self.vision_backbone: str = str(arch_cfg.get("vision_backbone", "tiny_cnn"))
        self.pretrained_vision: bool = bool(arch_cfg.get("pretrained_vision", True))
        self.num_latents: int = int(arch_cfg.get("num_latents", 16))

        h = self.hidden_dim
        self.ctx_proj = nn.Sequential(nn.LazyLinear(h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h))
        self.state_in_proj = nn.Sequential(nn.LazyLinear(h), nn.LayerNorm(h), nn.SiLU())
        self.poly_encoder = SubgraphPointNet(h)
        self.vision_stem: VisionStem | None = None  # lazily instantiated if vision inputs present
        self.film: FiLMLayer | None = None

        if self.backbone_type == "temporal_conv":
            layers = []
            for i in range(self.num_layers):
                dil = 2 ** (i % 3)
                layers.append(
                    nn.Sequential(
                        nn.Conv1d(h, h, kernel_size=3, padding=dil, dilation=dil),
                        nn.BatchNorm1d(h),
                        nn.SiLU(),
                        nn.Dropout(self.dropout),
                    )
                )
            self.tcn_layers = nn.ModuleList(layers)
            self.post_mlp = nn.ModuleList([ResidualMLPBlock(h, self.dropout) for _ in range(2)])

        elif self.backbone_type == "gru_seq":
            self.gru = nn.GRU(
                input_size=h,
                hidden_size=h,
                num_layers=max(1, self.num_layers // 2 + 1),
                batch_first=True,
                dropout=self.dropout if self.num_layers > 1 else 0.0,
            )
            self.post_mlp = nn.ModuleList([ResidualMLPBlock(h, self.dropout) for _ in range(2)])

        elif self.backbone_type == "pointnet_transformer":
            enc_layer = nn.TransformerEncoderLayer(
                d_model=h,
                nhead=self.num_heads,
                dim_feedforward=h * 4,
                dropout=self.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=self.num_layers, enable_nested_tensor=False)
            self.cls_token = nn.Parameter(torch.randn(1, 1, h) * 0.02)

        elif self.backbone_type == "perceiver_cross_attn":
            self.latent_queries = nn.Parameter(torch.randn(1, self.num_latents, h) * 0.02)
            self.cross_attn = nn.MultiheadAttention(h, self.num_heads, dropout=self.dropout, batch_first=True)
            self.cross_norm_q = nn.LayerNorm(h)
            self.cross_norm_kv = nn.LayerNorm(h)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=h,
                nhead=self.num_heads,
                dim_feedforward=h * 4,
                dropout=self.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.self_blocks = nn.TransformerEncoder(enc_layer, num_layers=self.num_layers, enable_nested_tensor=False)

        elif self.backbone_type == "custom":
            self.custom_backbone = CustomBackbone(cfg, h)

        else:  # mlp
            self.mlp_in = nn.Sequential(nn.LazyLinear(h), nn.LayerNorm(h), nn.SiLU())
            self.mlp_blocks = nn.ModuleList([ResidualMLPBlock(h, self.dropout) for _ in range(self.num_layers)])

        self.fuse_proj = nn.Sequential(nn.LazyLinear(h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h))

    def _ensure_optional_modules(self, has_vision: bool, ctx_dim: int, device: torch.device) -> None:
        if has_vision and self.vision_stem is None:
            self.vision_stem = VisionStem(
                self.vision_backbone, self.hidden_dim, pretrained=self.pretrained_vision
            ).to(device)
        if self.fusion_mode == "film" and self.film is None:
            self.film = FiLMLayer(ctx_dim, self.hidden_dim).to(device)

    def forward(self, repr_dict: dict[str, Any]) -> dict[str, torch.Tensor]:
        ctx_raw = repr_dict["context_vec"]
        device = ctx_raw.device
        bsz = ctx_raw.shape[0]
        has_vision = repr_dict["vision_tensor"] is not None
        self._ensure_optional_modules(has_vision, ctx_raw.shape[-1], device)

        ctx_tok = self.ctx_proj(ctx_raw)  # [B, H]

        # Encode state sequence
        state_seq_h = None
        state_pooled = torch.zeros(bsz, self.hidden_dim, device=device, dtype=ctx_tok.dtype)
        if repr_dict["state_tensor"] is not None:
            state_seq_h = self.state_in_proj(repr_dict["state_tensor"])  # [B, T_past, H]
            state_pooled = state_seq_h[:, -1]

        # Encode polylines if present
        poly_toks = None
        poly_valid = None
        poly_pooled = None
        if repr_dict["poly_tokens"] is not None:
            poly_toks, poly_valid = self.poly_encoder(repr_dict["poly_tokens"], repr_dict["poly_mask"])
            denom = poly_valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            poly_pooled = (poly_toks * poly_valid.unsqueeze(-1).to(poly_toks.dtype)).sum(dim=1) / denom

        # Encode vision if present
        vis_toks = None
        vis_pooled = None
        if has_vision and self.vision_stem is not None:
            vis_toks, vis_pooled = self.vision_stem(repr_dict["vision_tensor"])

        if self.backbone_type == "custom":
            enriched = dict(repr_dict)
            enriched["pre_encoded"] = {
                "ctx_tok": ctx_tok,
                "state_seq_h": state_seq_h,
                "state_pooled": state_pooled,
                "poly_toks": poly_toks,
                "poly_valid": poly_valid,
                "poly_pooled": poly_pooled,
                "vis_toks": vis_toks,
                "vis_pooled": vis_pooled,
            }
            out_custom = self.custom_backbone(enriched)
            z = out_custom["latent"]
            if self.film is not None:
                z = self.film(z, ctx_raw)
            return {"latent": z, "tokens": out_custom.get("tokens", z.unsqueeze(1))}

        if self.backbone_type == "temporal_conv":
            if state_seq_h is not None:
                x = state_seq_h.transpose(1, 2)  # [B, H, T]
                for layer in self.tcn_layers:
                    x = x + layer(x)
                state_pooled = x[:, :, -1]
            parts = [state_pooled, ctx_tok]
            if poly_pooled is not None:
                parts.append(poly_pooled)
            if vis_pooled is not None:
                parts.append(vis_pooled)
            z = self.fuse_proj(torch.cat(parts, dim=-1))
            if self.film is not None:
                z = self.film(z, ctx_raw)
            for blk in self.post_mlp:
                z = blk(z)
            return {"latent": z, "tokens": z.unsqueeze(1)}

        if self.backbone_type == "gru_seq":
            if state_seq_h is not None:
                out_seq, _ = self.gru(state_seq_h)
                state_pooled = out_seq[:, -1]
            parts = [state_pooled, ctx_tok]
            if poly_pooled is not None:
                parts.append(poly_pooled)
            if vis_pooled is not None:
                parts.append(vis_pooled)
            z = self.fuse_proj(torch.cat(parts, dim=-1))
            if self.film is not None:
                z = self.film(z, ctx_raw)
            for blk in self.post_mlp:
                z = blk(z)
            return {"latent": z, "tokens": z.unsqueeze(1)}

        if self.backbone_type in ("pointnet_transformer", "perceiver_cross_attn"):
            token_list = [ctx_tok.unsqueeze(1)]
            mask_list = [torch.zeros(bsz, 1, dtype=torch.bool, device=device)]  # True = pad in PyTorch MHA

            if state_seq_h is not None:
                token_list.append(state_seq_h)
                if repr_dict["state_mask"] is not None:
                    # Ensure at least last token unmasked to prevent all-masked NaN
                    sm_pad = ~repr_dict["state_mask"]
                    token_list[-1] = state_seq_h
                    mask_list.append(sm_pad)
                else:
                    mask_list.append(torch.zeros(bsz, state_seq_h.shape[1], dtype=torch.bool, device=device))

            if poly_toks is not None and poly_valid is not None:
                token_list.append(poly_toks)
                mask_list.append(~poly_valid)

            if vis_toks is not None:
                token_list.append(vis_toks)
                mask_list.append(torch.zeros(bsz, vis_toks.shape[1], dtype=torch.bool, device=device))

            kv_tokens = torch.cat(token_list, dim=1)       # [B, L, H]
            kv_pad_mask = torch.cat(mask_list, dim=1)      # [B, L]
            if self.film is not None:
                kv_tokens = self.film(kv_tokens, ctx_raw)

            if self.backbone_type == "pointnet_transformer":
                cls = self.cls_token.expand(bsz, -1, -1)
                seq = torch.cat([cls, kv_tokens], dim=1)
                pad = torch.cat([torch.zeros(bsz, 1, dtype=torch.bool, device=device), kv_pad_mask], dim=1)
                enc = self.transformer(seq, src_key_padding_mask=pad)
                z = enc[:, 0]
                if self.film is not None:
                    z = self.film(z, ctx_raw)
                return {"latent": z, "tokens": enc}
            else:
                q = self.latent_queries.expand(bsz, -1, -1)
                if self.film is not None:
                    q = self.film(q, ctx_raw)
                attn_out, _ = self.cross_attn(
                    self.cross_norm_q(q),
                    self.cross_norm_kv(kv_tokens),
                    self.cross_norm_kv(kv_tokens),
                    key_padding_mask=kv_pad_mask,
                    need_weights=False,
                )
                lat = q + attn_out
                lat = self.self_blocks(lat)
                z = lat.mean(dim=1)
                return {"latent": z, "tokens": lat}

        # Default: MLP over concatenated summary features
        flat_parts = [ctx_tok]
        if repr_dict["state_tensor"] is not None:
            flat_parts.append(repr_dict["state_tensor"].flatten(1))
        if poly_pooled is not None:
            flat_parts.append(poly_pooled)
        if vis_pooled is not None:
            flat_parts.append(vis_pooled)

        z = self.mlp_in(torch.cat(flat_parts, dim=-1))
        if self.film is not None:
            z = self.film(z, ctx_raw)
        for blk in self.mlp_blocks:
            z = blk(z)
        return {"latent": z, "tokens": z.unsqueeze(1)}
