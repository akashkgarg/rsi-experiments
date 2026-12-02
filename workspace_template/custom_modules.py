"""Agent-authored custom PyTorch modules for open-ended RSI architectural & representation discovery.

Agents in isolated experiment worktrees can freely implement new neural architectures,
feature transforms, or action heads here and activate them via:
- representation.use_custom_transform: true
- architecture.backbone_type: "custom"
- output_param.param_type: "custom"
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def custom_input_transform(repr_dict: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Optional agent-defined representation enrichment over repr_dict tensors."""
    return repr_dict


class CustomBackbone(nn.Module):
    """Agent-invented neural architecture mapping repr_dict -> {'latent': [B, H], 'tokens': [B, L, H]}.

    Available keys in repr_dict:
      - state_tensor: [B, T_past, D_s] or None
      - state_mask:   [B, T_past] bool or None
      - poly_tokens:  [B, N_poly, P, D_p] or None
      - poly_mask:    [B, N_poly, P] bool or None
      - vision_tensor:[B, V, 3, H_img, W_img] or None
      - context_vec:  [B, D_ctx]
      - pre_encoded:  dict with helper tensors already projected to hidden_dim H:
          - ctx_tok:     [B, H]
          - state_seq_h: [B, T_past, H] or None
          - poly_toks:   [B, N_poly, H] or None
          - poly_valid:  [B, N_poly] bool or None
          - vis_toks:    [B, N_vis_patches, H] or None
          - vis_pooled:  [B, H] or None
    """

    def __init__(self, cfg: dict[str, Any], hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, repr_dict: dict[str, Any]) -> dict[str, torch.Tensor]:
        pre = repr_dict["pre_encoded"]
        tokens = [pre["ctx_tok"].unsqueeze(1)]
        if pre["state_seq_h"] is not None:
            tokens.append(pre["state_seq_h"])
        if pre["poly_toks"] is not None:
            tokens.append(pre["poly_toks"])
        if pre["vis_toks"] is not None:
            tokens.append(pre["vis_toks"])
        seq = torch.cat(tokens, dim=1)
        seq = seq + self.fc(self.norm(seq))
        return {"latent": seq.mean(dim=1), "tokens": seq}
