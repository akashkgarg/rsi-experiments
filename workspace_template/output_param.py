"""Action output parameterizations, differentiable rollouts, and multimodal/flow losses."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from workspace_template.input_repr import rotate_2d


def build_chebyshev_basis(horizon: int, degree: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Construct orthogonal Chebyshev polynomial basis [degree, horizon] over tau in [-1, 1]."""
    tau = torch.linspace(-1.0, 1.0, horizon, device=device, dtype=dtype)
    basis = [torch.ones_like(tau)]
    if degree > 1:
        basis.append(tau)
    for k in range(2, degree):
        basis.append(2.0 * tau * basis[-1] - basis[-2])
    return torch.stack(basis[:degree], dim=0)  # [M, T]


class ActionOutputHead(nn.Module):
    """Maps backbone latent representations into physical action trajectories and computes training loss."""

    def __init__(self, cfg: dict[str, Any], horizon: int, action_dim: int, dt: float):
        super().__init__()
        out_cfg = cfg.get("output_param", {})
        loss_cfg = cfg.get("loss", {})

        self.param_type: str = str(out_cfg.get("param_type", "direct_xy"))
        # Options: direct_xy | delta_xy | kinematic_bicycle | chebyshev_basis | multimodal_wta | flow_matching
        self.horizon = horizon
        self.action_dim = action_dim
        self.dt = dt

        self.num_modes: int = int(out_cfg.get("num_modes", 6))
        self.basis_degree: int = int(out_cfg.get("basis_degree", min(10, horizon)))
        self.wta_inner_param: str = str(out_cfg.get("wta_inner_param", "chebyshev_basis"))  # direct_xy | delta_xy | chebyshev_basis
        self.cls_loss_weight: float = float(out_cfg.get("cls_loss_weight", 0.2))
        self.flow_steps: int = int(out_cfg.get("flow_steps", 10))
        self.wheelbase_m: float = float(out_cfg.get("wheelbase_m", 2.85))

        self.loss_type: str = str(loss_cfg.get("loss_type", "huber"))  # huber | l1 | mse
        self.huber_delta: float = float(loss_cfg.get("huber_delta", 1.0))
        self.horizon_decay_gamma: float = float(loss_cfg.get("horizon_decay_gamma", 1.0))
        self.vel_loss_weight: float = float(loss_cfg.get("vel_loss_weight", 0.0))
        self.acc_loss_weight: float = float(loss_cfg.get("acc_loss_weight", 0.0))
        self.fde_loss_weight: float = float(loss_cfg.get("fde_loss_weight", 0.0))

        hidden_dim = int(cfg.get("architecture", {}).get("hidden_dim", 256))

        if self.param_type in ("direct_xy", "delta_xy"):
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, horizon * action_dim),
            )
        elif self.param_type == "kinematic_bicycle":
            # Predict (accel_t, curvature_t) per step on 2D vehicles, or bounded 2nd-order joint controls on N-DoF manipulators
            ctrl_dim = max(2, action_dim)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, horizon * ctrl_dim),
            )
        elif self.param_type == "chebyshev_basis":
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.basis_degree * action_dim),
            )
        elif self.param_type == "multimodal_wta":
            per_mode_dim = (
                self.basis_degree * action_dim
                if self.wta_inner_param == "chebyshev_basis"
                else horizon * action_dim
            )
            self.mode_queries = nn.Parameter(torch.randn(1, self.num_modes, hidden_dim) * 0.05)
            self.mode_attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
            self.traj_head = nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, per_mode_dim),
            )
            self.logit_head = nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
        elif self.param_type == "flow_matching":
            # Flow matching in smooth Chebyshev coefficient space for coherent trajectory/action-chunk sampling
            self.fm_dim = self.basis_degree * action_dim
            self.vel_net = nn.Sequential(
                nn.Linear(hidden_dim + self.fm_dim + 16, hidden_dim * 2),
                nn.LayerNorm(hidden_dim * 2),
                nn.SiLU(),
                nn.Linear(hidden_dim * 2, hidden_dim * 2),
                nn.LayerNorm(hidden_dim * 2),
                nn.SiLU(),
                nn.Linear(hidden_dim * 2, self.fm_dim),
            )
        else:
            raise ValueError(f"Unknown output param_type: {self.param_type}")

    def _local_to_global(self, local_trajs: torch.Tensor, ft: dict[str, Any]) -> torch.Tensor:
        """Transform trajectories [B, K, T, D] from ego-aligned/residual frame back to dataset coordinates."""
        if ft.get("is_ndof", False):
            origin = ft["origin"][:, None, None, :].to(local_trajs.dtype)
            return local_trajs + origin

        out = local_trajs.clone()
        if out.shape[-1] >= 2:
            cos_p = ft["cos_pos"][:, None, None]
            sin_p = ft["sin_pos"][:, None, None]
            origin = ft["origin"][:, None, None, :]
            out[..., :2] = rotate_2d(out[..., :2], cos_p, sin_p) + origin
        return out

    def _global_to_local(self, global_trajs: torch.Tensor, ft: dict[str, Any]) -> torch.Tensor:
        """Transform ground-truth trajectories [B, T, D] into local/residual frame (used for Flow Matching training)."""
        if ft.get("is_ndof", False):
            origin = ft["origin"][:, None, :].to(global_trajs.dtype)
            return global_trajs - origin

        out = global_trajs.clone()
        if out.shape[-1] >= 2:
            cos_n = ft["cos_neg"][:, None]
            sin_n = ft["sin_neg"][:, None]
            origin = ft["origin"][:, None, :]
            out[..., :2] = rotate_2d(out[..., :2] - origin, cos_n, sin_n)
        return out

    def _add_pos0_offset(self, traj: torch.Tensor, lead_shape: tuple[int, ...], pos0_local: torch.Tensor) -> torch.Tensor:
        p_dim = pos0_local.shape[-1]
        p0 = pos0_local.view(pos0_local.shape[0], *([1] * (len(lead_shape) - 1)), 1, p_dim).to(traj.dtype)
        if p_dim == self.action_dim:
            return traj + p0
        if self.action_dim >= 2 and p_dim == 2:
            out = traj.clone()
            out[..., :2] = out[..., :2] + p0
            return out
        return traj

    def _decode_inner(
        self,
        raw_out: torch.Tensor,
        inner_type: str,
        pos0_local: torch.Tensor,
    ) -> torch.Tensor:
        """Decode [..., param_dim] into [..., T, D] in local frame."""
        lead_shape = raw_out.shape[:-1]
        if inner_type == "direct_xy":
            return raw_out.view(*lead_shape, self.horizon, self.action_dim)
        if inner_type == "delta_xy":
            deltas = raw_out.view(*lead_shape, self.horizon, self.action_dim) * self.dt
            traj = torch.cumsum(deltas, dim=-2)
            return self._add_pos0_offset(traj, lead_shape, pos0_local)
        if inner_type == "chebyshev_basis":
            coeffs = raw_out.view(*lead_shape, self.basis_degree, self.action_dim)
            basis = build_chebyshev_basis(self.horizon, self.basis_degree, raw_out.device, raw_out.dtype)  # [M, T]
            traj = torch.einsum("...md,mt->...td", coeffs, basis)
            return self._add_pos0_offset(traj, lead_shape, pos0_local)
        raise ValueError(f"Unsupported inner_type: {inner_type}")

    def _rollout_kinematic_bicycle(
        self,
        raw_ctrl: torch.Tensor,
        ft: dict[str, Any],
    ) -> torch.Tensor:
        """Differentiable physical rollout: kinematic bicycle on 2D vehicles, damped 2nd-order joint integrator on N-DoF arms."""
        bsz = raw_ctrl.shape[0]
        ctrl = raw_ctrl.view(bsz, self.horizon, -1)

        if ft.get("is_ndof", False):
            # Bounded damped 2nd-order actuator dynamics for continuous robot joints + direct command for grippers
            q = ft["pos0_local"].to(ctrl.dtype)  # [B, D]
            v = ft["vel0_local"].to(ctrl.dtype)  # [B, D]
            grip_idx = set(ft.get("gripper_indices", []))
            max_acc = 12.0 / max(self.dt * 10.0, 0.2)
            acc_cmd = max_acc * torch.tanh(ctrl[..., : self.action_dim] * 0.25)

            qs = []
            for t in range(self.horizon):
                v = 0.88 * v + acc_cmd[:, t] * self.dt
                q = q + v * self.dt
                if grip_idx:
                    q_step = q.clone()
                    for gi in grip_idx:
                        if 0 <= gi < self.action_dim:
                            q_step[:, gi] = ctrl[:, t, gi]
                    qs.append(q_step)
                else:
                    qs.append(q)
            return torch.stack(qs, dim=1).unsqueeze(1)  # [B, 1, T, D]

        accel = 7.0 * torch.tanh(ctrl[..., 0] * 0.25)       # [-7, +7] m/s^2
        curv = 0.25 * torch.tanh(ctrl[..., 1] * 0.25)       # [-0.25, +0.25] 1/m

        x = ft["pos0_local"][:, 0]
        y = ft["pos0_local"][:, 1]
        v = ft["speed0"].clamp_min(0.0)
        yaw = ft["yaw0_local"]

        xs, ys = [], []
        for t in range(self.horizon):
            v_next = F.softplus(v + accel[:, t] * self.dt, beta=5.0) - 0.02
            v_mid = 0.5 * (v + v_next)
            dyaw = v_mid * curv[:, t] * self.dt
            yaw_mid = yaw + 0.5 * dyaw
            x = x + v_mid * torch.cos(yaw_mid) * self.dt
            y = y + v_mid * torch.sin(yaw_mid) * self.dt
            yaw = yaw + dyaw
            v = v_next.clamp_min(0.0)
            xs.append(x)
            ys.append(y)

        xy = torch.stack([torch.stack(xs, dim=1), torch.stack(ys, dim=1)], dim=-1)  # [B, T, 2]
        if self.action_dim > 2:
            xy = torch.cat([xy, ctrl[..., 2 : self.action_dim]], dim=-1)
        return xy.unsqueeze(1)  # [B, 1, T, D]

    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        freqs = (2.0 ** torch.arange(8, device=t.device, dtype=t.dtype)) * math.pi
        ang = t.unsqueeze(-1) * freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def predict_modes(
        self,
        backbone_out: dict[str, torch.Tensor],
        ft: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pred_trajs [B, K, T, D] in global dataset frame, mode_probs [B, K])."""
        z = backbone_out["latent"]       # [B, H]
        tokens = backbone_out["tokens"]  # [B, L, H]
        bsz = z.shape[0]
        pos0_local = ft["pos0_local"]

        if self.param_type in ("direct_xy", "delta_xy", "chebyshev_basis"):
            raw = self.head(z)
            local = self._decode_inner(raw, self.param_type, pos0_local).unsqueeze(1)  # [B, 1, T, D]
            probs = torch.ones(bsz, 1, device=z.device, dtype=z.dtype)
            return self._local_to_global(local, ft), probs

        if self.param_type == "kinematic_bicycle":
            raw = self.head(z)
            local = self._rollout_kinematic_bicycle(raw, ft)  # [B, 1, T, D]
            probs = torch.ones(bsz, 1, device=z.device, dtype=z.dtype)
            return self._local_to_global(local, ft), probs

        if self.param_type == "multimodal_wta":
            mq = self.mode_queries.expand(bsz, -1, -1)
            attn_m, _ = self.mode_attn(mq, tokens, tokens, need_weights=False)
            m_feat = torch.cat([mq + attn_m, z.unsqueeze(1).expand(-1, self.num_modes, -1)], dim=-1)  # [B, K, 2H]
            raw_m = self.traj_head(m_feat)  # [B, K, P_dim]
            logits = self.logit_head(m_feat).squeeze(-1)  # [B, K]
            local = self._decode_inner(raw_m, self.wta_inner_param, pos0_local)  # [B, K, T, D]
            probs = F.softmax(logits.float(), dim=-1).to(z.dtype)
            return self._local_to_global(local, ft), probs

        # flow_matching: sample K trajectories via Midpoint ODE integration
        k = self.num_modes
        z_rep = z.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        x = torch.randn(bsz * k, self.fm_dim, device=z.device, dtype=z.dtype) * 0.5
        # Make mode 0 deterministic zero-noise mean flow trajectory for strong top-1 ADE!
        x_view = x.view(bsz, k, self.fm_dim)
        x_view[:, 0, :] = 0.0
        x = x_view.reshape(bsz * k, self.fm_dim)

        dt_ode = 1.0 / max(1, self.flow_steps)
        for s in range(self.flow_steps):
            t0 = torch.full((bsz * k,), s * dt_ode, device=z.device, dtype=z.dtype)
            t_mid = torch.full((bsz * k,), (s + 0.5) * dt_ode, device=z.device, dtype=z.dtype)
            v1 = self.vel_net(torch.cat([z_rep, x, self._time_embed(t0)], dim=-1))
            x_mid = x + 0.5 * dt_ode * v1
            v2 = self.vel_net(torch.cat([z_rep, x_mid, self._time_embed(t_mid)], dim=-1))
            x = x + dt_ode * v2

        coeffs = x.view(bsz, k, self.fm_dim)
        local = self._decode_inner(coeffs, "chebyshev_basis", pos0_local)
        probs = torch.zeros(bsz, k, device=z.device, dtype=z.dtype)
        probs[:, 0] = 1.0  # Mode 0 is deterministic mean-flow rollout
        if k > 1:
            probs[:, 1:] = 0.1 / (k - 1)
            probs = probs / probs.sum(dim=-1, keepdim=True)
        return self._local_to_global(local, ft), probs

    def _pointwise_reg_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "l1":
            return (pred - target).abs().sum(dim=-1)
        if self.loss_type == "mse":
            return (pred - target).pow(2).sum(dim=-1)
        return F.smooth_l1_loss(pred, target, beta=self.huber_delta, reduction="none").sum(dim=-1)

    def _trajectory_loss(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute horizon-weighted position + auxiliary velocity/acceleration loss for [B, T, D]."""
        t_steps = gt.shape[1]
        weights = (self.horizon_decay_gamma ** torch.arange(t_steps, device=gt.device, dtype=torch.float32)).view(1, t_steps)
        m_f = mask.float() * weights
        denom = m_f.sum(dim=-1).clamp_min(1.0)

        pos_err = self._pointwise_reg_loss(pred.float(), gt.float())  # [B, T]
        loss = ((pos_err * m_f).sum(dim=-1) / denom).mean()

        if self.fde_loss_weight > 0.0:
            idx_last = (mask.long() * torch.arange(t_steps, device=gt.device)).argmax(dim=-1)
            b_idx = torch.arange(gt.shape[0], device=gt.device)
            fde_err = self._pointwise_reg_loss(pred[b_idx, idx_last].float(), gt[b_idx, idx_last].float())
            loss = loss + self.fde_loss_weight * fde_err.mean()

        if self.vel_loss_weight > 0.0 and t_steps >= 2:
            v_pred = (pred[:, 1:].float() - pred[:, :-1].float()) / self.dt
            v_gt = (gt[:, 1:].float() - gt[:, :-1].float()) / self.dt
            v_mask = (mask[:, 1:] & mask[:, :-1]).float()
            v_err = F.smooth_l1_loss(v_pred, v_gt, beta=1.0, reduction="none").sum(dim=-1)
            loss = loss + self.vel_loss_weight * ((v_err * v_mask).sum() / v_mask.sum().clamp_min(1.0))

        if self.acc_loss_weight > 0.0 and t_steps >= 3:
            a_pred = pred[:, 2:].float() - 2.0 * pred[:, 1:-1].float() + pred[:, :-2].float()
            a_gt = gt[:, 2:].float() - 2.0 * gt[:, 1:-1].float() + gt[:, :-2].float()
            a_mask = (mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]).float()
            a_err = F.smooth_l1_loss(a_pred, a_gt, beta=0.5, reduction="none").sum(dim=-1)
            loss = loss + self.acc_loss_weight * ((a_err * a_mask).sum() / a_mask.sum().clamp_min(1.0))

        return loss

    def compute_loss_and_predictions(
        self,
        backbone_out: dict[str, torch.Tensor],
        ft: dict[str, Any],
        gt_actions: torch.Tensor,
        action_mask: torch.Tensor,
        progress: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute training loss and return (loss, pred_trajs [B, K, T, D], mode_probs [B, K])."""
        z = backbone_out["latent"]

        if self.param_type == "multimodal_wta":
            tokens = backbone_out["tokens"]
            bsz = z.shape[0]
            mq = self.mode_queries.expand(bsz, -1, -1)
            attn_m, _ = self.mode_attn(mq, tokens, tokens, need_weights=False)
            m_feat = torch.cat([mq + attn_m, z.unsqueeze(1).expand(-1, self.num_modes, -1)], dim=-1)
            raw_m = self.traj_head(m_feat)
            logits = self.logit_head(m_feat).squeeze(-1).float()  # [B, K]
            local = self._decode_inner(raw_m, self.wta_inner_param, ft["pos0_local"])
            pred_trajs = self._local_to_global(local, ft)         # [B, K, T, D]

            # Per-mode ADE to determine winner k*
            m_f = action_mask.float().unsqueeze(1)                # [B, 1, T]
            denom = m_f.sum(dim=-1).clamp_min(1.0)                # [B, 1]
            l2_modes = torch.linalg.norm(pred_trajs.float() - gt_actions.float().unsqueeze(1), dim=-1)  # [B, K, T]
            ade_modes = (l2_modes * m_f).sum(dim=-1) / denom      # [B, K]
            winner_idx = ade_modes.argmin(dim=-1)                 # [B]

            b_idx = torch.arange(bsz, device=z.device)
            winner_traj = pred_trajs[b_idx, winner_idx]           # [B, T, D]
            reg_loss = self._trajectory_loss(winner_traj, gt_actions, action_mask)

            # Soft-WTA early in training prevents dead modes
            relax = max(0.0, 0.15 * (1.0 - progress * 2.0))
            if relax > 0.0:
                mean_all = ade_modes.mean()
                reg_loss = (1.0 - relax) * reg_loss + relax * mean_all

            cls_loss = F.cross_entropy(logits, winner_idx)
            total_loss = reg_loss + self.cls_loss_weight * cls_loss
            probs = F.softmax(logits, dim=-1).to(z.dtype)
            return total_loss, pred_trajs, probs

        if self.param_type == "flow_matching":
            bsz = z.shape[0]
            gt_local = self._global_to_local(gt_actions, ft).float()
            gt_rel = gt_local.clone()
            p0_loc = ft["pos0_local"].float()
            if p0_loc.shape[-1] == self.action_dim:
                gt_rel = gt_rel - p0_loc[:, None, :]
            elif gt_rel.shape[-1] >= 2 and p0_loc.shape[-1] == 2:
                gt_rel[..., :2] = gt_rel[..., :2] - p0_loc[:, None, :]

            # Least-squares projection of masked ground-truth trajectory onto Chebyshev basis (strictly fp32)
            with torch.amp.autocast(device_type=z.device.type, enabled=False):
                basis = build_chebyshev_basis(self.horizon, self.basis_degree, z.device, torch.float32)  # [M, T]
                bt = basis.T.float()  # [T, M]
                w = action_mask.float().unsqueeze(-1)  # [B, T, 1]
                btw = (bt.unsqueeze(0) * w).transpose(1, 2).float()  # [B, M, T]
                gram = torch.matmul(btw, bt.unsqueeze(0)) + 1e-3 * torch.eye(
                    self.basis_degree, device=z.device, dtype=torch.float32
                ).unsqueeze(0)
                rhs = torch.matmul(btw, gt_rel.float())  # [B, M, D]
                x1 = torch.linalg.solve(gram.float(), rhs.float()).reshape(bsz, self.fm_dim).to(z.dtype)

            x0 = torch.randn_like(x1) * 0.5
            tau = torch.rand(bsz, device=z.device, dtype=z.dtype)
            xt = (1.0 - tau.unsqueeze(-1)) * x0 + tau.unsqueeze(-1) * x1
            target_v = x1 - x0
            pred_v = self.vel_net(torch.cat([z, xt, self._time_embed(tau)], dim=-1))
            fm_loss = F.mse_loss(pred_v.float(), target_v.float())

            # 1-step midpoint auxiliary trajectory loss for tight coordinate calibration
            t_half = torch.full((bsz,), 0.5, device=z.device, dtype=z.dtype)
            v0 = self.vel_net(torch.cat([z, torch.zeros_like(x1), self._time_embed(torch.zeros_like(tau))], dim=-1))
            v_mid = self.vel_net(torch.cat([z, 0.5 * v0, self._time_embed(t_half)], dim=-1))
            x1_hat = v_mid
            traj_hat = self._local_to_global(
                self._decode_inner(x1_hat, "chebyshev_basis", ft["pos0_local"]).unsqueeze(1), ft
            )
            aux_loss = self._trajectory_loss(traj_hat[:, 0], gt_actions, action_mask)
            return fm_loss + 0.5 * aux_loss, traj_hat, torch.ones(bsz, 1, device=z.device, dtype=z.dtype)

        pred_trajs, probs = self.predict_modes(backbone_out, ft)
        loss = self._trajectory_loss(pred_trajs[:, 0], gt_actions, action_mask)
        return loss, pred_trajs, probs
