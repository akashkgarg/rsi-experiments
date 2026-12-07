"""Unit and GPU smoke tests for RSI-Action schemas, representations, architectures, output heads, and tamper guards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rsi_action.data.schema import CanonicalActionDataset
from rsi_action.eval.evaluator import evaluate_prediction_file, evaluate_predictions
from rsi_action.harness.llm import LLMClient, extract_json_object
from rsi_action.harness.worktree import WorktreeManager
from workspace_template.train import ActionPolicyModel


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_extract_json_object():
    raw = "Here is the plan:\n```json\n{\"proposals\": [{\"slug\": \"test_1\"}]}\n```\nDone."
    parsed = extract_json_object(raw)
    assert parsed["proposals"][0]["slug"] == "test_1"


def test_llm_client_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    for key in (
        "RSI_LLM_PROVIDER",
        "RSI_LLM_MODEL",
        "RSI_LLM_BASE_URL",
        "RSI_LLM_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)

    # No env vars -> HTTP config is None
    assert LLMClient()._resolve_http_config() is None

    # Anthropic API key auto-selects Anthropic messages endpoint
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert LLMClient()._resolve_http_config() == (
        "anthropic",
        "https://api.anthropic.com/v1",
        "sk-ant-test",
        "claude-sonnet-4-6",
    )

    # OpenAI API key selects OpenAI endpoint
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    assert LLMClient()._resolve_http_config() == (
        "openai",
        "https://api.openai.com/v1",
        "sk-openai-test",
        "gpt-4o",
    )

    # Custom OpenAI-compatible local server works even without an API key
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("RSI_LLM_BASE_URL", "http://localhost:8000/v1/")
    monkeypatch.setenv("RSI_LLM_MODEL", "qwen2.5-coder-32b")
    assert LLMClient()._resolve_http_config() == (
        "openai",
        "http://localhost:8000/v1",
        None,
        "qwen2.5-coder-32b",
    )


def test_evaluator_metrics_and_tamper_guard(tmp_path: Path):
    gt = np.zeros((4, 10, 2), dtype=np.float32)
    gt[:, :, 0] = np.linspace(1.0, 10.0, 10)[None, :]
    mask = np.ones((4, 10), dtype=bool)

    # Multimodal K=2 where mode 0 has 1m error and mode 1 is exact
    preds = np.stack([gt + np.array([1.0, 0.0]), gt.copy()], axis=1)
    probs = np.array([[0.8, 0.2]] * 4, dtype=np.float32)
    m = evaluate_predictions(preds, gt, mask, dt=0.1, mode_probs=probs)
    assert abs(m["ADE"] - 1.0) < 1e-4
    assert abs(m["minADE_6"] - 0.0) < 1e-4
    assert abs(m["composite_score"] - 0.5) < 1e-4

    # Verify tamper detection on Waymo Motion val split
    motion_dir = REPO_ROOT / "data" / "waymo_motion"
    if (motion_dir / "val.npz").exists():
        val_ds = CanonicalActionDataset(motion_dir, "val")
        pred_file = tmp_path / "preds.npz"
        np.savez(pred_file, pred_trajs=val_ds.actions.numpy()[:, None, :, :])
        with pytest.raises(RuntimeError, match="TAMPER DETECTED"):
            evaluate_prediction_file(pred_file, motion_dir, split="val", expected_split_sha256="deadbeef")


@pytest.mark.parametrize(
    "backbone_type,param_type,se2_align",
    [
        ("mlp", "direct_xy", False),
        ("temporal_conv", "delta_xy", True),
        ("gru_seq", "kinematic_bicycle", True),
        ("pointnet_transformer", "chebyshev_basis", True),
        ("perceiver_cross_attn", "multimodal_wta", True),
        ("custom", "flow_matching", False),
    ],
)
def test_waymo_motion_all_axes_forward_backward(backbone_type: str, param_type: str, se2_align: bool):
    motion_dir = REPO_ROOT / "data" / "waymo_motion"
    if not (motion_dir / "train.npz").exists():
        pytest.skip("waymo_motion cache not prepared")

    ds = CanonicalActionDataset(motion_dir, "train")
    batch = ds.collate_indices([0, 1, 2, 3])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    batch = batch.to(device)

    cfg = {
        "representation": {
            "ego_center_origin": True,
            "ego_se2_align": se2_align,
            "state_features": "fourier_kinematic",
            "polyline_features": "point_vectors",
            "top_k_map_polylines": 32,
            "se2_aug_deg": 15.0,
            "use_custom_transform": True,
        },
        "architecture": {
            "backbone_type": backbone_type,
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "fusion_mode": "film",
        },
        "output_param": {
            "param_type": param_type,
            "num_modes": 6,
            "basis_degree": 8,
            "wta_inner_param": "chebyshev_basis",
            "flow_steps": 4,
        },
        "loss": {
            "loss_type": "huber",
            "vel_loss_weight": 0.05,
            "acc_loss_weight": 0.02,
            "fde_loss_weight": 0.1,
        },
    }

    model = ActionPolicyModel(cfg, ds.metadata, horizon=60, action_dim=2, dt=ds.dt).to(device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        loss, pred_tr, probs = model.forward_train(batch, progress=0.5)
    assert torch.isfinite(loss)
    loss.backward()

    model.eval()
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        eval_tr, eval_p = model.forward_eval(batch)
    assert eval_tr.shape[0] == 4 and eval_tr.shape[2:] == (60, 2)
    assert torch.isfinite(eval_tr).all()


@pytest.mark.parametrize("cam_mode,vis_backbone", [("surround_3cam", "tiny_cnn"), ("panoramic_concat", "resnet18")])
def test_waymo_e2e_vision_forward_backward(cam_mode: str, vis_backbone: str):
    e2e_dir = REPO_ROOT / "data" / "waymo_e2e"
    if not (e2e_dir / "train.npz").exists():
        pytest.skip("waymo_e2e cache not prepared")

    ds = CanonicalActionDataset(e2e_dir, "train")
    batch = ds.collate_indices([0, 1, 2, 3])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    batch = batch.to(device)

    cfg = {
        "representation": {
            "ego_center_origin": True,
            "state_features": "kinematic",
            "camera_mode": cam_mode,
            "image_crop_top_frac": 0.25,
        },
        "architecture": {
            "backbone_type": "perceiver_cross_attn",
            "vision_backbone": vis_backbone,
            "pretrained_vision": False,
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "fusion_mode": "film",
        },
        "output_param": {
            "param_type": "multimodal_wta",
            "num_modes": 6,
            "basis_degree": 8,
            "wta_inner_param": "chebyshev_basis",
        },
        "loss": {"vel_loss_weight": 0.05},
    }

    model = ActionPolicyModel(cfg, ds.metadata, horizon=20, action_dim=2, dt=ds.dt).to(device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        loss, _, _ = model.forward_train(batch, progress=0.5)
    assert torch.isfinite(loss)
    loss.backward()


def test_worktree_tamper_detection(tmp_path: Path):
    wm = WorktreeManager(REPO_ROOT, tmp_path / "test_campaign")
    wt_path, _ = wm.create_experiment_worktree("test_campaign", "exp_tamper", None, {})
    wm.verify_worktree_integrity(wt_path)
    # Simulate illegal edit to evaluator.py
    eval_file = wt_path / "rsi_action" / "eval" / "evaluator.py"
    eval_file.write_text(eval_file.read_text() + "\n# tampered\n")
    with pytest.raises(RuntimeError, match="TAMPER DETECTED"):
        wm.verify_worktree_integrity(wt_path)


@pytest.mark.parametrize(
    "param_type,ego_center,cam_mode",
    [
        ("direct_xy", True, "front_only"),
        ("delta_xy", True, "wrist_only"),
        ("kinematic_bicycle", True, "surround_3cam"),
        ("chebyshev_basis", False, "panoramic_concat"),
        ("multimodal_wta", True, "surround_3cam"),
        ("flow_matching", True, "surround_3cam"),
    ],
)
def test_ndof_manipulator_all_axes_forward_backward(param_type: str, ego_center: bool, cam_mode: str):
    from rsi_action.data.schema import CanonicalActionBatch

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bsz, t_past, t_fut, d_s, d_act = 4, 8, 16, 14, 14
    batch = CanonicalActionBatch(
        sample_id=[f"s{i}" for i in range(bsz)],
        actions=torch.randn(bsz, t_fut, d_act, device=device) * 0.2,
        action_mask=torch.ones(bsz, t_fut, dtype=torch.bool, device=device),
        state_seq=torch.randn(bsz, t_past, d_s, device=device) * 0.5,
        state_mask=torch.ones(bsz, t_past, dtype=torch.bool, device=device),
        images={
            "front": torch.randint(0, 255, (bsz, 1, 3, 64, 64), dtype=torch.uint8, device=device),
            "wrist": torch.randint(0, 255, (bsz, 1, 3, 64, 64), dtype=torch.uint8, device=device),
        },
        context={"intent": torch.tensor([0, 3, 7, 9], dtype=torch.long, device=device)},
        ego_kinematics={
            "pos0": torch.randn(bsz, d_act, device=device) * 0.3,
            "vel0": torch.zeros(bsz, d_act, device=device),
            "speed0": torch.ones(bsz, device=device) * 0.2,
        },
        dt=0.02,
    )
    meta = {
        "coord_space": "ndof",
        "num_intents": 10,
        "dt": 0.02,
        "dt_past": 0.02,
        "gripper_indices": [6, 13],
        "state_mean": [0.0] * d_s,
        "state_std": [1.0] * d_s,
    }
    cfg = {
        "representation": {
            "ego_center_origin": ego_center,
            "state_features": "fourier_kinematic",
            "camera_mode": cam_mode,
        },
        "architecture": {
            "backbone_type": "perceiver_cross_attn",
            "vision_backbone": "tiny_cnn",
            "pretrained_vision": False,
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "fusion_mode": "film",
        },
        "output_param": {
            "param_type": param_type,
            "num_modes": 6,
            "basis_degree": 8,
            "wta_inner_param": "chebyshev_basis",
            "flow_steps": 4,
        },
        "loss": {"vel_loss_weight": 0.05, "acc_loss_weight": 0.02, "fde_loss_weight": 0.1},
    }

    model = ActionPolicyModel(cfg, meta, horizon=t_fut, action_dim=d_act, dt=0.02).to(device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        loss, _, _ = model.forward_train(batch, progress=0.5)
    assert torch.isfinite(loss)
    loss.backward()

    model.eval()
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        eval_tr, eval_p = model.forward_eval(batch)
    assert eval_tr.shape[0] == bsz and eval_tr.shape[2:] == (t_fut, d_act)
    assert torch.isfinite(eval_tr).all()

