"""Planner, Implementer, Self-Repair, and Scientific Critic agents for RSI-Action."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

import yaml

from rsi_action.harness.ledger import ExperimentLedger, ExperimentRecord
from rsi_action.harness.llm import LLMClient


CONFIG_CAPABILITY_REFERENCE = """
Available `experiment.yaml` configuration knobs (all optional overrides merged onto parent config):
representation:
  ego_center_origin: bool (default true; on 2D driving centers coordinates around ego pos0; on N-DoF robot arms (`coord_space: ndof`) anchors predicted action chunks as residuals around current joint configuration `pos0`, whereas `false` predicts unanchored absolute action targets)
  ego_se2_align: bool (default false; rotates 2D planar scenes into ego heading frame; no-op when `coord_space == "ndof"`)
  state_features: "pos_only" | "kinematic" | "fourier_kinematic"
  num_fourier_bands: int (e.g. 4 or 6)
  polyline_features: "none" | "endpoints" | "point_vectors"  (only relevant if dataset has polylines)
  top_k_map_polylines: int (e.g. 32, 64, 96, 128)
  camera_mode: "none" | "front_only" | "wrist_only" | "surround_3cam" | "panoramic_concat"  (when dataset has multiple cameras such as workspace `front` + eye-in-hand `wrist`, `surround_3cam` encodes all cameras as separate view-embedded token streams and `panoramic_concat` stitches views horizontally)
  image_crop_top_frac: float (e.g. 0.0, 0.15, 0.25 — note: on tabletop manipulation avoid cropping away objects near the top of the workspace!)
  image_scale: float (e.g. 1.0, 1.25)
  kinematic_noise_std: float (e.g. 0.0, 0.01, 0.03 — proprioceptive/state noise injection to prevent causal confusion / covariate shift)
  se2_aug_deg: float (e.g. 0.0, 15.0, 30.0 — global SE(2) rotation train augmentation when `coord_space == "se2_planar"` and images are absent)
  use_custom_transform: bool (calls custom_input_transform in workspace_template/custom_modules.py)

architecture:
  backbone_type: "mlp" | "temporal_conv" | "gru_seq" | "pointnet_transformer" | "perceiver_cross_attn" | "custom"
    ("custom" instantiates CustomBackbone in workspace_template/custom_modules.py)
  hidden_dim: int (e.g. 128, 256, 384, 512)
  num_layers: int (e.g. 2, 3, 4, 6)
  num_heads: int (must divide hidden_dim, e.g. 4 or 8)
  dropout: float (e.g. 0.05, 0.1, 0.15)
  fusion_mode: "concat" | "film" (Feature-wise Linear Modulation conditioned on task/intent + current proprioceptive state/velocity)
  vision_backbone: "tiny_cnn" | "resnet18" | "convnext_tiny"
  pretrained_vision: bool (true/false)
  num_latents: int (e.g. 12, 16, 24 for perceiver_cross_attn)

output_param:
  param_type: "direct_xy" | "delta_xy" | "kinematic_bicycle" | "chebyshev_basis" | "multimodal_wta" | "flow_matching"
    (note: on `ndof` robot arms, `kinematic_bicycle` executes a differentiable bounded 2nd-order joint-acceleration integrator + direct gripper control; `chebyshev_basis`, `multimodal_wta`, and `flow_matching` model smooth multi-DoF action chunks)
  num_modes: int (e.g. 6 for multimodal_wta or flow_matching)
  basis_degree: int (e.g. 6, 8, 10, 12 for chebyshev_basis, multimodal_wta, or flow_matching)
  wta_inner_param: "direct_xy" | "delta_xy" | "chebyshev_basis" (inner parameterization per mode for multimodal_wta)
  cls_loss_weight: float (e.g. 0.1, 0.2, 0.4 for multimodal_wta mode classification)
  flow_steps: int (e.g. 8, 12 for flow_matching ODE solver)

loss:
  loss_type: "huber" | "l1" | "mse"
  huber_delta: float (e.g. 0.5, 1.0, 2.0)
  horizon_decay_gamma: float (e.g. 0.985, 1.0, 1.01)
  vel_loss_weight: float (e.g. 0.0, 0.05, 0.15 — auxiliary velocity smoothness/matching loss)
  acc_loss_weight: float (e.g. 0.0, 0.02, 0.05 — auxiliary acceleration/jerk regularization)
  fde_loss_weight: float (e.g. 0.0, 0.1, 0.25 — endpoint anchor loss)

training:
  batch_size: int (e.g. 32, 64, 128)
  epochs: int (keep fast & comparable: e.g. 45-70 for Waymo Motion, 25-40 for Waymo E2E vision)
  lr: float (e.g. 3e-4, 5e-4, 1e-3, 1.5e-3)
  weight_decay: float (e.g. 1e-4, 5e-4, 1e-3)
  grad_clip: float (e.g. 1.0, 2.0)
  warmup_frac: float (e.g. 0.05, 0.1)
"""


WAVE_INSTRUCTIONS = {
    1: (
        "representation",
        "WAVE 1 — INPUT REPRESENTATION ABLATION: Hold architecture & output head near the baseline (or clean MLP/ResNet stem) "
        "and systematically ablate INPUT REPRESENTATIONS across the parallel GPU slots: coordinate frame alignment (ego_se2_align), "
        "state temporal features (pos_only vs kinematic vs fourier_kinematic), polyline encodings (endpoints vs point_vectors, top_k_map_polylines) "
        "if polylines exist, camera views/crops (none vs front_only vs surround_3cam vs panoramic_concat, image_crop_top_frac) if images exist, "
        "and SE(2)/kinematic data augmentations. Include 1 proposal with `use_custom_transform: true` authoring a domain-specific feature enrichment in `workspace_template/custom_modules.py`.",
    ),
    2: (
        "architecture",
        "WAVE 2 — MODEL ARCHITECTURE ABLATION: Branch from the best Wave 1 representation winner (`champion_exp_id`) "
        "and ablate NEURAL BACKBONE ARCHITECTURES across the parallel GPU slots: compare `temporal_conv`, `gru_seq`, "
        "`pointnet_transformer`, `perceiver_cross_attn`, `fusion_mode: film`, vision backbones (`tiny_cnn` vs `resnet18` vs `convnext_tiny`) if images exist, "
        "AND include AT LEAST 2 proposals with `architecture.backbone_type: 'custom'` where `code_edit_plan` designs a genuinely novel PyTorch `CustomBackbone` "
        "in `workspace_template/custom_modules.py` (for example: ego-centric distance-biased cross-attention, hierarchical temporal-to-map gated transformer, "
        "or multi-scale spatial pyramid attention over surround camera tokens).",
    ),
    3: (
        "output_param",
        "WAVE 3 — OUTPUT ACTION PARAMETERIZATION & LOSS ABLATION: Branch from the current `champion_exp_id` "
        "and ablate OUTPUT ACTION PARAMETERIZATIONS across all parallel GPU slots: systematically test `direct_xy`, `delta_xy` (cumulative velocity integration), "
        "`kinematic_bicycle` (differentiable physical acceleration + curvature vehicle model), `chebyshev_basis` (smooth orthogonal polynomial trajectory basis), "
        "`multimodal_wta` (K=6 Winner-Takes-All hypotheses with `direct_xy`, `delta_xy`, and `chebyshev_basis` inner parameterizations), and `flow_matching` (Conditional Flow Matching ODE policy).",
    ),
    4: (
        "synthesis_and_hyperparams",
        "WAVE 4 — COMPOUND SYNTHESIS & HYPERPARAMETER OPTIMIZATION: Examine the entire Experiment Ledger across Waves 0-3! "
        "Combine compatible winning ideas across representations, architectures (including any strong custom modules), and output parameterizations, "
        "while sweeping key hyperparameters & auxiliary losses (`lr`, `weight_decay`, `batch_size`, `basis_degree`, `vel_loss_weight`, `acc_loss_weight`, "
        "`fde_loss_weight`, `cls_loss_weight`, `dropout`, and slightly higher `epochs` budget) to produce the strongest final policy.",
    ),
}


def extract_python_code(text: str) -> str:
    fenced = re.findall(r"```(?:python)?\s*([\s\S]*?)```", text)
    for block in reversed(fenced):
        if "import torch" in block or "def " in block or "class " in block:
            return block.strip() + "\n"
    return text.strip() + "\n"


class ResearchAgents:
    """Multi-agent ensemble driving hypothesis generation, PyTorch synthesis, repair, and critique."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def propose_wave(
        self,
        wave: int,
        num_proposals: int,
        dataset_profile: dict[str, Any],
        ledger: ExperimentLedger,
        champion: ExperimentRecord,
    ) -> list[dict[str, Any]]:
        axis_name, wave_goal = WAVE_INSTRUCTIONS.get(
            wave,
            (
                "synthesis_and_hyperparams",
                "Propose high-leverage experiments improving composite_score on validation.",
            ),
        )

        system_prompt = (
            "You are Principal Autonomous Driving & Embodied AI Research Planner in an automated Recursive Self-Improvement (RSI) lab. "
            "Your objective is to minimize `composite_score` (= 0.5 * ADE + 0.5 * minADE_6) on the locked validation split while maintaining physical smoothness (low ComfortJerk) and fast inference. "
            "Design clean, controlled, scientifically informative parallel experiments that avoid redundant configs."
        )

        user_prompt = f"""
## Dataset Profile
```json
{json.dumps(dataset_profile, indent=2)}
```

## Current Champion Experiment (`{champion.exp_id}`)
- Validation Metrics: `{json.dumps(champion.val_metrics)}`
- Champion Config:
```yaml
{yaml.safe_dump(champion.config, sort_keys=False)}
```

## Prior Experiment Ledger & Takeaways
{ledger.format_history_for_agent()}

## Configuration & Custom Code Capabilities
{CONFIG_CAPABILITY_REFERENCE}

## Current Wave Directive (Wave {wave} — `{axis_name}`)
{wave_goal}

Propose exactly {num_proposals} distinct parallel experiments for Wave {wave}.
Each proposal branches from `parent_exp_id` (usually `{champion.exp_id}`, or another strong prior experiment if synthesizing a custom module branch) and applies `config_overrides` (nested dict matching `experiment.yaml` sections).
If the proposal requires writing custom PyTorch code in `workspace_template/custom_modules.py`, set `code_edit_plan` to `{{"target_file": "workspace_template/custom_modules.py", "specification": "<detailed architectural specification including tensor shapes and residual/attention math>"}}`; otherwise set `code_edit_plan` to `null`.
IMPORTANT runtime rule: keep per-trial wall-clock fast (~20-90s on an NVIDIA H200 GPU): avoid huge sequence lengths or >80 epochs. Ensure `num_heads` divides `hidden_dim`.

Respond with JSON matching this exact structure:
{{
  "wave_rationale": "Brief scientific strategy for this wave",
  "proposals": [
    {{
      "slug": "short_snake_case_name",
      "parent_exp_id": "{champion.exp_id}",
      "ablation_axis": "{axis_name}",
      "title": "Concise human-readable title",
      "hypothesis": "Falsifiable scientific hypothesis explaining expected metric shift",
      "config_overrides": {{ ... }},
      "code_edit_plan": null
    }}
  ]
}}
"""
        resp = self.llm.complete_json(system_prompt, user_prompt, temperature=0.5)
        proposals = resp.get("proposals", [])
        if not isinstance(proposals, list) or len(proposals) == 0:
            raise RuntimeError(f"Planner returned empty proposals: {resp}")
        return proposals[:num_proposals]

    def implement_code_edit(
        self,
        target_file: str,
        current_code: str,
        specification: str,
        merged_config: dict[str, Any],
        dataset_profile: dict[str, Any],
    ) -> str:
        system_prompt = (
            "You are a Staff PyTorch Research Engineer writing clean, bug-free, bf16-safe PyTorch code for NVIDIA H200 GPUs. "
            "Preserve all existing public function and class signatures (`custom_input_transform(repr_dict, cfg)` and `CustomBackbone(cfg, hidden_dim)`). "
            "Handle optional modalities gracefully (`None` checks on `state_seq_h`, `poly_toks`, `vis_toks`), ensure masks never cause NaN in softmax/attention (e.g., always keep an unmasked global/context token), "
            "and avoid `LazyLinear` inside custom modules when `hidden_dim` is already known."
        )
        user_prompt = f"""
## Dataset Input Modalities
```json
{json.dumps(dataset_profile.get("input_modalities", {}), indent=2)}
```

## Experiment Config
```yaml
{yaml.safe_dump(merged_config, sort_keys=False)}
```

## Current `{target_file}`
```python
{current_code}
```

## Exact `repr_dict` Contract Passed to `custom_input_transform(repr_dict, cfg)` and `CustomBackbone.forward(repr_dict)`
- `repr_dict["state_tensor"]`: float Tensor `[B, T_past, D_s]` or `None`
- `repr_dict["state_mask"]`: bool Tensor `[B, T_past]` or `None`
- `repr_dict["poly_tokens"]`: float Tensor `[B, N_poly, P, D_p]` or `None` (first `xy = poly_tokens[..., :2]`)
- `repr_dict["poly_mask"]`: bool Tensor `[B, N_poly, P]` or `None`
- `repr_dict["vision_tensor"]`: float Tensor `[B, V, 3, H_img, W_img]` or `None`
- `repr_dict["context_vec"]`: float Tensor `[B, D_ctx]` (any global vector features added by `custom_input_transform` can be concatenated onto `repr_dict["context_vec"]`!)
- `repr_dict["frame_transform"]`: dict of frame transform tensors (DO NOT modify `frame_transform`)
- Additionally, `CustomBackbone.forward(repr_dict)` receives `repr_dict["pre_encoded"]` containing:
  - `ctx_tok`: `[B, H]`, `state_seq_h`: `[B, T_past, H]` or `None`, `state_pooled`: `[B, H]`,
  - `poly_toks`: `[B, N_poly, H]` or `None`, `poly_valid`: `[B, N_poly]` bool or `None`, `poly_pooled`: `[B, H]` or `None`,
  - `vis_toks`: `[B, N_vis_patches, H]` or `None`, `vis_pooled`: `[B, H]` or `None`,
  and MUST return `{{"latent": Tensor[B, H], "tokens": Tensor[B, L, H]}}`.

## Architectural / Representation Specification to Implement
{specification}

Keep your implementation concise (<120 lines), vectorized, and fast. Write the complete updated Python file `{target_file}` inside a single ```python ... ``` block.
Make sure both `custom_input_transform` and `CustomBackbone` remain defined and importable even if only one was modified.
"""
        for attempt in range(3):
            raw = self.llm.complete_text(system_prompt, user_prompt, temperature=0.3)
            code = extract_python_code(raw)
            try:
                ast.parse(code)
                return code
            except SyntaxError as exc:
                user_prompt += f"\n\nSyntaxError in your previous code ({exc}). Output complete valid Python."
        raise RuntimeError(f"Implementer failed to produce valid Python syntax for {target_file}")

    def repair_failed_trial(
        self,
        target_file: str,
        current_code: str,
        current_config: dict[str, Any],
        error_log_tail: str,
    ) -> tuple[str, dict[str, Any]]:
        system_prompt = (
            "You are a PyTorch Debugging Specialist fixing a failed ML experiment in an isolated git worktree. "
            "Diagnose the exact root cause from the traceback and return fixed Python code and/or config."
        )
        user_prompt = f"""
## Failed Experiment Config
```yaml
{yaml.safe_dump(current_config, sort_keys=False)}
```

## Current `{target_file}`
```python
{current_code}
```

## Traceback / Log Tail
```text
{error_log_tail[-2500:]}
```

Return a JSON object with:
{{
  "diagnosis": "1-sentence root cause",
  "config_fixes": {{}},
  "updated_python_code": "complete valid Python contents of {target_file}"
}}
"""
        resp = self.llm.complete_json(system_prompt, user_prompt, temperature=0.2)
        new_code = resp.get("updated_python_code") or current_code
        if "```" in new_code:
            new_code = extract_python_code(new_code)
        ast.parse(new_code)
        cfg_fixes = resp.get("config_fixes") or {}
        return new_code, cfg_fixes

    def critique_wave(
        self,
        wave: int,
        axis: str,
        previous_champion: ExperimentRecord,
        wave_records: list[ExperimentRecord],
        dataset_profile: dict[str, Any],
    ) -> dict[str, Any]:
        # Deterministic primary ranking on locked validation composite_score + LLM scientific synthesis
        succeeded = [
            r for r in wave_records if r.status == "succeeded" and "composite_score" in r.val_metrics
        ]
        prev_score = float(previous_champion.val_metrics.get("composite_score", float("inf")))

        best_in_wave = min(succeeded, key=lambda r: float(r.val_metrics["composite_score"])) if succeeded else None
        if best_in_wave is not None and float(best_in_wave.val_metrics["composite_score"]) < prev_score - 1e-5:
            new_champion_id = best_in_wave.exp_id
        else:
            new_champion_id = previous_champion.exp_id

        system_prompt = (
            "You are the Chief Scientific Critic reviewing a completed parallel wave of action-prediction experiments. "
            "Analyze the empirical validation metrics rigorously, explain *why* certain representations, architectures, "
            "output parameterizations, or losses outperformed or failed, and distill actionable insights for the next wave."
        )

        wave_lines = []
        for r in wave_records:
            wave_lines.append(
                json.dumps(
                    {
                        "exp_id": r.exp_id,
                        "title": r.title,
                        "hypothesis": r.hypothesis,
                        "status": r.status,
                        "val_metrics": r.val_metrics,
                        "num_parameters": r.num_parameters,
                        "wall_time_s": r.wall_time_s,
                        "error": r.error_message[:200] if r.error_message else "",
                    }
                )
            )

        user_prompt = f"""
## Dataset: `{dataset_profile.get('dataset_name')}`
Previous Champion: `{previous_champion.exp_id}` -> `{json.dumps(previous_champion.val_metrics)}`
Selected Post-Wave Champion (by locked val `composite_score`): `{new_champion_id}`

## Wave {wave} (`{axis}`) Results
{chr(10).join(wave_lines)}

For every experiment in Wave {wave}, assign a `decision` (`"PROMOTED"` if `{new_champion_id}`, `"VALIDATED_INSIGHT"` if it beat previous champion or revealed an important trade-off like much lower minADE_6 or ComfortJerk, `"DISCARDED"` if worse, or `"CRASHED"` if failed) and a crisp 1-sentence `rationale`.
Also write `wave_takeaways` (3-5 bullet strings) summarizing causal empirical findings.

Return JSON:
{{
  "champion_exp_id": "{new_champion_id}",
  "wave_takeaways": ["...", "..."],
  "experiment_verdicts": {{
    "<exp_id>": {{"decision": "...", "rationale": "..."}}
  }}
}}
"""
        try:
            critique = self.llm.complete_json(system_prompt, user_prompt, temperature=0.3)
        except Exception as exc:
            critique = {
                "champion_exp_id": new_champion_id,
                "wave_takeaways": [f"Automated metric selection promoted {new_champion_id} (LLM critique fallback: {exc})."],
                "experiment_verdicts": {},
            }

        # Enforce ground-truth metric guard: never promote a worse or crashed model over previous champion
        critique["champion_exp_id"] = new_champion_id
        return critique
