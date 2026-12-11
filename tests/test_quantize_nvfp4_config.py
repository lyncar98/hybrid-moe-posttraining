"""Unit tests for the ModelOpt W4A16_NVFP4 + FP8 attention mixed-precision policy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import quantize_nvfp4_modelopt as qnv  # noqa: E402


def test_routed_and_shared_moe_experts_and_lm_head_use_w4a16_nvfp4():
    cfg = qnv.build_qwen35_moe_w4a16_nvfp4_cfg()
    assert qnv.resolve_quantizer_precision("model.layers.0.mlp.experts.12.gate_proj.weight_quantizer", cfg) == "W4A16_NVFP4"
    assert qnv.resolve_quantizer_precision("model.layers.5.mlp.experts.0.gate_up_proj.weight_quantizer", cfg) == "W4A16_NVFP4"
    assert qnv.resolve_quantizer_precision("model.layers.39.mlp.shared_expert.down_proj.weight_quantizer", cfg) == "W4A16_NVFP4"
    assert qnv.resolve_quantizer_precision("lm_head.weight_quantizer", cfg) == "W4A16_NVFP4"
    # Activations on W4A16 layers remain BF16 (unquantized input_quantizer)
    assert qnv.resolve_quantizer_precision("model.layers.0.mlp.experts.12.gate_proj.input_quantizer", cfg) == "BF16_UNQUANTIZED"
    assert qnv.resolve_quantizer_precision("lm_head.input_quantizer", cfg) == "BF16_UNQUANTIZED"


def test_gqa_and_large_deltanet_projections_and_kv_cache_use_fp8():
    cfg = qnv.build_qwen35_moe_w4a16_nvfp4_cfg()
    for name in [
        "model.layers.3.self_attn.q_proj.weight_quantizer",
        "model.layers.3.self_attn.o_proj.input_quantizer",
        "model.layers.3.self_attn.k_bmm_quantizer",
        "model.layers.3.self_attn.v_bmm_quantizer",
        "model.layers.0.linear_attn.in_proj_qkv.weight_quantizer",
        "model.layers.0.linear_attn.in_proj_z.input_quantizer",
        "model.layers.0.linear_attn.out_proj.weight_quantizer",
    ]:
        assert qnv.resolve_quantizer_precision(name, cfg) == "FP8", name


def test_sensitivity_critical_routers_and_recurrent_deltanet_gates_stay_bf16():
    cfg = qnv.build_qwen35_moe_w4a16_nvfp4_cfg()
    for name in [
        "model.layers.0.mlp.gate.weight_quantizer",
        "model.layers.0.mlp.shared_expert_gate.weight_quantizer",
        "model.layers.0.linear_attn.in_proj_a.weight_quantizer",
        "model.layers.0.linear_attn.in_proj_b.weight_quantizer",
        "model.layers.0.linear_attn.conv1d.weight_quantizer",
        "model.embed_tokens.weight_quantizer",
        "model.layers.0.input_layernorm.weight_quantizer",
        "model.visual.blocks.0.mlp.fc1.weight_quantizer",
    ]:
        assert qnv.resolve_quantizer_precision(name, cfg) == "BF16_UNQUANTIZED", name


def test_dry_run_config_cli_runs_without_gpu(capsys):
    rc = qnv.main(["--dry-run-config"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["recipe"] == "model_type/qwen3_5_moe/ptq/w4a16_nvfp4-fp8_attn-kv_fp8_cast"
    assert out["sample_layer_resolutions"]["lm_head.weight_quantizer"] == "W4A16_NVFP4"
    assert out["sample_layer_resolutions"]["model.layers.0.linear_attn.in_proj_a.weight_quantizer"] == "BF16_UNQUANTIZED"
