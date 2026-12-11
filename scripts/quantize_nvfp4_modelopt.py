#!/usr/bin/env python3
"""Quantize a merged BF16 Qwen3.5/Qwen3.6 Hybrid MoE checkpoint to NVIDIA ModelOpt NVFP4
(`W4A16_NVFP4` MoE/MLP + `FP8` attention + `FP8` KV cache).

Matches NVIDIA's `nvidia/Qwen3.6-35B-A3B-NVFP4` mixed-precision checkpoint layout
(`model_type/qwen3_5_moe/ptq/w4a16_nvfp4-fp8_attn-kv_fp8_cast`), compressing a
71.93 GB BF16 checkpoint 3.07x down to 21.81 GiB so it serves on a single 32 GiB
NVIDIA Blackwell GPU (e.g., AWS `g7.2xlarge`, SM120) with `vLLM >= 0.34.0` using
`--quantization modelopt_fp4`, `--moe-backend marlin`, `--kv-cache-dtype fp8`, and
`--attention-backend FLASHINFER` (`{"use_trtllm_attention":true}`).

Supports `--dry-run-config` (stdlib-only, no GPU required) to inspect and audit
the mixed-precision module-matching rules before launching GPU calibration.

Usage:
    # Inspect the mixed-precision quantization policy locally (zero GPU needed):
    python scripts/quantize_nvfp4_modelopt.py --dry-run-config

    # Quantize a merged BF16 Qwen3.6-35B-A3B checkpoint on GPU:
    python scripts/quantize_nvfp4_modelopt.py \
        --model-dir ./checkpoints/qwen36-merged-bf16 \
        --output-dir ./checkpoints/qwen36-merged-nvfp4 \
        --calib-samples 128 \
        --calib-seq-len 512
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any


def build_qwen35_moe_w4a16_nvfp4_cfg() -> dict[str, Any]:
    """Build the `w4a16_nvfp4-fp8_attn-kv_fp8_cast` ModelOpt quant_cfg.

    Mirrors NVIDIA ModelOpt's Qwen3.5/3.6 MoE mixed-precision PTQ recipe:
      - Routed MoE experts (`*mlp*gate_proj*`, `*mlp*up_proj*`, `*mlp*down_proj*`,
        fused `gate_up_proj`), shared experts, and `lm_head`: W4A16 NVFP4
        (FP4 E2M1 weights, group_size=16, dynamic FP8 E4M3 block scale, BF16 activations).
      - Full softmax `self_attn` and large GatedDeltaNet `linear_attn` projections
        (`in_proj_qkv`, `in_proj_z`, `out_proj`): FP8 E4M3 weights + activations.
      - KV cache: FP8 cast (`*[kv]_bmm_quantizer`).
      - Sensitivity-guarded BF16 exclusions: MoE routing gates (`mlp.gate`,
        `mlp.shared_expert_gate`), GatedDeltaNet recurrent decay/beta projections
        & causal depthwise conv (`linear_attn.in_proj_a`, `linear_attn.in_proj_b`,
        `conv1d`), embeddings, RMSNorms, vision tower (`*visual*`), and MTP layers.
    """
    nvfp4_weight = {
        "num_bits": (2, 1),
        "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
        "axis": None,
        "enable": True,
    }
    fp8_tensor = {
        "num_bits": (4, 3),
        "axis": None,
        "enable": True,
    }

    return {
        "quant_cfg": {
            "*": {"enable": False},
            # W4A16 NVFP4 on routed MoE, shared-expert, and MLP weights.
            "*mlp*gate_proj*weight_quantizer*": nvfp4_weight,
            "*mlp*up_proj*weight_quantizer*": nvfp4_weight,
            "*mlp*down_proj*weight_quantizer*": nvfp4_weight,
            "*mlp*gate_up_proj*weight_quantizer*": nvfp4_weight,
            # FP8 on full softmax GQA projections (weights + activations).
            "*self_attn*weight_quantizer": fp8_tensor,
            "*self_attn*input_quantizer": fp8_tensor,
            # FP8 on large GatedDeltaNet linear-attention projections.
            "*linear_attn.in_proj_qkv*weight_quantizer": fp8_tensor,
            "*linear_attn.in_proj_qkv*input_quantizer": fp8_tensor,
            "*linear_attn.in_proj_z*weight_quantizer": fp8_tensor,
            "*linear_attn.in_proj_z*input_quantizer": fp8_tensor,
            "*linear_attn.out_proj*weight_quantizer": fp8_tensor,
            "*linear_attn.out_proj*input_quantizer": fp8_tensor,
            # FP8 KV cache cast.
            "*[kv]_bmm_quantizer": fp8_tensor,
            "*softmax_quantizer": {"enable": False},
            # Sensitivity-critical BF16 exclusions (evaluated in insertion order).
            "*mlp.gate.*": {"enable": False},
            "*mlp.shared_expert_gate*": {"enable": False},
            "*router*": {"enable": False},
            "*linear_attn.in_proj_a*": {"enable": False},
            "*linear_attn.in_proj_b*": {"enable": False},
            "*conv1d*": {"enable": False},
            "*visual*": {"enable": False},
            "*vision_tower*": {"enable": False},
            "*mtp*": {"enable": False},
            "*embed_tokens*": {"enable": False},
            "*norm*": {"enable": False},
            # W4A16 NVFP4 on lm_head weights (BF16 input activations).
            "*lm_head*weight_quantizer": nvfp4_weight,
            "*lm_head*input_quantizer": {"enable": False},
        },
        "algorithm": "max",
    }


def resolve_quantizer_precision(quantizer_name: str, cfg: dict[str, Any] | None = None) -> str:
    """Simulate ModelOpt's last-matching-wildcard policy for a quantizer path.

    Returns one of: ``"W4A16_NVFP4"``, ``"FP8"``, or ``"BF16_UNQUANTIZED"``.
    """
    qcfg = (cfg or build_qwen35_moe_w4a16_nvfp4_cfg())["quant_cfg"]
    matched_rule: dict[str, Any] = {"enable": False}
    for pattern, rule in qcfg.items():
        if fnmatch.fnmatchcase(quantizer_name, pattern):
            matched_rule = rule
    if not matched_rule.get("enable", False):
        return "BF16_UNQUANTIZED"
    num_bits = tuple(matched_rule.get("num_bits", ()))
    if num_bits == (2, 1):
        return "W4A16_NVFP4"
    if num_bits == (4, 3):
        return "FP8"
    return "CUSTOM"


def load_calibration_texts(
    calib_jsonl: str | None,
    calib_dataset: str,
    calib_samples: int,
) -> list[str]:
    """Load calibration prompts from a local JSONL file or Hugging Face dataset."""
    texts: list[str] = []

    if calib_jsonl and Path(calib_jsonl).is_file():
        with open(calib_jsonl, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "messages" in row and isinstance(row["messages"], list):
                    parts = [
                        f"{m.get('role', 'user')}: {m.get('content', '')}"
                        for m in row["messages"]
                        if isinstance(m, dict) and m.get("content")
                    ]
                    text = "\n".join(parts)
                elif "text" in row:
                    text = str(row["text"])
                else:
                    text = json.dumps(row, ensure_ascii=False)
                if text.strip():
                    texts.append(text)
                if len(texts) >= calib_samples:
                    break
        if texts:
            return texts

    from datasets import load_dataset

    if calib_dataset == "cnn_dailymail":
        ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split=f"train[:{calib_samples}]")
        texts = [row["article"] for row in ds if row.get("article")]
    else:
        ds = load_dataset(calib_dataset, split=f"train[:{calib_samples}]")
        col = "text" if "text" in ds.column_names else ds.column_names[0]
        texts = [str(row[col]) for row in ds if row.get(col)]
    return texts[:calib_samples]


def compute_manifest_digest(output_dir: Path) -> tuple[int, int, str]:
    """Return (shard_count, total_bytes, sha256_manifest_digest) for an exported checkpoint."""
    shards = sorted(output_dir.glob("*.safetensors"))
    h = hashlib.sha256()
    total_bytes = 0
    for p in sorted(output_dir.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        size = p.stat().st_size
        total_bytes += size
        h.update(f"{p.name}:{size}\n".encode("utf-8"))
    return len(shards), total_bytes, h.hexdigest()


def verify_export(output_dir: Path) -> dict[str, Any]:
    """Validate that `hf_quant_config.json` and safetensors shards match expected layout."""
    qcfg_path = output_dir / "hf_quant_config.json"
    if not qcfg_path.is_file():
        raise RuntimeError(f"Missing {qcfg_path} after ModelOpt export.")

    qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
    quant_layers = qcfg.get("quantization", {}).get("quantized_layers", {})
    w4a16_count = sum(
        1 for v in quant_layers.values() if v.get("quant_algo") == "W4A16_NVFP4"
    )
    fp8_count = sum(1 for v in quant_layers.values() if v.get("quant_algo") == "FP8")
    kv_algo = qcfg.get("quantization", {}).get("kv_cache_quant_algo")
    shard_count, total_bytes, digest = compute_manifest_digest(output_dir)

    summary = {
        "producer": qcfg.get("producer"),
        "quant_algo": qcfg.get("quantization", {}).get("quant_algo"),
        "kv_cache_quant_algo": kv_algo,
        "w4a16_nvfp4_layers": w4a16_count,
        "fp8_layers": fp8_count,
        "shard_count": shard_count,
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 2),
        "manifest_digest": digest,
    }
    if shard_count == 0 or w4a16_count == 0:
        raise RuntimeError(f"Export verification failed: {summary}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ModelOpt W4A16_NVFP4 + FP8-attn PTQ for Qwen3.5/3.6 Hybrid MoE models."
    )
    parser.add_argument(
        "--dry-run-config",
        action="store_true",
        help="Print the resolved mixed-precision quantization policy and sample layer assignments (no GPU needed).",
    )
    parser.add_argument("--model-dir", help="Path to merged BF16 Hugging Face checkpoint")
    parser.add_argument("--output-dir", help="Destination directory for NVFP4 checkpoint")
    parser.add_argument("--calib-jsonl", default=None, help="Optional local JSONL calibration dataset")
    parser.add_argument("--calib-dataset", default="cnn_dailymail", help="HF dataset fallback for calibration")
    parser.add_argument("--calib-samples", type=int, default=128, help="Number of calibration samples")
    parser.add_argument("--calib-seq-len", type=int, default=512, help="Max tokens per calibration sample")
    parser.add_argument("--max-gpu-mem-gib", type=int, default=26, help="Max GiB per GPU for device_map=auto")
    parser.add_argument("--max-cpu-mem-gib", type=int, default=150, help="Max GiB CPU RAM for device_map=auto")
    parser.add_argument("--export-max-shard-size", default="10GB", help="Safetensors max shard size")
    args = parser.parse_args(argv)

    cfg = build_qwen35_moe_w4a16_nvfp4_cfg()
    if args.dry_run_config:
        sample_layers = [
            "model.layers.0.mlp.experts.0.gate_proj.weight_quantizer",
            "model.layers.0.mlp.shared_expert.down_proj.weight_quantizer",
            "model.layers.0.mlp.gate.weight_quantizer",
            "model.layers.3.self_attn.q_proj.weight_quantizer",
            "model.layers.3.self_attn.k_bmm_quantizer",
            "model.layers.0.linear_attn.in_proj_qkv.weight_quantizer",
            "model.layers.0.linear_attn.in_proj_a.weight_quantizer",
            "model.layers.0.linear_attn.conv1d.weight_quantizer",
            "lm_head.weight_quantizer",
            "lm_head.input_quantizer",
        ]
        report = {
            "recipe": "model_type/qwen3_5_moe/ptq/w4a16_nvfp4-fp8_attn-kv_fp8_cast",
            "algorithm": cfg["algorithm"],
            "sample_layer_resolutions": {
                name: resolve_quantizer_precision(name, cfg) for name in sample_layers
            },
        }
        print(json.dumps(report, indent=2))
        return 0

    if not args.model_dir or not args.output_dir:
        parser.error("--model-dir and --output-dir are required unless --dry-run-config is set.")

    t0 = time.time()
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"config.json not found in {model_dir}")

    import modelopt
    import modelopt.torch.quantization as mtq
    import torch
    from modelopt.torch.export import export_hf_checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(
        f"[init] torch={torch.__version__} modelopt={modelopt.__version__} "
        f"gpus={torch.cuda.device_count()}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    calib_texts = load_calibration_texts(args.calib_jsonl, args.calib_dataset, args.calib_samples)

    max_memory: dict[int | str, str] = {
        i: f"{args.max_gpu_mem_gib}GiB" for i in range(torch.cuda.device_count())
    }
    max_memory["cpu"] = f"{args.max_cpu_mem_gib}GiB"

    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_dir,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            max_memory=max_memory,
            trust_remote_code=True,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            max_memory=max_memory,
            trust_remote_code=True,
        )
    model.eval()

    try:
        from modelopt.recipe.loader import load_recipe

        quant_cfg = load_recipe("model_type/qwen3_5_moe/ptq/w4a16_nvfp4-fp8_attn-kv_fp8_cast").quantize
    except Exception:
        quant_cfg = cfg

    first_device = next(
        (p.device for p in model.parameters() if p.device.type == "cuda"),
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
    )

    def forward_loop(m: Any) -> None:
        with torch.no_grad():
            for text in calib_texts:
                enc = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.calib_seq_len,
                )
                enc = {k: v.to(first_device) for k, v in enc.items()}
                m(**enc, use_cache=False)

    mtq.quantize(model, quant_cfg, forward_loop=forward_loop)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        export_hf_checkpoint(
            model,
            export_dir=str(output_dir),
            max_shard_size=args.export_max_shard_size,
        )
    tokenizer.save_pretrained(output_dir)
    for extra in (
        "chat_template.jinja",
        "generation_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ):
        src = model_dir / extra
        dst = output_dir / extra
        if src.is_file() and not dst.is_file():
            shutil.copy2(src, dst)

    summary = verify_export(output_dir)
    (output_dir / "nvfp4_export_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "hybrid-moe-posttraining.nvfp4-export/v1",
                "recipe": "model_type/qwen3_5_moe/ptq/w4a16_nvfp4-fp8_attn-kv_fp8_cast",
                "calib_samples": len(calib_texts),
                "calib_seq_len": args.calib_seq_len,
                "elapsed_seconds": round(time.time() - t0, 1),
                **summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
