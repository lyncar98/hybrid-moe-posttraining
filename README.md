# hybrid-moe-posttraining

> Post-training, **NVIDIA ModelOpt `W4A16_NVFP4` + `FP8` mixed-precision quantization**, pre-training dataset mixture auditing, and **powered statistical release gates** for hybrid GatedDeltaNet + GQA Mixture-of-Experts models (`Qwen/Qwen3.6-35B-A3B`).

[![CI](https://github.com/lyncar98/hybrid-moe-posttraining/actions/workflows/ci.yml/badge.svg)](https://github.com/lyncar98/hybrid-moe-posttraining/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-ChatLPO%2Fqwen36--chile--sft--v3--nvfp4-yellow)](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4)

---

## Why this exists

Our first 35B hybrid Mixture-of-Experts fine-tune ([`ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora`](https://huggingface.co/ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora)) passed offline BF16 merge parity (`0.0` rounding error) and dynamic FP8 quantization (`0.999021` cosine similarity) — then failed to emit a clean end-of-sequence stop on **3 of 4 prompts (`25.0%` EOS clean rate)**.

Cosine parity verifies merge math. It does not verify that a fine-tuned model still knows how to stop talking, invoke strict tool schemas, or abstain when asked about fabricated domain codes.

This repository packages the **pre-training dataset auditors, QLoRA & NLL-anchored DPO recipes, NVIDIA ModelOpt `0.49.0` `W4A16_NVFP4` post-training quantization script, and powered statistical release gates** we built to take `Qwen/Qwen3.6-35B-A3B` (`30` GatedDeltaNet linear-attention layers + `10` GQA layers, `256` routed experts top-8 active) from that failed 55,000-row PoC to our production 9,239-row Blackwell checkpoint ([`ChatLPO/qwen36-chile-sft-v3-nvfp4`](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4)):

- **EOS termination recovery:** `25.0%` (`1/4` smoke prompts in `v1-poc`) &rarr; **`99.03%`** (`307/310` on zero-leakage hidden evaluation, Wilson 95% CI `[97.19%, 99.67%]`) and **`100.0%`** (`52/52` on paired bounded-budget gate vs. `50.0%` on untuned Base, exact McNemar `p = 2.98e-8`).
- **Less data, 14× lower loss:** Cutting `55,000` untemplated rows down to **`9,239` 100%-ChatML governed rows** (`assistant_only_loss=True`, `enable_thinking=False`, 32 Grade × Subject slices strictly held out prior to synthesis) drove supervised loss from `1.6532` down to **`0.1194`** (`96.26%` token accuracy).
- **`3.07×` Blackwell NVFP4 compression with `-0.38 pp` behavioral drift:** Compressing the `71.93 GB` merged BF16 checkpoint down to **`21.81 GiB`** (`W4A16_NVFP4` on MoE/MLP + `FP8` on GQA & large GatedDeltaNet projections + `FP8` KV cache, keeping MoE routers and recurrent `in_proj_a/b` + `conv1d` in `BF16`) preserved `94.34%` vs `94.72%` BF16 across 47 matched tasks while running on a single 32 GiB AWS `g7.2xlarge` (`$2.52/hr`) at **`1,300.5 tok/s`** (`$0.538 / 1M` output tokens).
- **`enable_thinking` production trap quantified:** Leaving `<think>` enabled on structured curriculum & math tasks under production token budgets inflated output tokens by **`4.91×`**, latency/cost by **`4.35×`**, and *degraded* accuracy by **`-19.06 pp`** (`94.84%` &rarr; `75.78%`).

For the companion **scale-to-zero EKS inference gateway, Karpenter/KEDA manifests, S3-to-NVMe fast weight sync, and Hybrid GatedDeltaNet `512`-token prefix-cache sizer**, see [`lyncar98/vllm-scale-to-zero-gateway`](https://github.com/lyncar98/vllm-scale-to-zero-gateway).

---

## Repository layout

```text
scripts/
  mix_audit.py                Stdlib-only SFT mixture, stratum-coverage, DPO length-bias & 13-gram contamination auditor
  eval_gate.py                Stdlib-only paired McNemar, Wilson CI, MDE sample-size planner & NVFP4 parity release gate
  quantize_nvfp4_modelopt.py  NVIDIA ModelOpt 0.49.0 W4A16_NVFP4 + FP8-attn PTQ script (with zero-GPU --dry-run-config)
recipes/
  sft_bf16_lora.yaml          Reference ChatML SFT configuration (bf16 LoRA & 32 GiB experts4bit-qlora profiles)
  dpo_nll_anchor.yaml         Iterative RPO-DPO (`loss_type=["sigmoid", "sft"]`, `precompute_ref_log_probs=True`)
  lambda_sweep_and_merge.md   Exact 0.0-error offline BF16 merge & merge-time lambda-sweep runbook
evals/
  deep-eval-results-*.json    5-track live Blackwell SM120 evaluation (310 held-out items, thinking ablation, 512-tok APC)
  bf16-prepublish-*.json      Paired Base vs. SFT-BF16 vs. SFT-NVFP4 fidelity baseline
  results-g7-2xlarge-*.json   Concurrency sweep (c=1, 8, 32, 64) and multi-shot curriculum prefix-cache benchmarks
docs/
  finetuning-hillclimb-recipe.md  Full post-mortem of Run 1 (`v1-poc`) and the 4-stage verifier-driven hillclimb design
tests/                        Fast stdlib-only unit test suite (runs in <0.5s with zero GPU or network dependencies)
```

---

## Quickstart (zero GPU needed)

All pre-training auditors, statistical release gates, and mixed-precision quantization rule verifiers run on Python 3.11+ stdlib alone:

```bash
# 1. Compare the failed 55k off-template v1 PoC against the 9,239-row governed v3 production mix
python scripts/mix_audit.py --profile v1-poc
python scripts/mix_audit.py --profile v3-production

# 2. Audit a DPO preference JSONL for length-hacking and repeated boilerplate stub negatives
python scripts/mix_audit.py --dpo-jsonl your_dpo_pairs.jsonl

# 3. Reproduce the v1 blocking EOS smoke alarm vs. the v3 n=310 + NVFP4 release gate
python scripts/eval_gate.py --profile v1-poc
python scripts/eval_gate.py --profile v3-nvfp4

# 4. Plan paired sample sizes for a 10-pt or 5-pt guardrail MDE at 80% power
python scripts/eval_gate.py --plan-mde 0.10 --discordant-rate 0.20
python scripts/eval_gate.py --plan-mde 0.05 --discordant-rate 0.10

# 5. Inspect the exact Qwen3.5/3.6 Hybrid MoE mixed-precision NVFP4 layer policy
python scripts/quantize_nvfp4_modelopt.py --dry-run-config

# 6. Run the unit test suite
pytest -q
```

---

## Quantizing a merged BF16 `Qwen3.6-35B-A3B` checkpoint to ModelOpt `NVFP4`

On a CUDA host with `pip install -e ".[ptq]"` (`nvidia-modelopt>=0.49.0`):

```bash
python scripts/quantize_nvfp4_modelopt.py \
  --model-dir /path/to/qwen36-merged-bf16 \
  --output-dir /path/to/qwen36-merged-nvfp4 \
  --calib-samples 128 \
  --calib-seq-len 512
```

Mixed-precision allocation across the 40 hybrid layers (`30` GatedDeltaNet + `10` GQA):
- **`W4A16_NVFP4` (`161` quantized module groups):** Routed MoE experts (`mlp.experts`), shared experts (`mlp.shared_expert`), and `lm_head` in 4-bit FP4 E2M1 (`group_size=16`, dynamic FP8 E4M3 block scales, BF16 activations) executed via vLLM's SM120 **Marlin** kernel.
- **`FP8` E4M3 (`130` quantized module groups + KV cache):** Full softmax `self_attn.{q,k,v,o}_proj`, large GatedDeltaNet projections (`linear_attn.{in_proj_qkv,in_proj_z,out_proj}`), and `kv_cache_quant_algo: "FP8"`.
- **`BF16` preserved (sensitivity guard):** MoE routers (`mlp.gate`, `mlp.shared_expert_gate`), GatedDeltaNet recurrent decay/beta gates & depthwise causal conv (`linear_attn.in_proj_a`, `linear_attn.in_proj_b`, `linear_attn.conv1d`), token embeddings, and RMSNorms.

---

## Companion series & artifacts

- **Public Model Weights & Model Card:** [`ChatLPO/qwen36-chile-sft-v3-nvfp4`](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4) (plus Run 1 post-mortem artifact [`ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora`](https://huggingface.co/ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora))
- **Serving Infrastructure & Scale-to-Zero Gateway:** [`lyncar98/vllm-scale-to-zero-gateway`](https://github.com/lyncar98/vllm-scale-to-zero-gateway)
- **Medium Engineering Series:**
  1. [“Plan My Whole Year”: The Request That Made Us Build Our Own Model](https://medium.com/@lyndon.carlson/plan-my-whole-year-the-request-that-made-us-build-our-own-model-18d82c57751a)
  2. [Before Our First Token: Building Inference That's Safe to Turn On](https://medium.com/@lyndon.carlson/before-our-first-token-building-inference-thats-safe-to-turn-on-dfa3d7df6a40)
  3. *The Agent Is the Workload: Sizing Qwen3.6 for Real Agent Tasks*
  4. *We fine-tuned a 35B model and it forgot how to stop talking*

## License

MIT. See [LICENSE](./LICENSE).
