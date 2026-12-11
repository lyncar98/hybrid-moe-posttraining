# hybrid-moe-posttraining

> Post-training, **NVIDIA ModelOpt `W4A16_NVFP4` + `FP8` mixed-precision quantization**, pre-training dataset mixture auditing, and **powered statistical release gates** for hybrid GatedDeltaNet + GQA Mixture-of-Experts models (`Qwen/Qwen3.6-35B-A3B`).

[![CI](https://github.com/lyncar98/hybrid-moe-posttraining/actions/workflows/ci.yml/badge.svg)](https://github.com/lyncar98/hybrid-moe-posttraining/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-ChatLPO%2Fqwen36--chile--sft--v3--nvfp4-yellow)](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4)

---

## Why this exists

Our first 35B hybrid Mixture-of-Experts fine-tune ([`ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora`](https://huggingface.co/ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora)) trained on 55,000 off-template rows (`0%` ChatML), passed offline BF16 merge parity (`0.0` rounding error) and dynamic FP8 quantization (`0.999021` cosine similarity) — and was immediately blocked by our post-merge smoke check after failing to emit a clean end-of-sequence stop on **3 of 4 prompts (`25.0%` EOS clean rate)**.

Cosine parity verifies merge math. It does not verify that a fine-tuned model still knows how to stop talking, invoke strict tool schemas, or abstain when asked about fabricated domain codes.

This repository packages the **pre-training dataset auditors, QLoRA & NLL-anchored DPO recipes, NVIDIA ModelOpt `0.49.0` `W4A16_NVFP4` post-training quantization script, and powered statistical release gates** we built to take `Qwen/Qwen3.6-35B-A3B` (`30` GatedDeltaNet linear-attention layers + `10` GQA layers, `256` routed experts top-8 active) from that blocked 55,000-row PoC to our production 9,239-row Blackwell checkpoint ([`ChatLPO/qwen36-chile-sft-v3-nvfp4`](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4)):

- **Primary fine-tuning wins (EOS termination, closed-world statutory grounding & strict tool calling):**
  1. **Bounded-budget EOS recovery:** `25.0%` (`1/4` smoke prompts in `v1-poc`) and `50.0%` (`26/52` on untuned Base `Qwen3.6-35B-A3B`) &rarr; **`100.0%`** (`52/52` paired, exact McNemar `p = 2.98e-8`) and **`99.03%`** (`307/310` on zero-leakage hidden evaluation, Wilson 95% CI `[97.19%, 99.67%]`).
  2. **EOS-gated + decree-verified delivery (`44.7%` &rarr; `91.5%`):** On a naive additive keyword rubric (`n = 47`), untuned Base appeared to score `93.90%` vs. SFT-v3's `94.72%` — because positive-only keyword matching rewarded truncated mid-sentence answers (`55.3%` truncated on Base) and invented Chilean statutes (`Decreto Supremo N° 418/2012`, `Decreto Supremo N° 462/2022`). Zeroing out fabricated decrees and mid-sentence truncations (`grade_grounded_response()` in [`scripts/eval_gate.py`](scripts/eval_gate.py)) separates Base (**`21/47 = 44.7%`**) from SFT-v3 NVFP4 (**`43/47 = 91.5%`**, `+46.8 pp`, exact McNemar `p = 4.77e-7`), including multi-OA unit-plan verification (`0/2` &rarr; `2/2`).
  3. **Live `qwen3_coder` strict MCP wire-schema tool calling:** **`40/40 = 100.0%`** on held-out Golden v2 + `3/3` builtin (`43/43`, Wilson 95% CI `[91.8%, 100.0%]`).
- **Less data, cleaner convergence — with explicit dataset-mismatch, holdout & PII audit mechanics:** Replacing `55,000` untemplated raw paragraphs (whose noisy batch-8 training loss went `2.3777 → 1.4426 → 1.6532` final logged batch loss) with **`9,239` 100%-ChatML governed rows** (`assistant_only_loss=True`, `enable_thinking=False`) converged to **`0.1194`** supervised assistant-turn training loss *(note: because the two runs differ in corpus, batch noise, and assistant-only token masking, training loss is not a cross-corpus benchmark; held-out behavioral gates are the actual proof)*. Contamination (`0 / 310` collisions) is enforced via pre-synthesis SQL exclusion of `32` `Grade × Subject` offerings (`269` OAs) plus `13`-gram + exact-prompt scanning (`scan_jsonl_contamination`); PII hygiene (`0` hits) combines public statutory provenance (`CC-BY-4.0` MINEDUC decrees + `MIT` UltraChat, zero school telemetry), Modulo-11 Chilean RUT (`is_valid_chilean_rut`, matching valid-format check-digit IDs while ignoring curriculum year ranges) / email / `+56` phone corpus scanning (`scan_pii_patterns`), and a `22`-prompt memorization smoke check.
- **`3.07×` Blackwell NVFP4 compression (`coarse_smoke_non_inferiority` framing) & marginal 7-call task economics:** Compressing the `71.93 GB` merged BF16 checkpoint down to **`21.81 GiB`** (`W4A16_NVFP4` on MoE/MLP + `FP8` on GQA & large GatedDeltaNet projections + `FP8` KV cache, keeping MoE routers and recurrent `in_proj_a/b` + `conv1d` in `BF16`) scored `94.34%` vs. `94.72%` BF16 across `n = 47` matched tasks (`-0.38 pp`, inside the `1/47 = 2.13 pp` single-item step size — establishing coarse non-inferiority against quantization collapse while running on a single 32 GiB AWS `g7.2xlarge` at **`1,300.5 tok/s`** and `$0.538 / 1M` output tokens). Across **`n = 64` live end-to-end 7-call annual curriculum workflows (`16` held-out courses × `4` variants = `448` LLM calls; [`evals/task-level-7call-64-courses-audit.json`](evals/task-level-7call-64-courses-audit.json))**, **`45 / 64 = 70.31%`** succeeded as complete teacher-usable plans (`5 / 16` courses passed all 4 variants, 16-course cluster 95% CI `[56.4%, 84.3%]`; `445 / 448 = 99.33%` per-call clean EOS, with the 3 non-EOS calls hitting `2,600`/`3,200`-token `max_tokens` caps; `98.44%` zero cross-grade/regime leaks), yielding **`$0.0130` (`~$0.013`) marginal GPU cost per successful interactive teacher task** (`13.05s` mean, `$0.00914` raw) and **`$0.0079` (`~$0.008`) batched** (`7.97s/course`, `$0.00558` raw; excluding the `$60.48/day` fixed warm-pod floor). Small `4–6` item canonical ML checks (**`34/35 = 97.1%`** across GSM8K `6/6`, MMLU-Pro `6/6`, GPQA `4/4`, IFEval `5/5`, Strict JSON `4/4`, AdvGuard `6/6`, and HumanEval `3/4`) are typed strictly as diagnostic anti-collapse smoke probes (`Wilson 95% CI [85.5%, 99.5%]`), not proof of zero general-capability regression.
- **`enable_thinking` right-censored 2K bounds vs. measured 7K uncapped cost (`1/16 = 6.25 pp` step size):** Under a fixed `max_tokens=2048` production cap (`16` paired tasks), leaving `<think>` enabled hit the 2,048-token ceiling on `4/16` items, yielding **right-censored lower-bound multipliers of `>= 4.91×` tokens and `>= 4.35×` latency/cost** alongside a budget-starved `-19.06 pp` drop (`2/4` GSM8K items cut off mid-`<think>`). Re-running the exact 16 items uncapped at `max_tokens=7000` (`0` truncations, `16/16` clean EOS; [`evals/followup-uncapped-thinking-and-unit40-audit.json`](evals/followup-uncapped-thinking-and-unit40-audit.json)) confirmed **all `4/4` (`100%`) GSM8K items pass** (`gsm8k-2` required `3,330` tokens / `26.43s` vs. `326` tokens / `3.45s` thinking-off — **`10.2×` tokens** on that item, **`4.61×` across all four GSM8K items**), while across all 16 items thinking consumed **`20,635` vs. `4,702` tokens (`4.39×`, `3.44×` wall time)** with binary pass rate tied at **`13 / 16` (`81.25%`)** and mean score differing by `-5.78 pp` (`89.84%` vs. `95.62%` [`15.30/16`]) — smaller than one binary item (`1/16 = 6.25 pp`, `directional_within_single_item_noise` in `audit_thinking_ablation()`).

For the companion **scale-to-zero EKS inference gateway, Karpenter/KEDA manifests, S3-to-NVMe fast weight sync, and Hybrid GatedDeltaNet `512`-token prefix-cache sizer** (building on [`aws-samples/sample-eks-inference-benchmarking-tool`](https://github.com/aws-samples/sample-eks-inference-benchmarking-tool)), see [`lyncar98/vllm-scale-to-zero-gateway`](https://github.com/lyncar98/vllm-scale-to-zero-gateway).

---

## Repository layout

```text
scripts/
  mix_audit.py                Stdlib-only SFT mixture, stratum-coverage, DPO length-bias, 13-gram contamination & Modulo-11 RUT/PII auditor
  eval_gate.py                Stdlib-only paired McNemar, closed-world decree/EOS grader, small-n NVFP4 parity & thinking-budget release gate
  quantize_nvfp4_modelopt.py  NVIDIA ModelOpt 0.49.0 W4A16_NVFP4 + FP8-attn PTQ script (with zero-GPU --dry-run-config)
recipes/
  sft_bf16_lora.yaml          Reference ChatML SFT configuration (bf16 LoRA & 32 GiB experts4bit-qlora profiles)
  dpo_nll_anchor.yaml         Iterative RPO-DPO (`loss_type=["sigmoid", "sft"]`, `precompute_ref_log_probs=True`)
  lambda_sweep_and_merge.md   Exact 0.0-error offline BF16 merge & merge-time lambda-sweep runbook
evals/
  deep-eval-results-*.json    5-track live Blackwell SM120 evaluation (310 held-out items, 2K thinking ablation, 512-tok APC)
  followup-uncapped-*.json    Uncapped 7,000-token thinking ablation (0 truncations, 4/4 GSM8K) & 40-item unit-plan breakdown
  task-level-7call-*.json     End-to-end 64-course × 7-call (448 live calls) teacher-usable & strict task-level pass-rate audit
  bf16-prepublish-*.json      Paired Base vs. SFT-BF16 vs. SFT-NVFP4 fidelity baseline
  results-g7-2xlarge-*.json   Concurrency sweep (c=1, 8, 32, 64) and multi-shot curriculum prefix-cache benchmarks
docs/
  finetuning-hillclimb-recipe.md            Full post-mortem of Run 1 (`v1-poc`) and the 4-stage verifier-driven hillclimb design
  part5-blackwell-nvfp4-curriculum-engine.md  Part 5 technical writeup & five benchmark audits
tests/                        Fast unit test suite (runs in <0.5s with zero GPU or network dependencies)
```

---

## Quickstart (zero GPU needed)

All pre-training auditors, statistical release gates, and mixed-precision quantization rule verifiers run in pure Python, no GPU required:

```bash
# 1. Compare the blocked 55k off-template v1 PoC against the 9,239-row governed v3 production mix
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

# 6. Run Ruff + pytest unit test suite
ruff check scripts tests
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
- **AWS EKS Inference Benchmarking Reference:** [`aws-samples/sample-eks-inference-benchmarking-tool`](https://github.com/aws-samples/sample-eks-inference-benchmarking-tool)
- **Medium Engineering Series & Technical Articles:**
  1. [“Plan My Whole Year”: The Request That Made Us Build Our Own Model](https://medium.com/@lyndon.carlson/plan-my-whole-year-the-request-that-made-us-build-our-own-model-18d82c57751a)
  2. [Before Our First Token: Building Inference That’s Safe to Turn On](https://medium.com/@lyndon.carlson/before-our-first-token-building-inference-thats-safe-to-turn-on-dfa3d7df6a40)
  3. [The Agent Is the Workload: Sizing Qwen3.6 for Real Agent Tasks](https://medium.com/@lyndon.carlson/the-agent-is-the-workload-sizing-qwen3-6-for-real-agent-tasks-93b70093c886)
  4. [We fine-tuned a 35B model and it forgot how to stop talking](https://medium.com/@lyndon.carlson/we-fine-tuned-a-35b-model-and-it-forgot-how-to-stop-talking-990a0e2edcc4)
  5. [It Stops Talking Now: Fixing a 35B Fine-Tune, and Five Ways Our Benchmarks Lied](./docs/part5-blackwell-nvfp4-curriculum-engine.md)
  - *Related evaluation & governance background:* [Everyone Is Building AI Agents. Almost Nobody Is Evaluating Them Correctly.](https://medium.com/@lyndon.carlson/everyone-is-building-ai-agents-almost-nobody-is-evaluating-them-correctly-2e6e0e3a426d) · [Who Owns AI After It Ships?](https://medium.com/@lyndon.carlson/who-owns-ai-after-it-ships-9e17c58cee8f) · [Kimi K3 is not the story. China is rewriting the economics of frontier AI](https://medium.com/@lyndon.carlson/kimi-k3-is-not-the-story-china-is-rewriting-the-economics-of-frontier-ai-ce59d8f3c69e)

## License

MIT. See [LICENSE](./LICENSE).
