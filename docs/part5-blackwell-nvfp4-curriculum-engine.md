# It Stops Talking Now: Fixing a 35B Fine-Tune, and Five Ways Our Benchmarks Lied

*Compressing a Chilean curriculum MoE to 4-bit on one $2.52/hr Blackwell GPU — and the five benchmark blind spots we had to fix before trusting our own numbers.*

---

If you read [Part 4 of this series](https://medium.com/@lyndon.carlson/we-fine-tuned-a-35b-model-and-it-forgot-how-to-stop-talking-990a0e2edcc4) ([*"We fine-tuned a 35B model and it forgot how to stop talking"*](https://medium.com/@lyndon.carlson/we-fine-tuned-a-35b-model-and-it-forgot-how-to-stop-talking-990a0e2edcc4)), you remember how our first 35-billion-parameter QLoRA proof-of-concept failed.

We had fed `Qwen/Qwen3.6-35B-A3B` **55,000 rows that completely bypassed `apply_chat_template`** (`50,000` raw `LatamGPT` Spanish paragraphs plus `5,000` raw Markdown `TravelPlanner` rows repeated up to `111×`, `0%` ChatML). That checkpoint (`ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora`) passed offline BF16 merge parity (`0.0` rounding error) and dynamic FP8 quantization (`0.999021` cosine similarity) — and was immediately **blocked at our post-merge smoke gate before ever serving user traffic**, because it failed to emit `<|im_end|>` on **3 of 4 deterministic prompts (`25.0%` clean EOS)**. While designing the recovery plan, we also caught a `3.4×` chosen-vs-rejected length gap waiting in naive DPO preference pairs before we ever ran Stage 2.

Fixing the training data solved the runaway generation. Cutting `55,000` untemplated rows down to **`9,239` 100%-ChatML governed rows** (`classmind-sft-mixture-v3`, `assistant_only_loss=True`, `enable_thinking=False`) drove supervised loss from `1.6532` to **`0.1194`**, and compressing the merged **71.93 GB BF16** model to **21.81 GiB (`W4A16_NVFP4` + `FP8`)** put it on a single **$2.52/hr AWS `g7.2xlarge`** (NVIDIA RTX PRO 4500 Blackwell, 32 GiB GDDR7).

Then our *own* first-pass evaluation and serving reports tried to fool us five more times.

Our legacy keyword grader claimed untuned Base `Qwen3.6-35B-A3B` already scored **93.90%** vs. our fine-tune's **94.72%**. Our quantization summary treated a 47-item check and 35 canonical smoke probes like high-power equivalence proofs. Our `2,048`-token `<think>` ablation reported right-censored lower bounds as if they were unconfounded multipliers. Our `c=32` and `c=64` serving notes muddled kernel and output-length confounders. And our cold-boot fleet table accidentally assumed the one already-warm GPU sat idle while 15 new pods booted.

All of the data-hygiene auditors, statistical release gates, live Blackwell traces, and serving models are open-source and public:
- **Post-training, quantization & statistical release gates:** [`lyncar98/hybrid-moe-posttraining`](https://github.com/lyncar98/hybrid-moe-posttraining)
- **Self-hosted EKS inference gateway, Karpenter scale-to-zero & vLLM benchmarks:** [`lyncar98/vllm-scale-to-zero-gateway`](https://github.com/lyncar98/vllm-scale-to-zero-gateway)
- **Public weights & raw evaluation JSONs (`apache-2.0`):** [`ChatLPO/qwen36-chile-sft-v3-nvfp4`](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4)

Here is how the model was built, how it performs on a single Blackwell GPU at **`$0.0113` per successful teacher task**, and the **five benchmark blind spots** we codified into open-source guards so we never fall for them again.

---

## How the 9,239-Row Mixture Was Governed (and What Our Contamination & PII Audits Actually Check)

`Qwen/Qwen3.6-35B-A3B` is a hybrid Mixture-of-Experts architecture: **30 GatedDeltaNet linear-attention layers + 10 full softmax GQA layers**, 256 routed experts (top-8 active) plus a shared expert per block, activating ~3.0B of its 35.95B parameters per token.

In **`classmind-sft-mixture-v3`** (`9,239` train rows + `500` stratified validation rows, `16.89M` supervised tokens across Chilean MINEDUC OA-to-indicator alignment, 1–2 hop vertical spiral progressions, JEC unit/year plans, `DS 924` / `DS 257` statutory abstention, `690` deduped MCP tool trajectories, and `925` `ultrachat_200k` replay rows), **100% of turns** are pre-rendered ChatML or wire-schema `tool_calls` terminating cleanly on `<|im_end|>`.

Because *"0% contamination and 0% PII"* means nothing without inspectable code and explicit blind spots, both checks live in [`scripts/mix_audit.py`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/scripts/mix_audit.py):

1. **Pre-synthesis structural holdout + 13-gram overlap scan (`scan_jsonl_contamination`):** Before generating a single SFT prompt, **32 complete Grade × Subject offerings and 269 Objectives of Learning (OAs)** were partitioned out of the curriculum graph (`zero_grade_x_family_leakage: true`) to build the 310-item Held-Out Golden Suite. Scanning all `9,239` training rows against the evaluation suites with normalized exact-prompt matching and **13-gram sliding-window overlap** (`--train-jsonl` / `--eval-jsonl`) returned **`0` overlapping rows (`0.0%`)**.
2. **Modulo-11 Chilean RUT, Email & Phone Scanner + Prefix Probes (`is_valid_chilean_rut`, `scan_pii_patterns`):** Source provenance is public statutory text (`CC-BY-4.0` MINEDUC curriculum instruments + `ultrachat_200k`, zero school or student telemetry). Scanning all `9,239` rows (`--pii-jsonl`) and `22` verbatim memorization prefix probes for RFC-5322 emails, Chilean mobile numbers (`+56 9 XXXX XXXX`), and **Chilean RUT/RUN national IDs validated by their Modulo-11 check digit** — matching valid-format IDs (such as the standard placeholder `12.345.678-5`) while ignoring curriculum year ranges like `2023-2025` — returned **`0` hits**. *(Scope boundary: pattern + Modulo-11 validation catches structured identifiers, not free-text personal names, so excluding user logs at intake remains the primary control.)*

---

## Blind Spot #1: Additive Keyword Graders Reward Fake Laws and Truncated Essays

When our legacy additive rubric graded 47 matched non-tool domain prompts, untuned Base `Qwen3.6-35B-A3B` scored **93.90%** and our merged fine-tune scored **94.72%**. On paper, 12 hours of QLoRA had bought `+0.82 percentage points`.

In the raw transcripts, Base `Qwen3.6-35B-A3B` was **failing as a product on more than half of all prompts**:
- **Runaway generation (`50.0%` EOS failure):** On our 52-item bounded-budget promotion suite, Base failed to emit `<|im_end|>` on **26 of 52 items (`50.0%`)**, cutting off mid-sentence on **100%** of golden OA citations, spiral progressions, authority-isolation checks, and unit plans.
- **Confident statutory fabrication:** Asked for the governing decree of Chilean curriculum progressions, Base invented **`Decreto Supremo N° 418/2012`** and **`Decreto Supremo N° 462/2022`** — statutes that do not exist in Chilean education law — and scored **96.0%** because positive keyword matching saw *"Decreto"* and *"Bases Curriculares"*.

We replaced additive keyword credit with **closed-world statutory verification + clean-EOS delivery gating** in [`scripts/eval_gate.py`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/scripts/eval_gate.py) (`CANONICAL_CHILE_MINEDUC_DECREES`, `audit_decree_citations`, and `grade_grounded_response`): any non-existent Chilean decree (`fabricated_decree:418/2012`) or mid-sentence cutoff (`truncated_before_eos`) immediately zeroes delivery credit.

Once truncated essays and invented laws score `0.0`, the four real gains of `qwen36-chile-sft-v3-nvfp4` separate cleanly:

| Primary Capability | Base `Qwen3.6-35B-A3B` (BF16) | `qwen36-chile-sft-v3-nvfp4` (21.8 GiB) | Gain / Statistical Signal |
| :--- | :---: | :---: | :--- |
| **1. Bounded-Budget Clean EOS (`n=52` paired)** | `26 / 52` (`50.0%`) | **`52 / 52` (`100.0%`)** | **`+50.0 pp`** (exact McNemar $p = 2.98 \times 10^{-8}$) |
| **2. Closed-World Decree & EOS-Gated Delivery (`n=47`)** | `21 / 47` (`44.7%` pass / `47.54%` mean) | **`43 / 47` (`91.5%` pass / `94.34%` mean)** | **`+46.8 pp`** (exact McNemar $p = 4.77 \times 10^{-7}$; `0` fake decrees) |
| **3. Multi-OA Unit-Plan Verifier (`builtin:2` / `golden:40`)** | `54.16%` (`0.0%` EOS) | **`93.75%`** builtin / **`76.04%`** held-out (`100%` EOS)* | `0` cross-grade OA leaks; `37/40` (`92.5%`) full OA recall* |
| **4. Live Strict MCP Tool Calling (`vLLM qwen3_coder`, `n=43`)** | *(untrained on Athena MCP wire restraint)* | **`43 / 43` (`100.0%`)** (`40/40` held-out + `3/3` builtin) | Wilson 95% CI `[91.8%, 100.0%]` (`additionalProperties: false`) |
| **Held-Out Zero-Leakage MINEDUC Golden Eval v2 (`n=310`)** | `71.29%` strict pass | **`90.97%` strict pass / `95.62%` mean** | **`99.03%` clean EOS** (`307/310`), **`0` cross-regime leaks** |

*\*Exact arithmetic on `golden:unit_plan_constraints` (`n=40` held-out, `76.04%` mean / `40.0%` binary pass at `>= 0.85`; per-item audit in [`evals/followup-uncapped-thinking-and-unit40-audit.json`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/evals/followup-uncapped-thinking-and-unit40-audit.json)):* All `40/40` (`100%`) plans finished cleanly on `<|im_end|>` with `0` cross-grade OA leaks, and `16/40` scored `1.00`. Why did the remaining `24` items pull the mean to `76.04%` rather than `85.0%`? For two reasons:
1. **Different check denominators (`2` vs. `4` checks):** Multi-OA items check `3 required OAs + 1 pedagogical-hour budget = 4 checks` (so putting hours in the heading rather than a footer regex scores `3/4 = 0.75`), whereas single-OA Parvularia/EPJA items check `1 required OA + 1 hour budget = 2 checks` — so missing the hour regex on **`10` single-OA items scored `1/2 = 0.50`**, alongside **`11` three-OA hour-only misses at `3/4 = 0.75`** (`37/40 = 92.5%` complete OA recall).
2. **Three genuine OA-recall misses:** `3` of the `40` plans omitted `1–2` required OAs (`1` item scored `3/4 = 0.75`; `2` items missed two OAs plus the hour check at `1/4 = 0.25`, with one 3-check item scoring `0.42` in the batch run: `(16×1.00 + 12×0.75 + 9×0.50 + 0.42 + 2×0.25) / 40 = 30.42 / 40 = 76.04%`). Stage 2 RPO-DPO (`recipes/dpo_nll_anchor.yaml`) targets explicit footer hour formatting and multi-OA recall.

---

## Blind Spot #2: Overclaiming Small-$n$ Quantization Parity, 35-Item Smoke Probes, and `n < 100` `p99`s

To fit `Qwen3.6-35B-A3B` onto a single 32 GiB Blackwell GPU, we adapted the ModelOpt + vLLM recipe from AWS's public [`aws-samples/sample-eks-inference-benchmarking-tool`](https://github.com/aws-samples/sample-eks-inference-benchmarking-tool). After merging all 240 `experts4bit` QLoRA adapter tensors into exact BF16 (`0.0` merge rounding error), we ran **NVIDIA ModelOpt `0.49.0`** ([`scripts/quantize_nvfp4_modelopt.py`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/scripts/quantize_nvfp4_modelopt.py)):
- **`W4A16_NVFP4` (`161` module groups):** Routed MoE experts, shared experts, and `lm_head` in 4-bit FP4 E2M1 (`group_size=16`, dynamic FP8 E4M3 block scales, BF16 activations via vLLM's SM120 **Marlin** kernel).
- **`FP8` E4M3 (`130` module groups) + `FP8` KV Cache:** All 10 softmax `self_attn` stacks and 30 GatedDeltaNet `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` stacks.
- **`BF16` Sensitivity Guard:** MoE routers (`mlp.gate`, `mlp.shared_expert_gate`), GatedDeltaNet recurrent `in_proj_a/b` + `conv1d`, embeddings, and norms remain in BF16.

That shrank the model **`3.07×` (`71.93 GB` → `21.81 GiB`)**, leaving **`5.87 GiB` (`187,785` physical FP8 KV tokens)** on a single 32 GiB `g7.2xlarge`. *(Reconciling [Part 3's provisional `49,152`-token sizing](https://medium.com/@lyndon.carlson/the-agent-is-the-workload-sizing-qwen3-6-for-real-agent-tasks-93b70093c886): while `187,785` KV tokens easily fits `48K–128K` single-call contexts, in production we serve `--max-model-len 8192` because our 7-call annual curriculum fan-out keeps every call under `8K` tokens — trading monolithic long context for `c=32` batch throughput and `87.6%` prefix caching.)*

Auditing our own statistical claims exposed three small-$n$ traps, now blocked in code:

1. **`-0.38 pp` (`94.72%` BF16 → `94.34%` NVFP4) on `n=47` is coarse non-inferiority, not sub-point equivalence:** On 47 items, flipping one binary item moves the score by **`1/47 = 2.13 pp`** — so `-0.38 pp` (or NVFP4 edging BF16 by `+4.0 pp` on a 5-item sub-suite) sits inside single-item discretization noise and is not comparable to multi-thousand-item MMLU-Pro tables. Backed by `95.62%` on the 310-item held-out suite, `n=47` rules out **coarse quantization collapse (`>5–10 pp`)**. Both `audit_quantization_parity(-0.0038, n=47)` in `eval_gate.py` and our [Hugging Face Model Card](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4) now label this `coarse_smoke_non_inferiority`.
2. **Our `34 / 35` (`97.1%`) canonical ML check is an anti-collapse smoke probe, not "zero regression":** Across GSM8K (`6/6`), MMLU-Pro (`6/6`), GPQA Diamond (`4/4`), IFEval (`5/5`), Strict JSON (`4/4`), AdvGuard (`6/6`), and HumanEval Python (`3/4`), the model passed **`34 / 35` (`97.1%`, Wilson 95% CI `[85.5%, 99.5%]`)**. That catches catastrophic forgetting, not subtle drift: a `4/4` sub-test carries a **`[51.0%, 100.0%]`** Wilson 95% CI, whereas detecting a `5 pp` shift at 80% power requires `307–621` paired items. `canonical_ml_and_json_smoke_v3` is therefore typed as `role="diagnostic"` (`directional_signal_underpowered`).
3. **No `p99` below `n = 100` (`summarize_latencies`):** Reporting a "p99 latency" over `n=1`, `8`, or `32` requests just echoes the sample maximum. `summarize_latencies()` in [`scripts/benchmark_vllm_serving.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/benchmark_vllm_serving.py) enforces `MIN_SAMPLES_FOR_P99 = 100`, returning `p99: None` and reporting **`p50` (median) and `max`** whenever $n < 100$.

---

## Blind Spot #3: Right-Censored `<think>` Multipliers at 2K Tokens — and What Happened When We Uncapped to 7K

`Qwen3.6-35B-A3B` enables `<think>...</think>` reasoning by default unless callers send `chat_template_kwargs: {"enable_thinking": false}`. We first tested 16 paired items (12 structured curriculum/JSON prompts + 4 GSM8K math problems) at our production **`max_tokens = 2,048`** cap — and then **re-ran the exact same 16 items uncapped (`max_tokens = 7,000` inside our `8,192` window; `0` truncations)** on the live `g7.2xlarge` Blackwell pod ([`evals/followup-uncapped-thinking-and-unit40-audit.json`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/evals/followup-uncapped-thinking-and-unit40-audit.json)):

| Regime (`n=16` paired items on `g7.2xlarge`) | `enable_thinking: false` | `enable_thinking: true` | Measured Finding (`audit_thinking_ablation`) |
| :--- | :---: | :---: | :--- |
| **`max_tokens = 2,048`** — Completion Tokens | `3,461` tok | `16,982` tok *(4 cut off at 2K)* | **`>= 4.91×` token lower bound** *(right-censored!)* |
| **`max_tokens = 2,048`** — Wall Time & Cost | `6.69s` (`$0.0047`) | `29.12s` (`$0.0204`) | **`>= 4.35×` latency/cost lower bound** *(right-censored!)* |
| **`max_tokens = 2,048`** — Clean EOS & Score | **`100.0%`** / **`94.84%`** (GSM8K `4/4`) | `75.0%` / `75.78%` (GSM8K `2/4`) | `-19.06 pp` confounded by 2K `<think>` starvation |
| **`max_tokens = 7,000` (Uncapped)** — Tokens | `4,702` tok (GSM8K `1,363`) | **`20,635` tok** (GSM8K `6,281`) | **`4.39×` paired tokens** (**`4.61×`** on GSM8K; `0` truncations) |
| **`max_tokens = 7,000` (Uncapped)** — Wall Time | `10.73s` (`$0.0075`) | **`36.87s` (`$0.0258`)** | **`3.44×` batch-4 wall time** (**`4.08×`** per-item GSM8K latency) |
| **`max_tokens = 7,000` (Uncapped)** — Clean EOS & Score | **`100.0%`** / **`95.62%`** (GSM8K **`4/4`**) | **`100.0%`** / `89.84%` (GSM8K **`4/4`**) | GSM8K recovers to **`100%`**, but curriculum drifts **`-5.78 pp`** |

Calling the 2,048-token `4.91×` and `4.35×` ratios "unconfounded" was wrong: because `4` thinking runs slammed into the `2,048`-token ceiling, those ratios were **right-censored lower bounds** (`multipliers_are_lower_bounds: True` in `audit_thinking_ablation()`).

Running the uncapped `7,000`-token experiment replaced speculation with two concrete facts:
1. **The GSM8K drop at 2K was pure token-budget starvation:** Given headroom, all **`4/4` (`100.0%`) GSM8K items finished cleanly and passed** — `gsm8k-2` needed **`3,330` completion tokens and `26.43s`** (`9,512` characters of `<think>`) before emitting `#### 10`, versus `326` tokens and `3.45s` with thinking off.
2. **Uncapped `<think>` still hurts domain adherence on an `enable_thinking=False` SFT model:** Total `thinking: true` volume rose from `16,982` tokens (`29.12s`) at 2K to **`20,635` tokens (`36.87s`)** uncapped, yet overall score remained **`-5.78 pp` lower (`89.84%` vs. `95.62%`)**. Because `classmind-sft-mixture-v3` supervised exclusively direct non-thinking responses, 3,600-token `<think>` monologues on unit plans talked the model into mentioning next year's OAs (`MA06`, `CN08`) in visible output — tripping our cross-grade isolation guard.

---

## Blind Spot #4: Muddled Baseline Confounders at `c=32` and `c=64` (and What `51` Queued Requests Counts)

We benchmarked uncached throughput on `g7.2xlarge` (`vllm/vllm-openai:v0.34.0`, `--quantization modelopt_fp4 --moe-backend marlin --kv-cache-dtype fp8 --block-size 128 --max-num-seqs 32 --max-num-batched-tokens 8192`, FlashInfer TRT-LLM XQA attention, UUID-salted prompts forcing `0.0%` prefix cache hits):

| Concurrency (`n`) | Avg In / Out Tok | Output Tok/s (`W4A16_NVFP4`) | AWS Sample Ref (`W4A4`)* | $/1M Out Tok (`$2.52/hr`) | TTFT `p50 / max` | ITL `p50 / max` | E2E `p50 / max` | Peak KV % | Preemptions |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`c = 1`** (`n=1`) | `2,575 / 2,500` | **`190.5`** | `191.0` | `$3.675` | `0.15s / 0.15s` | `5.19 / 5.19 ms` | `13.12s / 13.12s` | `2.0%` | `0` |
| **`c = 8`** (`n=8`) | `2,578 / 2,500` | **`700.6`** | `700.5` | `$0.999` | `0.84s / 1.10s` | `11.08 / 11.30 ms` | `28.54s / 28.54s` | `16.2%` | `0` |
| **`c = 32`** (`n=32`) | `2,579 / 2,500` | **`1,300.5`** | `1,336.2` | **`$0.538`** | `2.50s / 4.34s` | `23.59 / 24.39 ms` | `61.45s / 61.50s` | `64.6%` | `0` |
| **`c = 64`** (`n=64`) | `2,579 / 1,250` | **`1,240.8`** (`3,800.9` tot/s) | *(2,500-out sweep)* | `$0.564` | `18.44s / 36.58s` | `25.12 / 25.51 ms` | `50.24s / 64.44s` | `54.9%` | `0` |

*\*Reference baseline from [`aws-samples/sample-eks-inference-benchmarking-tool`](https://github.com/aws-samples/sample-eks-inference-benchmarking-tool).*

`audit_baseline_comparability()` in [`scripts/benchmark_vllm_serving.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/benchmark_vllm_serving.py) prevents two easy misinterpretations of this table:

1. **Two confounders at `c=32` (`1,300.5` vs. `1,336.2 tok/s`, `-2.7%`):** The `aws-samples` baseline ran `nvidia/Qwen3.6-35B-A3B-NVFP4` (**`W4A4` FP4 activations**) with prefix caching disabled, whereas our pod serves **ModelOpt `W4A16_NVFP4` + `FP8` attention** (Marlin FP4-weight → BF16-activation dequantization) with `--enable-prefix-caching` enabled. Both the kernel path and prefix block hashing differ, so attributing `-2.7%` to prefix caching alone is unsupported.
2. **Mismatched output length at `c=64` (`1,250` vs. `2,500` output tokens) — and what `51` waiting requests actually measures:** Halving `max_tokens` to `1,250` doubles the prefill-to-decode ratio (`3,800.9` total tok/s), so `1,240.8 / 1,336.2` is not a like-for-like decode retention percentage. What `c=64` tests is overload admission control past `--max-num-seqs 32`: when all 64 prompts (`2,579` tokens each) arrive simultaneously at $t=0$, `--max-num-batched-tokens 8192` admits only `floor(8192 / 2579) = 3` new sequences per chunked-prefill step. Our Prometheus scrape caught **`vllm:num_requests_waiting` at its initial ramp peak of `51`** (`13` admitted to `RUNNING` + `51` waiting in `WAITING` = `64`) before steady-state decode settled at `32` running and `32` waiting — completing with **`0` KV preemptions and `0` errors**.

---

## Blind Spot #5: Shared-Queue Fleet Math vs. the `193s–283s` Cold Boot (and Cost per Successful Teacher Task)

In production, generating a 36-week Chilean annual curriculum is a **7-call workflow** (`1` annual outline followed by `6` parallel unit plans sharing `[system + normative_context + annual_outline]`). Because 30 of `Qwen3.6-35B-A3B`'s 40 layers are recurrent **GatedDeltaNet** blocks, vLLM `0.34.0` only snapshots prefix-cache state on **`512`-token boundaries** (`4 × block_size=128`; modeled in [`scripts/size_kv_cache.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/size_kv_cache.py)):
- Sub-`512`-token system prompts got **`0.0%` prefix cache hits** (`0 / 54,870` queried tokens).
- Crossing `2,048` tokens (`4 × 512`) and letting **Unit 1 prefill ~400 ms ahead of Units 2..6** pushed prefix cache hits to **`87.6%` (`2,176 / 2,483` tokens)** and cut unit TTFT **`8.4×` (`835 ms` → `99 ms`)**.

### Bringing Back Part 3's Core Metric: Cost per Successful Teacher Task

In [Part 3](https://medium.com/@lyndon.carlson/the-agent-is-the-workload-sizing-qwen3-6-for-real-agent-tasks-93b70093c886), we defined **cost per successful teacher task** — raw GPU cost divided by strict end-to-end verification pass rate — as the only economic number that matters (`compute_cost_per_successful_task()` in `benchmark_vllm_serving.py`). On 1 warm `$2.52/hr` `g7.2xlarge` at our **`90.97%` strict held-out Golden v2 pass rate**:
- **Single interactive 7-call teacher request:** `14.65s` wall time, `$0.0103` raw GPU cost $\div$ `0.9097` = **`$0.0113` (`~$0.011`) per successful teacher task**.
- **Pipelined 4-course wave (`28` calls at `c=24`):** `28.86s` per wave (`7.22s` and `$0.0051` raw GPU cost per 36-week course) $\div$ `0.9097` = **`$0.0056` per successful 36-week course**.

### Modeling Shared-Queue Cold Scale-Out Honestly

What happens when a school onboards **40 courses (`280` chained calls)** at once, starting from **1 always-warm baseline pod** while horizontal autoscaling boots `R - 1` additional pods?
- **Booting a cold vLLM pod on an already-warm EC2 node takes `193.0s`:** `25.0s` S3 → local NVMe RAID0 sync (`21.81 GiB` at `~872 MiB/s`) + `8.2s` safetensors load + `159.8s` Torch Inductor / Marlin / FlashInfer compilation and 51 CUDA graphs.
- **Karpenter scale-from-zero adds `~90s`** of EC2 `g7.2xlarge` provisioning (`~283.0s` total startup).

If you naively add `283s + 24.1s = 307.1s`, you assume the 1 already-warm pod sits idle while the other 15 pods boot — making scale-out look *slower* than 1 pod (`288.6s`). With a **shared work queue**, that warm pod keeps draining 4-course waves every `28.86s` (`~7.22s/course`) the entire time (`_simulate_shared_queue_cold_scale_out` in [`scripts/benchmark_vllm_serving.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/benchmark_vllm_serving.py)):

| Fleet Topology (`40` Courses = `280` Calls, Shared Queue) | Warm Max Courses / Pod | **Pre-Warmed Fleet** | **1 Warm + Cold Pods on Warm EC2 (`193s` boot)** | **1 Warm + Karpenter From Zero (`283s` boot)** |
| :--- | :---: | :---: | :---: | :---: |
| **`1× g7.2xlarge` (Always-Warm Baseline)** | `40` (`10` waves) | **`288.6s` (`4.81m`)** | **`288.6s`** *(0 cold pods)* | **`288.6s`** *(0 cold pods)* |
| **`4× g7.2xlarge`** | `10` | `77.1s` (`1.29m`) | `221.9s` (`3.70m`) | **`288.6s`** *(tie — warm pod claims all 40 by `259.7s`)* |
| **`8× g7.2xlarge`** | `5` | `43.5s` (`0.73m`) | `212.4s` (`3.54m`) | **`288.6s`** *(tie — `0.0s` saved)* |
| **`16× g7.2xlarge`** | `3` | **`24.1s` (`0.40m`)** | **`207.7s` (`3.46m`)** | **`288.6s`** *(tie — `0.0s` saved)* |

Look at what shared-queue dynamics actually show:
- **Cold pods on warm EC2 (`193s` boot):** By `t = 193s`, the 1 warm pod has already finished 24 courses (`6` waves at `173.2s`) and started wave 7 (`courses 25–28`, finishing at `202.0s`). The remaining `12` courses fan out across `15` newly ready pods (`<= 1` course/pod, `+14.65s`) and finish at **`207.7s`** — beating 1 pod's `288.6s` by `80.9s`, though cold-boot compilation still eats `93%` of elapsed wall time.
- **Karpenter from zero (`283s` boot):** By `t = 259.7s`, the 1 warm pod has finished 36 courses and already claimed the final 4 courses (`finishing at 288.6s` — ~39 courses' worth of work done by `283s`). All 15 newly provisioned GPUs come ready to an **empty queue**, tying 1 pod (`288.6s`, **`0.0s` saved**) while burning 15× the cold-boot GPU bill.

The fair engineering takeaway — and the reason we changed our autoscaling policy — is straightforward: **reactive scale-out buys you little to nothing for a single 40-course school batch (`0s` saved from cold nodes, `~81s` on warm nodes).** Keep 1 baseline `$2.52/hr` Blackwell pod warm (`288.6s` and `$0.20` for an unplanned school batch), and **pre-warm** multi-replica fleets ahead of scheduled district onboarding windows (`24.1s` for 40 courses) or sustained multi-school backlogs (`200+` courses).

---

## Reproduce Every Audit and Benchmark Yourself

Every script and test referenced above runs on Python 3.11+ with zero GPU required and is verified in GitHub Actions CI:

```bash
# 1. Closed-world MINEDUC decree verification, paired McNemar/Wilson gates, uncapped 7K thinking & PII audits
git clone https://github.com/lyncar98/hybrid-moe-posttraining.git
cd hybrid-moe-posttraining
python scripts/eval_gate.py --profile v3-nvfp4
python scripts/mix_audit.py --profile v3-production
pytest -q

# 2. Blackwell vLLM serving benchmark harness (n>=100 p99 guard, comparability audit, $/task & shared-queue fleet model)
git clone https://github.com/lyncar98/vllm-scale-to-zero-gateway.git
cd vllm-scale-to-zero-gateway
python scripts/benchmark_vllm_serving.py --reference-report
pytest -q gateway/tests/test_benchmark_vllm_serving.py
```

And if you have a single 32 GiB Blackwell GPU (`g7.2xlarge`), you can serve [`ChatLPO/qwen36-chile-sft-v3-nvfp4`](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4) directly with `vLLM >= 0.34.0` — where it cites real Chilean curriculum law, calls strict MCP tools at `100%`, delivers a verified teacher workflow for **`$0.011`**, and stops talking when it's done.
