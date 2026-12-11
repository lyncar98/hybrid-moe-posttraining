# Last Time Our 35B Fine-Tune Forgot How to Stop Talking. Now It Stops on a Dime, Refuses Fake Laws, and Runs in 4-Bit on One $2.52/hr Blackwell GPU.

*Part 5 of building self-hosted domain LLMs in production — including five places where our own first-pass benchmarks lied to us, and the open-source guards we wrote to fix them.*

---

If you read our last post — [*"We fine-tuned a 35B model and it forgot how to stop talking"*](https://medium.com/@lyndon.carlson/we-fine-tuned-a-35b-model-and-it-forgot-how-to-stop-talking-990a0e2edcc4) (Part 4 of our [AWS Custom-Model Inference & Post-Training series](https://medium.com/@lyndon.carlson/plan-my-whole-year-the-request-that-made-us-build-our-own-model-18d82c57751a)) — you remember the humiliation.

We had taken a 35-billion-parameter Mixture-of-Experts model, poured 50,000 rows of raw markdown and un-templated text into QLoRA, slapped naive DPO on top, and proudly deployed a model that **forgot what `<|im_end|>` meant**. Ask it for a Chilean 7th-grade math rubric and it would write the rubric, invent three extra units, spiral into an existential monologue about formative assessment, and slam head-first into `max_tokens`.

Even worse: when we tried to evaluate our next iteration (`qwen36-chile-sft-v3`, built on `Qwen/Qwen3.6-35B-A3B`) and compress its **71.93 GB BF16** weights down to **21.81 GiB (`W4A16_NVFP4` + `FP8`)** on a single **$2.52/hr AWS `g7.2xlarge`** (NVIDIA RTX PRO 4500 Blackwell, 32 GiB GDDR7), our *own* first-pass evaluation report almost fooled us a second time — in the opposite direction.

On paper, our legacy additive keyword grader said Base `Qwen3.6-35B-A3B` scored **93.90%** on our 47 matched domain items and our fine-tune scored **94.72%**. If you stopped reading there, you would rightfully ask: *why did you spend 12 hours fine-tuning a 35B MoE model for +0.82 percentage points?*

Then we opened the raw transcripts. Base `Qwen3.6-35B-A3B` had scored **96.0%** on Chilean statutory grounding **while inventing fake laws out of thin air** (*"Decreto Supremo N° 418/2012"*, *"Decreto Supremo N° 462/2022"*), falsely claiming that official 8th-grade Biology objective `CN08 OA 02` did not exist, and **cutting off mid-sentence on 50.0% of all responses**. Our keyword rubric had rewarded it for spraying the words *"Decreto"* and *"Bases Curriculares"* before running out of tokens.

Fixing the model wasn't enough. We had to fix how we grade domain models, how we report small-$n$ quantization and latency statistics, how we separate `<think>` budget starvation from reasoning quality, and how we model scale-from-zero cold boots.

All of the code, tests, and raw JSON traces live in two focused open-source repositories and a public Hugging Face checkpoint:
- **Post-training, quantization & statistical release gates:** [`lyncar98/hybrid-moe-posttraining`](https://github.com/lyncar98/hybrid-moe-posttraining)
- **Self-hosted EKS inference gateway, Karpenter scale-to-zero & vLLM benchmarks:** [`lyncar98/vllm-scale-to-zero-gateway`](https://github.com/lyncar98/vllm-scale-to-zero-gateway)
- **Public weights & raw eval artifacts (`apache-2.0`):** [`ChatLPO/qwen36-chile-sft-v3-nvfp4`](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4)

Here is what actually changed, what the numbers genuinely support, and where naive benchmarks fall apart.

---

## 1. Where the Fine-Tune Actually Wins (and Why Keyword Graders Lie)

When you fine-tune a strong frontier base model like `Qwen/Qwen3.6-35B-A3B` (40 layers: **30 GatedDeltaNet linear-attention layers + 10 full softmax GQA layers**, 256 routed experts with top-8 active, ~3.0B active parameters per token) for a statutory domain like Chile's national MINEDUC curriculum, the base model already speaks fluent pedagogical Spanish. It already knows what *Objetivos de Aprendizaje (OA)* and *Decreto 924* look like at a surface lexical level.

So if your evaluation grader awards additive points whenever expected domain keywords appear anywhere in the output, **the base model hits the ceiling while failing catastrophically as a product**:

1. **Runaway generation (`50.0%` EOS failure):** On our 52-item bounded-budget promotion suite, Base `Qwen3.6-35B-A3B` failed to emit `<|im_end|>` on **26 out of 52 items (`50.0%`)**, truncating mid-sentence on **100%** of golden OA citations, spiral progressions, authority-isolation prompts, and unit plans.
2. **Plausible statutory fabrication:** When asked for the governing decree of Chilean curriculum progressions, Base confidently cited **`Decreto Supremo N° 418/2012`** and **`Decreto Supremo N° 462/2022`** — statutes that do not exist in Chilean education law — and scored **96.0%** under additive keyword matching.
3. **Programmatic constraint & wire-schema failures:** On multi-OA unit planning with JEC pedagogical hour budgets (`chile_unit_plan_verifier`), Base scored **54.16%** (`0%` clean EOS).

To make the release gate measure what the fine-tune actually adds, we replaced additive keyword credit with **closed-world statutory verification + clean-EOS delivery gating** in [`scripts/eval_gate.py`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/scripts/eval_gate.py) (`CANONICAL_CHILE_MINEDUC_DECREES`, `audit_decree_citations`, and `grade_grounded_response`):

- Every `<number>/<year>` decree citation matching `Decreto ... N° X/YYYY` or `DS X/YYYY` is parsed and checked against the closed-world MINEDUC statutory registry (`DS 439/2012`, `DS 614/2013`, `DS 193/2019`, `DS 67/2018`, `DS 83/2015`, `DS 924/1983`, `DS 257/2009`, etc.). Any fabricated statute immediately zeroes the item score (`penalties: ["fabricated_decree:418/2012"]`).
- Any response that truncates before `<|im_end|>` (`eos_clean=False`) receives `0.0` delivery credit (`penalties: ["truncated_before_eos"]`), regardless of how many keywords appeared before cutoff.

Once you stop rewarding truncated essays and invented laws, the illusion of a "93.9% vs 94.7% tie" disappears — and the **four real engineering gains** of `classmind-sft-mixture-v3` stand out starkly:

| Primary Capability | Base `Qwen3.6-35B-A3B` (BF16) | `qwen36-chile-sft-v3-nvfp4` (21.8 GiB) | Gain / Statistical Signal |
| :--- | :---: | :---: | :--- |
| **1. Bounded-Budget Clean EOS (`n=52` paired)** | `26 / 52` (`50.0%`) | **`52 / 52` (`100.0%`)** | **`+50.0 pp`** (exact McNemar $p = 2.98 \times 10^{-8}$) |
| **2. Closed-World Decree & EOS-Gated Delivery (`n=47`)** | `21 / 47` (`44.7%` pass / `47.54%` mean) | **`43 / 47` (`91.5%` pass / `94.34%` mean)** | **`+46.8 pp`** (exact McNemar $p = 4.77 \times 10^{-7}$; `0` fake decrees) |
| **3. Multi-OA Unit-Plan Verifier (`chile_unit_plan_verifier` / `golden:40`)** | `54.16%` (`0.0%` EOS) | **`93.75%`** builtin / **`76.04%`** held-out (`100%` OA order & EOS)* | Eliminates wrong-grade OA leaks & mid-plan truncation |
| **4. Live Strict MCP Tool Calling (`vLLM qwen3_coder`, `n=43`)** | *(untrained on Athena MCP wire restraint)* | **`43 / 43` (`100.0%`)** (`40/40` held-out + `3/3` builtin) | Wilson 95% CI `[91.8%, 100.0%]` (`additionalProperties: false`) |
| **Held-Out Zero-Leakage MINEDUC Golden Eval v2 (`n=310`)** | `71.29%` strict pass | **`90.97%` strict pass / `95.62%` mean** | **`99.03%` clean EOS** (`307/310`), **`0` cross-regime leaks** |

*\*Honest failure audit on `golden:unit_plan_constraints` (`n=40` held-out):* All `40/40` plans sequenced 100% of required OAs in prerequisite order with `100%` clean EOS and `0` cross-grade leaks. However, on `24/40` items the model placed the exact pedagogical hour budget in the Markdown title (`### Planificación... (4 horas pedagógicas)`) rather than a `Total: 4 horas pedagógicas` footer line, which our strict footer regex scored as `0.75` (below the `0.85` binary pass threshold). Stage 2 RPO-DPO (`recipes/dpo_nll_anchor.yaml`) targets this exact formatting convention.

---

## 2. How the 9,239-Row Mixture Was Built — and How Contamination & PII Were Actually Audited

In our earlier failed run, 61% of training rows bypassed `apply_chat_template`, teaching the model that assistant turns never end. In **`classmind-sft-mixture-v3`** (`9,239` train rows + `500` stratified validation rows, `16.89M` supervised tokens, `assistant_only_loss=True`, `enable_thinking=False`), `100%` of rows are pre-rendered ChatML or wire-schema `tool_calls` terminating cleanly on `<|im_end|>`.

Just stating *"0% contamination and 0% PII"* in a model card is meaningless unless readers can inspect the exact checks and their blind spots. We codified both audits into [`scripts/mix_audit.py`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/scripts/mix_audit.py):

1. **Pre-synthesis structural holdout + 13-gram overlap scan (`scan_jsonl_contamination`):**
   - Before generating a single SFT prompt, **32 complete Grade × Subject offerings and 269 Objectives of Learning (OAs)** were partitioned out of the curriculum graph (`zero_grade_x_family_leakage: true`) to build the 310-item Held-Out Golden Suite.
   - All `9,239` SFT rows were then scanned against the evaluation suites using normalized exact-prompt matching and **13-gram sliding-window overlap** (`--train-jsonl` / `--eval-jsonl` in `mix_audit.py`), returning **`0` overlapping rows (`0.0%`)**.
2. **Modulo-11 Chilean RUT, Email & Phone PII Scanner + Prefix Probes (`is_valid_chilean_rut`, `scan_pii_patterns`):**
   - Source provenance is public statutory text (`CC-BY-4.0` MINEDUC curriculum instruments + `925` `ultrachat_200k` replay rows — zero school or student logs).
   - Every row and `22` verbatim memorization prefix probes were scanned via `--pii-jsonl` in `mix_audit.py` for RFC-5322 emails, Chilean mobile numbers (`+56 9 XXXX XXXX`), and **Chilean RUT/RUN national IDs validated by their official Modulo-11 check digit** (which catches real IDs like `12.345.678-5` while avoiding false alarms on curriculum year ranges like `2023-2025`), yielding **`0` hits**.
   - *Scope boundary:* Pattern + Modulo-11 scanning deterministically catches structured Chilean identifiers, not unstructured free-text names — which is why excluding user telemetry at intake remains the primary control.

---

## 3. Compressing 71.9 GB → 21.8 GiB (`ModelOpt NVFP4`) Without Overclaiming Small-$n$ Statistics

A 71.93 GB BF16 checkpoint requires multi-GPU tensor parallelism or an `$8–$16/hr` datacenter GPU. Following an AWS specialist recipe for **NVIDIA RTX PRO 4500 Blackwell (`g7.2xlarge`, 32 GiB GDDR7, SM120, `$2.52/hr` On-Demand)**, we merged all 240 `experts4bit` QLoRA adapter tensors into exact BF16 (`0.0` merge rounding error; `0.999996` cosine similarity) and ran **NVIDIA ModelOpt `0.49.0`** (`scripts/quantize_nvfp4_modelopt.py`):

- **`W4A16_NVFP4` (`161` module groups):** Routed MoE experts, shared experts, and `lm_head` in 4-bit FP4 E2M1 weights (`group_size=16`, dynamic FP8 E4M3 scales, BF16 activations via vLLM's SM120 **Marlin** kernel).
- **`FP8` E4M3 (`130` module groups) + `FP8` KV Cache:** All 10 full-softmax `self_attn` stacks and 30 GatedDeltaNet `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` stacks.
- **`BF16` Sensitivity Guard:** MoE router gates (`mlp.gate`, `mlp.shared_expert_gate`), GatedDeltaNet recurrent decay/beta projections & `conv1d`, and norms remain unquantized in BF16.

The checkpoint shrank **`3.07×` (`71.93 GB` → `21.81 GiB`)**, leaving **`5.87 GiB` (`187,785` tokens)** of FP8 KV + GatedDeltaNet state headroom on a single 32 GiB GPU.

### Being Honest About Sample Sizes & Statistical Power

When we compared Merged BF16 (`94.72%`) against ModelOpt NVFP4 (`94.34%`) on our 47 matched items, our initial writeup made three classic small-$n$ statistical mistakes that we built explicit code guards in `eval_gate.py` and `benchmark_vllm_serving.py` to prevent:

1. **`-0.38 pp` on `n=47` is discretization noise, not proof of sub-point equivalence (`audit_quantization_parity`):**
   On 47 items, flipping a **single binary item shifts the score by `1/47 = 2.13 percentage points`**. Seeing `-0.38 pp` overall — or seeing NVFP4 *beat* BF16 by `+4.0 pp` (`93.3%` vs `89.3%`) on a 5-item sub-suite — is well inside single-item step resolution. And a 47-item domain suite is **not like-for-like** with NVIDIA's multi-thousand-item `-0.2 pp` MMLU-Pro benchmark. What `n=47` (backed by `95.62%` across the `n=310` held-out golden suite) genuinely proves is **non-inferiority against coarse quantization collapse (`>5–10 pp`)**. `audit_quantization_parity(-0.0038, n=47)` now explicitly labels this `coarse_smoke_non_inferiority` (`single_item_step: 0.0213`).
2. **`4–6` items per canonical ML test is a smoke probe, not "zero general-capability regression":**
   Our NVFP4 checkpoint scored `6/6` on GSM8K, `6/6` on MMLU-Pro, `4/4` on GPQA Diamond, `5/5` on IFEval, `4/4` on Strict JSON, `6/6` on AdvGuard, and `3/4` (`75%`) on HumanEval (`28/29` = `96.6%`). That rules out catastrophic forgetting, **not** subtle capability drift: a `4/4` (`100%`) result has a Wilson 95% confidence interval of **`[51.0%, 100.0%]`**, and our power table (`eval_gate.py`) shows detecting a `5 pp` shift at 80% power requires **`307–621` paired items**. In `V3_NVFP4_SUITES`, `canonical_ml_and_json_smoke_v3` is now typed as `role="diagnostic"` (`directional_signal_underpowered`) so small-$n$ probes can never silently certify zero regression.
3. **Never report `p99` over `n=1` or `n=8` requests (`summarize_latencies`):**
   Computing a "99th percentile" latency over 1 or 8 requests just echoes the single sample or maximum. In [`scripts/benchmark_vllm_serving.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/benchmark_vllm_serving.py), `summarize_latencies()` enforces `MIN_SAMPLES_FOR_P99 = 100`, returning `p99: None` and reporting **`p50` (median) and `max`** whenever $n < 100$.

---

## 4. Disentangling `<think>` Mode: Budget Starvation vs. the Unconfounded `4.35×` Tax

`Qwen3.6-35B-A3B` ships with hybrid `<think>...</think>` reasoning enabled by default unless you pass `chat_template_kwargs: {"enable_thinking": false}`. We ran 16 paired tasks (32 live calls: 12 structured curriculum/JSON prompts + 4 GSM8K math problems) under our production **`max_tokens = 2048`** cap:

| Metric (`n=16` pairs, `max_tokens=2048`) | `enable_thinking: false` | `enable_thinking: true` | Operational Reality (`audit_thinking_ablation`) |
| :--- | :---: | :---: | :--- |
| **Completion Tokens** | **`3,461` tok** | `16,982` tok | **`4.91×` token inflation** *(unconfounded)* |
| **Wall Time & GPU Cost (`$2.52/hr`)** | **`6.69s` (`$0.0047`)** | `29.12s` (`$0.0204`) | **`4.35×` latency & cost multiplier** *(unconfounded)* |
| **Clean EOS Completion Rate** | **`100.0%` (`16/16`)** | `75.0%` (`12/16`) | `4/16` truncated mid-`<think>` at 2,048 tokens |
| **Measured Bounded-Budget Score** | **`94.84%`** | `75.78%` | **`-19.06 pp`** *(confounded by 2K budget exhaustion!)* |

Look closely at why thinking-on scored `50%` on GSM8K (`2/4`): on two multi-step problems, the model spent all `2,048` tokens inside `<think>` before ever emitting `#### <answer>`.

That `-19.06 pp` drop **does not show that chain-of-thought hurts intrinsic reasoning quality** — at an unconstrained `8,192`-token budget, those math chains likely finish cleanly. What it *does* prove is that **`<think>` does not fit inside a 2K production output budget**, and even when it finishes, it burns **`4.91×` more tokens and `4.35×` more wall time and GPU dollars** on deterministic statutory tasks that already score `94.8%` without thinking. We added `audit_thinking_ablation()` to `eval_gate.py` specifically to separate `quality_verdict: "confounded_by_max_tokens_budget"` from the unconfounded `4.35×` latency/cost multiplier.

---

## 5. Blackwell `g7.2xlarge` Serving Benchmarks — Without Misattributing Gaps

We ran an uncached hardware concurrency sweep on `athena-prod` (`g7.2xlarge`, `vllm/vllm-openai:v0.34.0`, `--quantization modelopt_fp4 --moe-backend marlin --kv-cache-dtype fp8 --block-size 128`, FlashInfer TRT-LLM XQA attention, UUID-salted prompts forcing `0.0%` prefix cache hits):

| Concurrency (`n`) | Avg In / Out Tok | Output Tok/s (`W4A16_NVFP4`) | AWS Ref (`nvidia/NVFP4` `W4A4`) | $/1M Out Tok (`$2.52/hr`) | TTFT `p50 / max` | ITL `p50 / max` | E2E `p50 / max` | Peak KV % | Preemptions |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`c = 1`** (`n=1`) | `2,575 / 2,500` | **`190.5`** | `191.0` | `$3.675` | `0.15s / 0.15s` | `5.19 / 5.19 ms` | `13.12s / 13.12s` | `2.0%` | `0` |
| **`c = 8`** (`n=8`) | `2,578 / 2,500` | **`700.6`** | `700.5` | `$0.999` | `0.84s / 1.10s` | `11.08 / 11.30 ms` | `28.54s / 28.54s` | `16.2%` | `0` |
| **`c = 32`** (`n=32`) | `2,579 / 2,500` | **`1,300.5`** | `1,336.2` | **`$0.538`** | `2.50s / 4.34s` | `23.59 / 24.39 ms` | `61.45s / 61.50s` | `64.6%` | `0` |
| **`c = 64`** (`n=64`)* | `2,579 / 1,250`* | **`1,240.8`** (`3,800.9` tot/s) | *(2,500-out plateau)* | `$0.564` | `18.44s / 36.58s` | `25.12 / 25.51 ms` | `50.24s / 64.44s` | `54.9%` | `0` |

Two places where a sloppy benchmark writeup misattributes causality — now guarded automatically by `audit_baseline_comparability()` in [`scripts/benchmark_vllm_serving.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/benchmark_vllm_serving.py):

1. **Why `c=32` is `1,300.5 tok/s` vs AWS's `1,336.2 tok/s` (`-2.7%`):** We originally blamed that `2.7%` gap solely on leaving `--enable-prefix-caching` enabled during the sweep. That was incomplete: AWS's reference ran **`nvidia/Qwen3.6-35B-A3B-NVFP4` (`W4A4` FP4 activations)** with prefix caching off, whereas our checkpoint is **ModelOpt `W4A16_NVFP4` + `FP8` attention** (Marlin weight-only FP4→BF16 dequantization) with prefix caching on. Because *both* the quantization kernel path and prefix-cache hashing differ, `audit_baseline_comparability()` flags both confounders rather than attributing `-2.7%` to a single flag.
2. **Why `c=64` (`1,250` output tokens) cannot be divided by `c=32` (`2,500` output tokens) as "92.9% parity":** Halving `max_tokens` to `1,250` at `c=64` doubles the prefill-to-decode ratio from `1.03:1` to `2.06:1` (`3,800.9` total tok/s!). Comparing decode `tok/s` across mismatched output lengths is apples-to-oranges (`audit_baseline_comparability` suppresses `output_tok_s_ratio_pct: None` whenever output length drifts `>5%`). What `c=64` legitimately proves is **clean FCFS admission control past `--max-num-seqs 32`** (`51` queued requests, **`0` KV preemptions**, **`0` errors**).

---

## 6. The `512`-Token Hybrid GatedDeltaNet Prefix Rule — and the Real Math of Cold-Boot Scaling

For real Chilean curriculum generation — **1 annual 36-week outline followed by 6 unit plans** sharing `[system + normative_context + annual_outline]` — we discovered a critical hybrid-architecture quirk in vLLM `0.34.0`:

Because 30 of `Qwen3.6-35B-A3B`'s 40 layers are **GatedDeltaNet** recurrent linear-attention layers, vLLM cannot resume prefill from arbitrary 128-token KV blocks without a saved recurrent state tensor \(S_t\). To bound recurrent state memory, vLLM snapshots GatedDeltaNet prefix checkpoints on **`512`-token boundaries** (`4 × block_size=128`):
- Prompts with a `< 512`-token shared system prompt got **`0.0%` prefix cache hits** (`54,870` token queries → `0` hits across our 310-item eval!).
- Once we crossed `2,048` tokens (`4 × 512`) and let **Unit 1 prefill ~400 ms ahead of Units 2..6** (committing the newly generated `assistant_outline` across the GDN snapshot boundary), prefix cache hits jumped to **`87.6%` (`2,176 / 2,483` tokens)** and unit TTFT plunged **`8.4×` from `835 ms` → `99 ms`**.

### Fixing the Fleet Scaling Math: Warm Replicas vs. the `193s` Cold Boot

On 1 warm `g7.2xlarge`, a single 7-call teacher request finishes in **`14.65s` (`$0.0103`)**, and a pipelined 4-course batch (`28` calls at `c=24`) finishes in **`28.86s`** (`7.22s` and **`$0.0051` per 36-week course**).

In our first draft, we divided `40 courses × 7.22s` linearly by `16 replicas` and claimed *"18 seconds for a whole school on 16 GPUs."* **That math was wrong in three independent ways**, all of which we modeled in `estimate_fleet_batch_wall_time()` ([`scripts/benchmark_vllm_serving.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/benchmark_vllm_serving.py)):

1. **Discrete wave ceiling & serial critical path:** 40 courses across 16 pods assigns `ceil(40 / 16) = 3` courses to the busiest pod, and no single course can finish faster than its serial 2-stage critical path (`14.65s`: Call 1 outline must finish before Units 1..6 fan out). With course-sticky prefix routing, 3 pipelined courses on the busiest warm pod take **`24.1s`** (and `27.7s` if round-robin routing scatters intra-course prefix caches).
2. **The `193.0s` vLLM pod cold-boot tax:** Even on an *already running* EC2 GPU node, booting a fresh vLLM Blackwell pod takes **`193.0 seconds`**:
   - `25.0s` S3 → local NVMe RAID0 sync (`21.81 GiB` at `~872 MiB/s`)
   - `8.2s` safetensors shard load into GDDR7
   - `159.8s` Torch Inductor / Marlin / FlashInfer compilation + capturing 51 CUDA graphs
3. **Karpenter scale-from-zero EC2 provisioning (`+ ~90s`):** Provisioning new `g7.2xlarge` instances adds another `~90s` before the pod initContainer even starts (`~283s` total cold startup).

Look at what `estimate_fleet_batch_wall_time(courses=40, replicas=R, baseline_warm_replicas=1)` reveals for a 40-course Chilean school onboarding job:

| Fleet Topology (`40` Courses = `280` Chained Calls) | Max Courses / Pod | **Already-Warm Fleet** | **Cold Pod Boot on Warm EC2 (`+193s`)** | **Karpenter Scale-From-Zero (`+283s`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`1× g7.2xlarge` (Always-On Baseline Pod)** | `40` (`10` waves) | **`288.6s` (`4.81 min`)** | **`288.6s`** *(already warm!)* | **`288.6s`** *(already warm!)* |
| **`4× g7.2xlarge`** | `10` | `77.1s` (`1.29 min`) | `270.1s` (`4.50 min`) | `360.1s` (`6.00 min` — *slower!*) |
| **`8× g7.2xlarge`** | `5` | `43.5s` (`0.73 min`) | `236.5s` (`3.94 min`) | `326.5s` (`5.44 min` — *slower!*) |
| **`16× g7.2xlarge`** | `3` | **`24.1s` (`0.40 min`)** | `217.1s` (`3.62 min`) | **`307.1s` (`5.12 min` — *18.5s slower than 1 pod!*)** |

That table changed our autoscaling policy immediately: **for a single 40-course school onboarding batch, reactive Karpenter scale-out from 1 → 16 GPUs (`307.1s`) is actually *slower* end-to-end than letting the single already-warm `$2.52/hr` pod chew through all 40 courses in `288.6s` for `$0.20`!** Multi-replica horizontal scale-out only wins when pre-warmed ahead of scheduled district onboarding windows or sustained multi-school waves (`200+` courses).

---

## Reproduce Every Audit and Benchmark Yourself

Everything referenced above is open-source, dependency-light, and tested in CI:

```bash
# 1. Closed-world MINEDUC decree verification, paired McNemar/Wilson gates & thinking-budget audit
git clone https://github.com/lyncar98/hybrid-moe-posttraining.git
cd hybrid-moe-posttraining
python scripts/eval_gate.py --profile v3-nvfp4
python scripts/mix_audit.py --profile v3-chile
pytest -q

# 2. Blackwell vLLM serving benchmark harness (n>=100 p99 guard, comparability audit & cold-boot fleet model)
git clone https://github.com/lyncar98/vllm-scale-to-zero-gateway.git
cd vllm-scale-to-zero-gateway
pytest -q gateway/tests/test_benchmark_vllm_serving.py
```

And if you have a single 32 GiB Blackwell GPU (`g7.2xlarge`), you can serve [`ChatLPO/qwen36-chile-sft-v3-nvfp4`](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4) directly with `vLLM >= 0.34.0` — where it now speaks Chilean curriculum law accurately, calls strict MCP tools at `100%`, and **always** remembers how to stop talking.
