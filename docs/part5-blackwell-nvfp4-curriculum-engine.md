# It Stops Talking Now: Fixing a 35B Fine-Tune, and Five Ways Our Benchmarks Lied

*Compressing a Chilean curriculum MoE to 4-bit on one $2.52/hr Blackwell GPU — and the five benchmark blind spots we had to fix before trusting our own numbers.*

---

If you read [Part 4 of this series](https://medium.com/@lyndon.carlson/we-fine-tuned-a-35b-model-and-it-forgot-how-to-stop-talking-990a0e2edcc4) ([*"We fine-tuned a 35B model and it forgot how to stop talking"*](https://medium.com/@lyndon.carlson/we-fine-tuned-a-35b-model-and-it-forgot-how-to-stop-talking-990a0e2edcc4)), you remember how our first 35-billion-parameter QLoRA proof-of-concept failed.

We had fed `Qwen/Qwen3.6-35B-A3B` **55,000 rows that completely bypassed `apply_chat_template`** (`50,000` raw `LatamGPT` Spanish paragraphs plus `5,000` raw Markdown `TravelPlanner` rows repeated up to `111×`, `0%` ChatML). That checkpoint (`ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora`) passed offline BF16 merge parity (`0.0` rounding error) and dynamic FP8 quantization (`0.999021` cosine similarity) — and was immediately **blocked at our post-merge smoke gate before ever serving user traffic**, because it failed to emit `<|im_end|>` on **3 of 4 deterministic prompts (`25.0%` clean EOS)**. While designing the recovery plan, we also caught a `3.4×` chosen-vs-rejected length gap waiting in naive DPO preference pairs before we ever ran Stage 2.

Fixing the training data solved the runaway generation. Replacing `55,000` untemplated raw paragraphs (`1.6532` full-sequence training loss) with **`9,239` 100%-ChatML governed rows** (`classmind-sft-mixture-v3`, `assistant_only_loss=True`, `enable_thinking=False`) converged to **`0.1194`** supervised assistant-turn loss — though because the two runs differ in both corpus structure and assistant-only token masking, that drop reflects higher predictability on structured ChatML turns rather than a like-for-like cross-corpus benchmark, so held-out behavioral gates have to carry the proof. Compressing the merged **71.93 GB BF16** model to **21.81 GiB (`W4A16_NVFP4` + `FP8`)** then put it on a single **$2.52/hr AWS `g7.2xlarge`** (NVIDIA RTX PRO 4500 Blackwell, 32 GiB GDDR7).

Then our *own* first-pass evaluation and serving reports tried to fool us five more times.

Our legacy keyword grader claimed untuned Base `Qwen3.6-35B-A3B` already scored **93.90%** vs. our fine-tune's **94.72%**. Our quantization summary treated a 47-item check and 35 canonical smoke probes like high-power equivalence proofs. Our `2,048`-token `<think>` ablation reported right-censored lower bounds as if they were unconfounded multipliers — and tempted us to over-interpret a sub-item `-5.78 pp` swing on `n = 16`. Our `c=32` and `c=64` serving notes muddled kernel and output-length confounders. And our unit-economics math both assumed the already-warm GPU sat idle during cold scale-out *and* divided a 7-call workflow's GPU cost by a single-call pass rate.

All of the data-hygiene auditors, statistical release gates, live Blackwell traces, and serving models are open-source and public:
- **Post-training, quantization & statistical release gates:** [`lyncar98/hybrid-moe-posttraining`](https://github.com/lyncar98/hybrid-moe-posttraining)
- **Self-hosted EKS inference gateway, Karpenter scale-to-zero & vLLM benchmarks:** [`lyncar98/vllm-scale-to-zero-gateway`](https://github.com/lyncar98/vllm-scale-to-zero-gateway)
- **Public weights & raw evaluation JSONs (`apache-2.0`):** [`ChatLPO/qwen36-chile-sft-v3-nvfp4`](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4)

Here is how the model was built, how it performs on a single Blackwell GPU at **`$0.0146` (`~$0.015`) per successful 7-call teacher workflow** (`$0.0073` batched), and the **five benchmark blind spots** we codified into open-source guards so we never fall for them again.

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

![Table 1 — Closed-World Statutory & EOS-Gated Delivery: Base BF16 vs. SFT v3 NVFP4](./figures/table1-closed-world-delivery-gains.png)

- **Bounded-budget clean EOS (`n = 52` paired):** `26 / 52` (`50.0%`) on Base BF16 vs. **`52 / 52` (`100.0%`)** on SFT v3 NVFP4 (**`+50.0 pp`**, exact McNemar `p = 2.98 × 10⁻⁸`).
- **Closed-world decree & EOS-gated delivery (`n = 47`):** `21 / 47` (`44.7%` pass / `47.54%` mean) on Base vs. **`43 / 47` (`91.5%` pass / `94.34%` mean)** on SFT v3 NVFP4 (**`+46.8 pp`**, exact McNemar `p = 4.77 × 10⁻⁷`, `0` fabricated decrees).
- **Multi-OA unit-plan verifier (`builtin: 2` / `golden: 40`):** `54.16%` (`0.0%` EOS) on Base vs. **`93.75%`** builtin and **`76.25%`** held-out (`100%` EOS, `0` cross-grade OA leaks, `37 / 40 = 92.5%` complete OA recall)¹.
- **Live strict MCP tool calling (`vLLM qwen3_coder`, `n = 43`):** **`43 / 43` (`100.0%`)** (`40 / 40` held-out + `3 / 3` builtin, Wilson 95% CI `[91.8%, 100.0%]`, `additionalProperties: false`).
- **Held-out zero-leakage MINEDUC Golden Eval v2 (`n = 310`):** `71.29%` strict pass on Base vs. **`90.97%` strict pass / `95.62%` mean** (`307 / 310 = 99.03%` clean EOS, `0` cross-regime leaks).

*¹ In the standalone 40-item unit-plan audit (`16×1.00 + 12×0.75 + 10×0.50 + 2×0.25 = 30.50 / 40 = 76.25%` mean, `40.0%` binary pass at `>= 0.85`; `76.04%` in the 310-item sweep — per-item JSON in [`evals/followup-uncapped-thinking-and-unit40-audit.json`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/evals/followup-uncapped-thinking-and-unit40-audit.json)), all `40 / 40` plans terminated cleanly on `<|im_end|>` with `0` cross-grade leaks and `37 / 40` (`92.5%`) cited every required OA. Twenty-one of the 24 sub-`1.0` items lost credit solely because they placed pedagogical hours in the markdown heading rather than a regex-summed body line (`3/4 = 0.75` on 3-OA prompts; `1/2 = 0.50` on 1-OA prompts).*

---

## Blind Spot #2: Overclaiming Small-n Quantization Parity, 35-Item Smoke Probes, and n < 100 p99s

To fit `Qwen3.6-35B-A3B` onto a single 32 GiB Blackwell GPU, we adapted the ModelOpt + vLLM recipe from AWS's public [`aws-samples/sample-eks-inference-benchmarking-tool`](https://github.com/aws-samples/sample-eks-inference-benchmarking-tool). After merging all 240 `experts4bit` QLoRA adapter tensors into exact BF16 (`0.0` merge rounding error), we ran **NVIDIA ModelOpt `0.49.0`** ([`scripts/quantize_nvfp4_modelopt.py`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/scripts/quantize_nvfp4_modelopt.py)):
- **`W4A16_NVFP4` (`161` module groups):** Routed MoE experts, shared experts, and `lm_head` in 4-bit FP4 E2M1 (`group_size=16`, dynamic FP8 E4M3 block scales, BF16 activations via vLLM's SM120 **Marlin** kernel).
- **`FP8` E4M3 (`130` module groups) + `FP8` KV Cache:** All 10 softmax `self_attn` stacks and 30 GatedDeltaNet `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` stacks.
- **`BF16` Sensitivity Guard:** MoE routers (`mlp.gate`, `mlp.shared_expert_gate`), GatedDeltaNet recurrent `in_proj_a/b` + `conv1d`, embeddings, and norms remain in BF16.

That shrank the model **`3.07×` (`71.93 GB` → `21.81 GiB`)**, leaving **`5.87 GiB` (`187,785` physical FP8 KV tokens)** on a single 32 GiB `g7.2xlarge`. *(Reconciling [Part 3's provisional `49,152`-token sizing](https://medium.com/@lyndon.carlson/the-agent-is-the-workload-sizing-qwen3-6-for-real-agent-tasks-93b70093c886): while `187,785` KV tokens easily fits `48K–128K` single-call contexts, in production we serve `--max-model-len 8192` because our 7-call annual curriculum fan-out keeps every call under `8K` tokens — trading monolithic long context for `c=32` batch throughput and `87.6%` prefix caching.)*

Auditing our own statistical claims exposed three small-n traps, now blocked in code:

1. **`-0.38 pp` (`94.72%` BF16 → `94.34%` NVFP4) on `n = 47` is coarse non-inferiority, not sub-point equivalence:** On 47 items, flipping one binary item moves the score by **`1 / 47 = 2.13 pp`** — so `-0.38 pp` (or NVFP4 edging BF16 by `+4.0 pp` on a 5-item sub-suite) sits inside single-item discretization noise and is not comparable to multi-thousand-item MMLU-Pro tables. Backed by `95.62%` on the 310-item held-out suite, `n = 47` rules out **coarse quantization collapse (`>5–10 pp`)**. Both `audit_quantization_parity(-0.0038, n=47)` in `eval_gate.py` and our [Hugging Face Model Card](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4) now label this `coarse_smoke_non_inferiority`.
2. **Our `34 / 35` (`97.1%`) canonical ML check is an anti-collapse smoke probe, not "zero regression":** Across GSM8K (`6/6`), MMLU-Pro (`6/6`), GPQA Diamond (`4/4`), IFEval (`5/5`), Strict JSON (`4/4`), AdvGuard (`6/6`), and HumanEval Python (`3/4`), the model passed **`34 / 35` (`97.1%`, Wilson 95% CI `[85.5%, 99.5%]`)**. That catches catastrophic forgetting, not subtle drift: a `4/4` sub-test carries a **`[51.0%, 100.0%]`** Wilson 95% CI, whereas detecting a `5 pp` shift at 80% power requires `307–621` paired items. `canonical_ml_and_json_smoke_v3` is therefore typed as `role="diagnostic"` (`directional_signal_underpowered`).
3. **No `p99` below `n = 100` (`summarize_latencies`):** Reporting a "p99 latency" over `n = 1`, `8`, or `32` requests just echoes the sample maximum. `summarize_latencies()` in [`scripts/benchmark_vllm_serving.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/benchmark_vllm_serving.py) enforces `MIN_SAMPLES_FOR_P99 = 100`, returning `p99: None` and reporting **`p50` (median) and `max`** whenever `n < 100`.

---

## Blind Spot #3: Right-Censored `<think>` Multipliers at 2K Tokens — and Applying Small-n Discipline at 7K

`Qwen3.6-35B-A3B` enables `<think>...</think>` reasoning by default unless callers send `chat_template_kwargs: {"enable_thinking": false}`. We first tested 16 paired items (12 structured curriculum/JSON prompts + 4 GSM8K math problems) at our production **`max_tokens = 2,048`** cap — and then **re-ran the exact same 16 items uncapped (`max_tokens = 7,000` inside our `8,192` window; `0` truncations)** on the live `g7.2xlarge` Blackwell pod ([`evals/followup-uncapped-thinking-and-unit40-audit.json`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/evals/followup-uncapped-thinking-and-unit40-audit.json)):

![Table 2 — Thinking Mode Ablation on g7.2xlarge: Right-Censored 2K Cap vs. Uncapped 7K Budget](./figures/table2-thinking-2k-vs-7k-ablation.png)

- **At `max_tokens = 2,048` (right-censored):** `enable_thinking: true` hit the 2,048-token ceiling on `4 / 16` items (`75.0%` clean EOS, GSM8K `2 / 4`), emitting `16,982` vs. `3,461` tokens (**`>= 4.91×` token lower bound**) in `29.12s` vs. `6.69s` (**`>= 4.35×` latency/cost lower bound**) and scoring `75.78%` vs. `94.84%` (`-19.06 pp` confounded by mid-thought truncation).
- **At `max_tokens = 7,000` (uncapped, `0` truncations):** `enable_thinking: true` finished `16 / 16` items cleanly (`100%` EOS, GSM8K **`4 / 4`**), emitting **`20,635` vs. `4,702` tokens (`4.39×`)** in **`36.87s` vs. `10.73s` (`3.44×` wall time)**, tying on binary pass rate (**`13 / 16 = 81.25%`** in both modes) with mean score at `89.84%` (`14.375 / 16`) vs. `95.62%` (`15.30 / 16`).

Calling the 2,048-token `4.91×` and `4.35×` ratios "unconfounded" was wrong (`multipliers_are_lower_bounds: True` in `audit_thinking_ablation()`). Running the uncapped `7,000`-token experiment separated what is solidly measured from what is small-sample noise:

1. **The GSM8K drop at 2K was pure token-budget starvation:** Given headroom, all **`4 / 4` (`100.0%`) GSM8K items finished cleanly and passed** — `gsm8k-2` needed **`3,330` completion tokens and `26.43s`** (`9,512` characters of `<think>`) before emitting `#### 10`, versus `326` tokens and `3.45s` with thinking off (**`4.61×` GSM8K tokens**, **`4.08×` GSM8K latency**).
2. **Treat `-5.78 pp` (`89.84%` vs. `95.62%`) with the exact same small-n caution as Blind Spot #2:** First, two sanity checks on the raw JSON: thinking-off's `95.62%` is **`15.30 / 16 = 95.625%`** (a coincidence to two decimals, not copied from Golden v2's `296.42 / 310 = 95.62%`), and thinking-off tokens shifted from `3,461` (`6.69s`) to `4,702` (`10.73s`) across the two live batches because 8-worker continuous batching in vLLM (`FP8` / Marlin reductions) introduces slight floating-point order variance that can tip borderline greedy tokens into longer markdown bullet lists even at `temperature = 0.0`. Second, on `n = 16`, **one binary item is `1 / 16 = 6.25 pp`** — larger than the entire `-5.78 pp` mean difference — and binary pass rate tied at **`13 / 16` (`81.25%`)**. Qualitatively, two 3,600-token `<think>` chains spilled adjacent-grade OA codes (`MA06`, `CN08`) into visible unit-plan text, making off-distribution `<think>` drift on an `enable_thinking=False` SFT model an interesting hypothesis to test on a 200-item sample (`directional_within_single_item_noise` in `eval_gate.py`). Operationally, though, we don't need a subtle quality verdict to disable thinking in production: **paying `4.39×` tokens and `3.44×` latency/cost for `13 / 16` vs. `13 / 16` accuracy is reason enough to mandate `enable_thinking: false`.**

---

## Blind Spot #4: Muddled Baseline Confounders at c = 32 and c = 64 (and What 51 Queued Requests Counts)

We benchmarked uncached throughput on `g7.2xlarge` (`vllm/vllm-openai:v0.34.0`, `--quantization modelopt_fp4 --moe-backend marlin --kv-cache-dtype fp8 --block-size 128 --max-num-seqs 32 --max-num-batched-tokens 8192`, FlashInfer TRT-LLM XQA attention, UUID-salted prompts forcing `0.0%` prefix cache hits):

![Table 3 — Uncached vLLM 0.34.0 Throughput & Latency on 1× AWS g7.2xlarge ($2.52/hr)](./figures/table3-blackwell-vllm-concurrency-sweep.png)

- **`c = 1` (`n = 1`, `2,575 / 2,500` tok):** **`190.5` out tok/s** (`191.0` AWS `W4A4` ref), `$3.675 / 1M` out tok, TTFT `0.15s`, E2E `13.12s`, `2.0%` peak KV.
- **`c = 8` (`n = 8`, `2,578 / 2,500` tok):** **`700.6` out tok/s** (`700.5` AWS ref), `$0.999 / 1M` out tok, TTFT `0.84s / 1.10s` (`p50 / max`), E2E `28.54s`, `16.2%` peak KV.
- **`c = 32` (`n = 32`, `2,579 / 2,500` tok):** **`1,300.5` out tok/s** (`1,336.2` AWS ref), **`$0.538 / 1M` out tok**, TTFT `2.50s / 4.34s`, E2E `61.45s / 61.50s`, `64.6%` peak KV, `0` preemptions.
- **`c = 64` (`n = 64`, `2,579 / 1,250` tok):** **`1,240.8` out tok/s** (`3,800.9` total tok/s), `$0.564 / 1M` out tok, TTFT `18.44s / 36.58s`, E2E `50.24s / 64.44s`, `54.9%` peak KV, `0` preemptions.

`audit_baseline_comparability()` in [`scripts/benchmark_vllm_serving.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/benchmark_vllm_serving.py) prevents two easy misinterpretations of this sweep:

1. **Two confounders at `c = 32` (`1,300.5` vs. `1,336.2 tok/s`, `-2.7%`):** The [`aws-samples/sample-eks-inference-benchmarking-tool`](https://github.com/aws-samples/sample-eks-inference-benchmarking-tool) baseline ran `nvidia/Qwen3.6-35B-A3B-NVFP4` (**`W4A4` FP4 activations**) with prefix caching disabled, whereas our pod serves **ModelOpt `W4A16_NVFP4` + `FP8` attention** (Marlin FP4-weight → BF16-activation dequantization) with `--enable-prefix-caching` enabled. Both the kernel path and prefix block hashing differ, so attributing `-2.7%` to prefix caching alone is unsupported.
2. **Mismatched output length at `c = 64` (`1,250` vs. `2,500` output tokens) — and what `51` waiting requests actually measures:** Halving `max_tokens` to `1,250` doubles the prefill-to-decode ratio (`3,800.9` total tok/s), so `1,240.8 / 1,336.2` is not a like-for-like decode retention percentage. What `c = 64` tests is overload admission control past `--max-num-seqs 32`: when all 64 prompts (`2,579` tokens each) arrive simultaneously at `t = 0`, `--max-num-batched-tokens 8192` admits only `floor(8192 / 2579) = 3` new sequences per chunked-prefill step. Our Prometheus scrape caught **`vllm:num_requests_waiting` at its initial ramp peak of `51`** (`13` admitted to `RUNNING` + `51` waiting in `WAITING` = `64`) before steady-state decode settled at `32` running and `32` waiting — completing with **`0` KV preemptions and `0` errors**.

---

## Blind Spot #5: Per-Call vs. 7-Call Task Economics — and Shared-Queue Fleet Math Against a 193s–283s Cold Boot

In production, generating a 36-week Chilean annual curriculum is a **7-call workflow** (`1` annual outline followed by `6` parallel unit plans sharing `[system + normative_context + annual_outline]`). Because 30 of `Qwen3.6-35B-A3B`'s 40 layers are recurrent **GatedDeltaNet** blocks, vLLM `0.34.0` only snapshots prefix-cache state on **`512`-token boundaries** (`4 × block_size=128`; modeled in [`scripts/size_kv_cache.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/size_kv_cache.py)):
- Sub-`512`-token system prompts got **`0.0%` prefix cache hits** (`0 / 54,870` queried tokens).
- Crossing `2,048` tokens (`4 × 512`) and letting **Unit 1 prefill ~400 ms ahead of Units 2..6** pushed prefix cache hits to **`87.6%` (`2,176 / 2,483` tokens)** and cut unit TTFT **`8.4×` (`835 ms` → `99 ms`)**.

### Fixing the Denominator in Cost per Successful Teacher Task (7 Calls ≠ 1 Item)

In [Part 3](https://medium.com/@lyndon.carlson/the-agent-is-the-workload-sizing-qwen3-6-for-real-agent-tasks-93b70093c886), we defined **cost per successful teacher task** — raw GPU cost divided by end-to-end task pass rate — as the only economic metric that matters. Then, in our own first draft of this post, we divided the `$0.0103` raw GPU cost of a 7-call annual workflow by Golden v2's **`90.97%` (`282 / 310`) per-item pass rate** to get `$0.0113`.

That mixed a **7-call numerator** with a **single-call denominator**:
- Even if all 7 calls failed independently at `90.97%`, compound task success would be `0.9097⁷ = 51.56%` (`$0.0103 / 0.5156 = $0.0200` per task; `compute_compound_task_pass_rate()` in `benchmark_vllm_serving.py`).
- Worse, `6` of the `7` calls in an annual plan are **unit plans**, which scored `40.0%` on Golden v2's strict body-footer hour regex!

To measure the **true task-level pass rate** rather than guessing from single-call averages, we ran **`64` complete end-to-end 7-call annual workflows (`448` live LLM calls, `1.23M` tokens across 16 held-out courses × 4 school calendar/inclusion variants)** on our `g7.2xlarge` Blackwell pod ([`evals/task-level-7call-64-courses-audit.json`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/evals/task-level-7call-64-courses-audit.json)). We graded each 7-call bundle against an explicit **teacher-usable task rubric**: *(1) all 7 calls terminate cleanly on `<|im_end|>`, (2) zero wrong-grade or cross-regime OA leaks across all 7 calls, (3) valid 6-unit 36-week annual outline, (4) 100% required OA citations across all 6 units, and (5) coherent pedagogical-hour allocation in every unit's heading or body*:

![Table 4 — Call-Level vs. End-to-End 7-Call Task Pass Rate & Cost per Successful Teacher Task](./figures/table4-task-level-7call-cost-breakdown.png)

- **Measured end-to-end teacher-usable task pass rate (`n = 64`):** **`45 / 64 = 70.31%`** (Wilson 95% CI `[58.2%, 80.1%]`) — with `61 / 64` (`95.31%`) clean EOS across all 7 calls, `63 / 64` (`98.44%`) zero cross-grade/regime leaks across all 7 calls, and `55 / 64` (`85.94%`) complete OA + EOS recall across all 7 calls. Empirical `70.31%` beats the naive sub-suite independence product (`(63/64) × (356/384)⁶ = 62.50%`) because unit-hour omissions cluster by course rather than failing independently.
- **Resulting true cost per successful 7-call teacher task (`$2.52/hr` `g7.2xlarge`):**
  - **Interactive single-teacher request:** `$0.0103 / 0.703125` = **`$0.0146` (`~$0.015`) per successful teacher task** (`$0.0130` at the 64-task sweep's `13.05s` mean / `10.25s` median isolated runtime, vs. `$0.0200` under naive `0.9097⁷` independence).
  - **Pipelined 4-course wave (`28` calls at `c = 24`):** `$0.0051 / 0.703125` = **`$0.0073` per successful 36-week course** (`$0.0079` across the 56 batched courses at `7.97s/course` with 3,200-token unit budgets).
  - *(Parser caveat: if a downstream consumer rejects heading-level hours and requires a regex-summed body footer across all 6 units simultaneously, end-to-end pass drops to `12 / 64 = 18.75%` [`$0.049–$0.055`/task] — which is why our production parser reads heading-or-footer hours and Stage 2 RPO-DPO targets explicit footer totals.)*

### Modeling Shared-Queue Cold Scale-Out Honestly

What happens when a school onboards **40 courses (`280` chained calls)** at once, starting from **1 always-warm baseline pod** while horizontal autoscaling boots `R - 1` additional pods?
- **Booting a cold vLLM pod on an already-warm EC2 node takes `193.0s`:** `25.0s` S3 → local NVMe RAID0 sync (`21.81 GiB` at `~872 MiB/s`) + `8.2s` safetensors load + `159.8s` Torch Inductor / Marlin / FlashInfer compilation and 51 CUDA graphs.
- **Karpenter scale-from-zero adds `~90s`** of EC2 `g7.2xlarge` provisioning (`~283.0s` total startup).

If you naively add `283s + 24.1s = 307.1s`, you assume the 1 already-warm pod sits idle while the other 15 pods boot — making scale-out look *slower* than 1 pod (`288.6s`). With a **shared work queue**, that warm pod keeps draining 4-course waves every `28.86s` (`~7.22s/course`) the entire time (`_simulate_shared_queue_cold_scale_out` in [`scripts/benchmark_vllm_serving.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/benchmark_vllm_serving.py)):

![Table 5 — 40-Course School Onboarding (280 Chained Calls): Shared-Queue Warm vs. Cold Scale-Out](./figures/table5-shared-queue-fleet-cold-boot.png)

- **Cold pods on warm EC2 (`193s` boot):** By `t = 193s`, the 1 warm pod has already finished 24 courses (`6` waves at `173.2s`) and started wave 7 (`courses 25–28`, finishing at `202.0s`). The remaining `12` courses fan out across `15` newly ready pods (`<= 1` course/pod, `+14.65s`) and finish at **`207.7s`** on 16 pods (`221.9s` on 4 pods, `212.4s` on 8 pods) — beating 1 pod's `288.6s` by `80.9s`, though cold-boot compilation still eats `93%` of elapsed wall time.
- **Karpenter from zero (`283s` boot):** By `t = 259.7s`, the 1 warm pod has finished 36 courses and already claimed the final 4 courses (`finishing at 288.6s` — ~39 courses' worth of work done by `283s`). All 15 newly provisioned GPUs come ready to an **empty queue**, tying 1 pod (**`288.6s`, `0.0s` saved**) while burning 15× the cold-boot GPU bill.

The fair engineering takeaway — and the reason we changed our autoscaling policy — is straightforward: **reactive scale-out buys you little to nothing for a single 40-course school batch (`0s` saved from cold nodes, `~81s` on warm nodes).** Keep 1 baseline `$2.52/hr` Blackwell pod warm (`288.6s` and `$0.20` raw GPU time for an unplanned school batch), and **pre-warm** multi-replica fleets ahead of scheduled district onboarding windows (`24.1s` for 40 courses on 16 warm pods) or sustained multi-school backlogs (`200+` courses).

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

# 2. Blackwell vLLM serving benchmark harness (n>=100 p99 guard, comparability audit, 7-call $/task & shared-queue fleet model)
git clone https://github.com/lyncar98/vllm-scale-to-zero-gateway.git
cd vllm-scale-to-zero-gateway
python scripts/benchmark_vllm_serving.py --reference-report
pytest -q gateway/tests/test_benchmark_vllm_serving.py
```

And if you have a single 32 GiB Blackwell GPU (`g7.2xlarge`), you can serve [`ChatLPO/qwen36-chile-sft-v3-nvfp4`](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4) directly with `vLLM >= 0.34.0` — where it cites real Chilean curriculum law, calls strict MCP tools at `100%`, delivers a verified 7-call teacher workflow for **`~$0.015`** (`$0.0073` batched), and stops talking when it's done.
