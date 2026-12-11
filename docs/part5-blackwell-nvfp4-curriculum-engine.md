# It Stops Talking Now: Fixing a 35B Fine-Tune, and Five Ways Our Benchmarks Lied

*Compressing a Chilean curriculum MoE to 4-bit on one $2.52/hr Blackwell GPU — and the five benchmark blind spots we had to fix before trusting our own numbers.*

---

If you read [Part 4 of this series](https://medium.com/@lyndon.carlson/we-fine-tuned-a-35b-model-and-it-forgot-how-to-stop-talking-990a0e2edcc4) ([*"We fine-tuned a 35B model and it forgot how to stop talking"*](https://medium.com/@lyndon.carlson/we-fine-tuned-a-35b-model-and-it-forgot-how-to-stop-talking-990a0e2edcc4)), you remember how our first 35B QLoRA proof-of-concept failed.

We fed `Qwen/Qwen3.6-35B-A3B` **55,000 rows that bypassed `apply_chat_template`** (`50,000` raw `LatamGPT` paragraphs plus `5,000` raw Markdown `TravelPlanner` rows repeated up to `111×`, `0%` ChatML). That checkpoint (`ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora`) passed offline BF16 merge parity (`0.0` rounding error) and dynamic FP8 quantization (`0.999021` cosine similarity) — and was **blocked at our post-merge smoke gate before serving user traffic**, failing to emit `<|im_end|>` on **3 of 4 prompts (`25.0%` clean EOS)**.

Fixing the data fixed the runaway generation. Replacing `55,000` untemplated rows (whose noisy batch-8 training loss went `2.3777 → 1.4426 → 1.6532` final logged batch loss) with **`9,239` 100%-ChatML governed rows** (`classmind-sft-mixture-v3`, `assistant_only_loss=True`, `enable_thinking=False`) converged cleanly to **`0.1194`** assistant-turn training loss — though because the two runs differ in corpus, batch noise, and assistant-only token masking, training loss cannot prove quality across datasets; held-out behavioral gates have to. Compressing the merged **71.93 GB BF16** model to **21.81 GiB (`W4A16_NVFP4` + `FP8`)** put it on a single **$2.52/hr AWS `g7.2xlarge`** (NVIDIA RTX PRO 4500 Blackwell, 32 GiB GDDR7).

Then our *own* first-pass evaluation and serving reports tried to fool us five more times:
1. An additive keyword grader claimed untuned Base `Qwen3.6-35B-A3B` scored **93.90%** vs. our fine-tune's **94.72%**.
2. Our quantization report treated a 47-item check and 35 smoke probes like high-power equivalence proofs.
3. Our `2,048`-token `<think>` test reported right-censored lower bounds as true multipliers — and tempted us to overread a `< 1`-item swing on `n = 16`.
4. Our `c = 32` and `c = 64` serving notes muddled kernel and output-length confounders.
5. Our unit-economics math divided a **7-call workflow's GPU cost** by a **single-call pass rate**, and assumed our warm GPU sat idle while cold replicas booted.

All code, raw evaluation JSONs, and weights are open-source:
- **Post-training, quantization & statistical gates:** [`lyncar98/hybrid-moe-posttraining`](https://github.com/lyncar98/hybrid-moe-posttraining)
- **Scale-to-zero EKS gateway & vLLM serving benchmarks:** [`lyncar98/vllm-scale-to-zero-gateway`](https://github.com/lyncar98/vllm-scale-to-zero-gateway)
- **Public weights & eval artifacts (`apache-2.0`):** [`ChatLPO/qwen36-chile-sft-v3-nvfp4`](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4)

Here is how the model was built, how it delivers a verified 7-call teacher workflow at **`$0.0130` marginal GPU cost** (`$0.0079` batched), and the **five benchmark blind spots** we codified into open-source guards.

---

## Governed Data First: `classmind-sft-mixture-v3`

`Qwen/Qwen3.6-35B-A3B` pairs **30 GatedDeltaNet linear-attention layers with 10 full softmax GQA layers** and 256 routed experts (top-8 active, ~3.0B active of 35.95B total parameters). Every row of **`classmind-sft-mixture-v3`** (`9,239` train + `500` stratified validation rows across Chilean MINEDUC OA alignment, 1–2 hop spiral progressions, JEC unit/year plans, `DS 924` / `DS 257` statutory abstention, `690` deduped MCP tool trajectories, and `925` `ultrachat_200k` replay rows) is pre-rendered ChatML terminating cleanly on `<|im_end|>`.

Before generating a single SFT prompt, **32 complete Grade × Subject offerings and 269 Objectives of Learning (OAs)** were excluded from the curriculum catalog to build our 310-item Held-Out Golden Suite. Full 13-gram overlap scanning (`0 / 310` collisions) and public-statute PII verification (`0` hits) live in [`scripts/mix_audit.py`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/scripts/mix_audit.py).

---

## Blind Spot #1: Additive Keyword Graders Reward Fake Laws and Truncated Essays

On our legacy additive rubric (`n = 47` matched non-tool prompts), untuned Base `Qwen3.6-35B-A3B` scored **93.90%** vs. our fine-tune's **94.72%**. In the raw transcripts, Base was failing on more than half of all requests:
- **Runaway generation (`50.0%` EOS failure):** Base failed to emit `<|im_end|>` on **26 of 52 bounded-budget items**, cutting off mid-sentence on 100% of golden OA citations, spiral progressions, authority checks, and unit plans.
- **Statutory fabrication:** Base invented **`Decreto Supremo N° 418/2012`** and **`Decreto Supremo N° 462/2022`** — laws that do not exist in Chile — and scored **96.0%** because keyword matching saw *"Decreto"* and *"Bases Curriculares"*.

Replacing additive keyword credit with **closed-world statutory verification + clean-EOS gating** in [`scripts/eval_gate.py`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/scripts/eval_gate.py) (`grade_grounded_response`) zeroes out any fabricated decree or mid-sentence cutoff — separating Base (`44.7%`) from `qwen36-chile-sft-v3-nvfp4` (`91.5%`, `+46.8 pp`):

![Table 1 — Closed-World Statutory & EOS-Gated Delivery: Base BF16 vs. SFT v3 NVFP4](./figures/table1-closed-world-delivery-gains.png)

*¹ In the standalone 40-item unit-plan audit (`16×1.00 + 12×0.75 + 10×0.50 + 2×0.25 = 30.50 / 40 = 76.25%` mean, `40.0%` binary pass at `>= 0.85`; `76.04%` in the 310-item sweep — raw scores in [`evals/followup-uncapped-thinking-and-unit40-audit.json`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/evals/followup-uncapped-thinking-and-unit40-audit.json)), all `40 / 40` plans ended cleanly on `<|im_end|>` with `0` cross-grade leaks and `37 / 40` (`92.5%`) cited every required OA. Twenty-one of the 24 sub-`1.0` items lost credit solely for writing pedagogical hours in the unit heading rather than a regex-summed body line (`3/4 = 0.75` on 3-OA prompts; `1/2 = 0.50` on 1-OA prompts).*

---

## Blind Spot #2: Overclaiming Small-n Quantization Parity, 35-Item Smoke Probes, and n < 100 p99s

Adapting the ModelOpt + vLLM recipe from [`aws-samples/sample-eks-inference-benchmarking-tool`](https://github.com/aws-samples/sample-eks-inference-benchmarking-tool), we merged all 240 `experts4bit` QLoRA tensors into exact BF16 (`0.0` rounding error) and quantized with **NVIDIA ModelOpt `0.49.0`** ([`scripts/quantize_nvfp4_modelopt.py`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/scripts/quantize_nvfp4_modelopt.py)): **`W4A16_NVFP4`** (`161` MoE/MLP + `lm_head` groups via SM120 Marlin), **`FP8` E4M3** (`130` attention groups + FP8 KV cache), and **`BF16`** routers and recurrent GatedDeltaNet `in_proj_a/b` + `conv1d`.

That shrank weights **`3.07×` (`71.93 GB` → `21.81 GiB`)**, leaving **`187,785` physical FP8 KV tokens** on one 32 GiB `g7.2xlarge` (enough for [Part 3's `49,152`-token sizing](https://medium.com/@lyndon.carlson/the-agent-is-the-workload-sizing-qwen3-6-for-real-agent-tasks-93b70093c886), though production serves `--max-model-len 8192` because our 7-call fan-out stays under `8K` tokens for `c = 32` batching). Auditing our statistical claims exposed three small-n traps, now blocked in code:

1. **`-0.38 pp` (`94.72%` BF16 → `94.34%` NVFP4) on `n = 47` is coarse non-inferiority, not sub-point equivalence:** One binary item on `n = 47` is **`1 / 47 = 2.13 pp`**. Backed by `95.62%` on the 310-item held-out suite, `-0.38 pp` rules out **coarse quantization collapse (`>5–10 pp`)** — labeled `coarse_smoke_non_inferiority` in `eval_gate.py` and on our [Hugging Face Model Card](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4).
2. **`34 / 35` (`97.1%`) on canonical ML probes is an anti-collapse screen, not "zero regression":** Passing `34 / 35` across GSM8K (`6/6`), MMLU-Pro (`6/6`), GPQA (`4/4`), IFEval (`5/5`), Strict JSON (`4/4`), AdvGuard (`6/6`), and HumanEval (`3/4`) carries an `[85.5%, 99.5%]` Wilson 95% CI (`[51.0%, 100.0%]` on a `4/4` sub-test vs. `307–621` paired items needed for a `5 pp` MDE), so it is typed strictly as `role="diagnostic"`.
3. **No `p99` below `n = 100`:** `summarize_latencies()` in [`scripts/benchmark_vllm_serving.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/benchmark_vllm_serving.py) suppresses `p99` (`None`) and reports **`p50` and `max`** whenever `n < 100`.

---

## Blind Spot #3: Right-Censored `<think>` Multipliers at 2K — and Small-n Discipline at 7K

`Qwen3.6-35B-A3B` defaults to `<think>...</think>` unless callers pass `chat_template_kwargs: {"enable_thinking": false}`. We tested 16 paired prompts (12 curriculum/JSON + 4 GSM8K) at our `max_tokens = 2,048` cap, then re-ran the exact 16 items uncapped at **`max_tokens = 7,000`** (`0` truncations; [`evals/followup-uncapped-thinking-and-unit40-audit.json`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/evals/followup-uncapped-thinking-and-unit40-audit.json)):

![Table 2 — Thinking Mode Ablation on g7.2xlarge: Right-Censored 2K Cap vs. Uncapped 7K Budget](./figures/table2-thinking-2k-vs-7k-ablation.png)

Uncapping separated two hard findings from small-sample noise (`audit_thinking_ablation()`):
1. **The 2K ratios were right-censored lower bounds, and GSM8K was pure budget starvation:** Four thinking runs hit the 2,048-token ceiling. At `7,000` tokens, all **`4 / 4` (`100%`) GSM8K problems passed** (`gsm8k-2` needed `3,330` tokens and `26.43s` vs. `326` tokens and `3.45s` with thinking off — **`10.2×` tokens** on that item, **`4.61×` across all four GSM8K items**).
2. **`-5.78 pp` on `n = 16` sits inside a single item (`1 / 16 = 6.25 pp`):** Thinking-off scored `15.30 / 16 = 95.625%` (computed directly, not copied from Golden v2's `296.42 / 310 = 95.62%`) vs. `14.375 / 16 = 89.84%` with thinking on, while binary pass rate **tied at `13 / 16` (`81.25%`)**. Whether long `<think>` chains nudge an `enable_thinking=False` fine-tune toward adjacent-grade OA drift is a preliminary observation for a larger sample (`directional_within_single_item_noise`). Operationally, **paying `4.39×` tokens and `3.44×` latency/cost for `13 / 16` vs. `13 / 16` accuracy already settles `enable_thinking: false` in production.**

---

## Blind Spot #4: Muddled Baseline Confounders at c = 32 and c = 64

We benchmarked uncached throughput on `g7.2xlarge` (`vllm/vllm-openai:v0.34.0`, `--quantization modelopt_fp4 --moe-backend marlin --kv-cache-dtype fp8 --block-size 128 --max-num-seqs 32`, FlashInfer TRT-LLM XQA attention, UUID-salted prompts forcing `0.0%` cache hits):

![Table 3 — Uncached vLLM 0.34.0 Throughput & Latency on 1× AWS g7.2xlarge ($2.52/hr)](./figures/table3-blackwell-vllm-concurrency-sweep.png)

`audit_baseline_comparability()` in [`scripts/benchmark_vllm_serving.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/benchmark_vllm_serving.py) blocks two misreadings of this sweep:
- **Two confounders at `c = 32` (`1,300.5` vs. `1,336.2 tok/s`, `-2.7%`):** The `aws-samples` baseline ran `nvidia/Qwen3.6-35B-A3B-NVFP4` (**`W4A4`**) with prefix caching off; our pod runs ModelOpt **`W4A16_NVFP4` + `FP8` attention** with `--enable-prefix-caching` on. Attributing `-2.7%` to prefix caching alone is unsupported.
- **Halved output length at `c = 64` (`1,250` vs. `2,500` tokens):** Doubling the prefill-to-decode ratio (`3,800.9` total tok/s) makes `1,240.8 tok/s` incomparable as a decode-retention percentage against `c = 32`; what `c = 64` proves is clean queuing past `--max-num-seqs 32` with **`0` KV preemptions and `0` errors**.

---

## Blind Spot #5: Per-Call vs. 7-Call Task Economics — and Shared-Queue Cold Scale-Out

Generating a 36-week Chilean annual curriculum is a **7-call workflow** (`1` annual outline + `6` parallel unit plans sharing `[system + normative_context + annual_outline]`). Because vLLM `0.34.0` snapshots recurrent **GatedDeltaNet** prefix state only on **`512`-token boundaries** ([`scripts/size_kv_cache.py`](https://github.com/lyncar98/vllm-scale-to-zero-gateway/blob/master/scripts/size_kv_cache.py)), sub-`512`-token system prompts got **`0.0%` cache hits**, whereas aligning shared context past `2,048` tokens (`4 × 512`) with a ~400 ms Unit-1 lead prefill yielded **`87.6%` cache hits** and **`99 ms` TTFT** (`8.4×` faster).

### Fixing the Denominator in Marginal GPU Cost per Successful Task (7 Calls ≠ 1 Item)

In [Part 3](https://medium.com/@lyndon.carlson/the-agent-is-the-workload-sizing-qwen3-6-for-real-agent-tasks-93b70093c886), we defined **cost per successful teacher task** as *total inference-delivery cost* divided by successful unique teacher tasks — keeping failed/retried runs *and* idle serving floor in the numerator. What an active benchmark measures directly is the **marginal GPU cost per successful task** (`raw_attempt_gpu_cost / task_pass_rate`); the gap between marginal cost and Part 3's total delivery cost is the **`$60.48/day` (`$2.52/hr × 24h`) fixed floor** of keeping 1 baseline Blackwell pod always warm.

Even on marginal cost, our first draft made a denominator mistake: we divided a 7-call workflow's raw GPU cost by Golden v2's **`90.97%` single-call per-item pass rate**. Under naive call independence, `0.9097⁷ = 51.56%` — and `6` of the `7` calls are unit plans!

To measure a real multi-call task denominator, we ran **`64` complete end-to-end 7-call workflows (`448` live calls, `1.23M` tokens across 16 held-out courses × 4 school variants)** on `g7.2xlarge` ([`evals/task-level-7call-64-courses-audit.json`](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/evals/task-level-7call-64-courses-audit.json), `13.05s` / `$0.00914` isolated mean; `7.97s` / `$0.00558` in 4-course waves). A 7-call bundle counted as **teacher-usable** only if all 7 calls ended cleanly on `<|im_end|>`, leaked zero wrong-grade/regime OAs, produced a valid 6-unit 36-week outline, cited 100% of required OAs across all 6 units, and stated coherent pedagogical hours in each unit's heading or body:

![Table 4 — Call-Level vs. End-to-End 7-Call Marginal GPU Cost per Successful Task](./figures/table4-task-level-7call-cost-breakdown.png)

Across the 16 held-out courses (`4` variants each), **`45 / 64` (`70.31%`) tasks passed end-to-end** — **`5 / 16` courses passed all 4 variants**, `5` passed `3/4`, `4` passed `2/4`, `2` passed `1/4`, and `0 / 16` failed all 4 (**16-course cluster-adjusted 95% CI `[56.4%, 84.3%]`**), beating naive sub-suite independence (`62.50%`) because unit-hour omissions cluster by course. Across all `448` individual calls, **`445 / 448` (`99.33%`) ended cleanly on `<|im_end|>`**; the `3` tasks without all-7 clean EOS (`61 / 64 = 95.31%`) each had a single verbose call hit its `max_tokens` cap (`1` TP outline at `2,600` tokens, `2` Unit-2 plans at `3,200` tokens) rather than looping.

At `$2.52/hr`, **marginal GPU cost per successful 7-call teacher task** is **`$0.0130` (`~$0.013`) interactive** and **`$0.0079` (`~$0.008`) per 36-week course** in 4-course waves. *(If a downstream parser rejects heading hours and demands body-footer hour regexes across all 6 units simultaneously, all-7 pass drops to `12 / 64 = 18.75%` [`$0.0487` / `$0.0298`] — which is why production parses heading-or-footer hours and Stage 2 RPO-DPO targets explicit footers.)*

### Shared-Queue Cold Scale-Out Against a 193s–283s Boot

When a school onboards **40 courses (`280` calls)** starting from **1 always-warm baseline pod**, booting additional vLLM pods takes **`193.0s` on warm EC2** (`25.0s` S3→NVMe sync + `8.2s` load + `159.8s` Torch Inductor / Marlin / 51 CUDA graphs) and **`~283.0s` from zero via Karpenter** (`+~90s` EC2 provisioning). Naive `boot + warm_batch` math (`307.1s`) pretends the warm pod sits idle; under a **shared work queue** (`_simulate_shared_queue_cold_scale_out` in `benchmark_vllm_serving.py`), that warm pod drains 4-course waves every `28.86s` the entire time:

![Table 5 — 40-Course School Onboarding (280 Chained Calls): Shared-Queue Warm vs. Cold Scale-Out](./figures/table5-shared-queue-fleet-cold-boot.png)

By `t = 193s`, the warm pod has already finished 24 courses and claimed wave 7, leaving only 12 courses for warm-EC2 cold pods (**`207.7s` vs. `288.6s`**). By `t = 259.7s < 283s`, it has claimed **all 40 courses** — so Karpenter pods arrive to an empty queue (**`288.6s` tie, `0.0s` saved**). Keep 1 baseline `$2.52/hr` Blackwell pod warm for unplanned batches (`$0.20` raw GPU time for 40 courses), and **pre-warm** multi-pod fleets ahead of scheduled district onboarding windows (`24.1s` on 16 warm pods).

---

## Reproduce Every Audit and Benchmark Yourself

Every audit and benchmark runs in pure Python, no GPU required:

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

And on a single 32 GiB Blackwell GPU (`g7.2xlarge`), [`ChatLPO/qwen36-chile-sft-v3-nvfp4`](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4) serves directly under `vLLM >= 0.34.0` — citing real Chilean curriculum law, calling strict MCP tools at `100%`, delivering a verified 7-call teacher workflow at **`$0.0130` marginal GPU cost** (`$0.0079` batched), and stopping when it's done.
