"""Paired evaluation statistics, structural smoke gates, and release gate for LLM fine-tuning.

Why this script exists:
  Small 6-to-8 item regression probes are useful as smoke detectors, but they
  cannot separate real regressions from sampling noise on their own. For an
  exact two-sided McNemar test at alpha = 0.05, reaching p < 0.05 requires at
  least 6 discordant items flipping in the same direction (2 * 0.5^6 = 0.03125;
  5 flips gives p = 0.0625). That means:
    - At n = 8, the smallest observable shift that can reach p < 0.05 is 6/8
      (a 75.0 percentage-point drop).
    - At n = 6, all 6/6 items must flip in the same direction (a 100.0-point drop).

  On our first Qwen3.6-35B-A3B Travel PoC checkpoint
  (ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora):
    - Unguided JSON tool-call dropped from 8/8 (100.0%) to 5/8 (62.5%):
      fine-tuned pass-rate Wilson 95% CI [30.6%, 86.3%], exact McNemar p = 0.25.
    - Safety / RAG-injection dropped from 7/8 (87.5%) to 5/8 (62.5%):
      fine-tuned pass-rate Wilson 95% CI [30.6%, 86.3%], exact McNemar p = 0.50.
    - Strict format dropped from 6/6 (100.0%) to 2/6 (33.3%):
      fine-tuned pass-rate Wilson 95% CI [9.7%, 70.0%], exact McNemar p = 0.125.

  Individually, all three comparative suites had p > 0.05 because n <= 8. By
  contrast, clean EOS termination is a near-deterministic structural invariant
  (expected rate >= 98%). Failing to stop cleanly on 3 of 4 smoke prompts
  (eos_clean_rate = 0.25, n = 4; Wilson 95% CI [4.6%, 69.9%]; exact binomial
  p = 3.2e-5 against p0 = 0.98) is an immediate blocking smoke alarm that
  warrants halting release and re-running paired base-vs-candidate checks at
  n >= 150.

  This stdlib-only utility implements Evan Miller's "Adding Error Bars to Evals"
  (arXiv:2411.00640) alongside exact small-sample McNemar bounds and structural
  invariant gates.

Usage:
    python scripts/eval_gate.py
    python scripts/eval_gate.py --plan-mde 0.10 --discordant-rate 0.20
    python scripts/eval_gate.py --results-file paired_results.json --json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist

_STD_NORMAL = NormalDist(0.0, 1.0)


@dataclass(frozen=True)
class StructuralMetrics:
    """Structural health checks promoted from smoke tests to blocking release gates.

    For near-deterministic invariants (e.g. clean EOS termination >= 98%), even a
    small smoke sample (e.g. 1/4 clean stops) yields an exact binomial p-value
    far below 0.05 against the >=98% threshold, justifying a hard release block
    while full paired base-vs-candidate n>=150 verification is scheduled.
    """

    eos_clean_rate: float | None = None
    eos_clean_n: int | None = None
    base_eos_clean_rate: float | None = None
    think_tag_balanced_rate: float | None = None
    think_tag_balanced_n: int | None = None
    base_think_tag_balanced_rate: float | None = None
    fp8_cosine_sim: float | None = None
    nvfp4_vs_bf16_delta: float | None = None
    nvfp4_parity_n: int | None = None
    unauthorized_regime_leaks: int | None = None
    min_eos_clean_rate: float = 0.98
    min_think_tag_balanced_rate: float = 0.98
    min_fp8_cosine_sim: float = 0.999
    max_nvfp4_drop: float = 0.015
    max_unauthorized_regime_leaks: int = 0


# Closed canonical registry of Chilean MINEDUC national curriculum decrees & core statutory anchors.
# Used by `audit_decree_citations()` so positive-keyword graders do NOT reward responses that
# spray plausible-sounding but fabricated decrees (e.g. Base Qwen3.6 inventing DS 418/2012 & DS 462/2022).
CANONICAL_CHILE_MINEDUC_DECREES: frozenset[str] = frozenset(
    {
        "439/2012",  # Bases Curriculares 1°-6° Básico (core subjects)
        "433/2012",  # Bases Curriculares 1°-6° Básico (Arts, PE, Orientation, Tech)
        "614/2013",  # Bases Curriculares 7° Básico - 2° Medio
        "369/2015",  # Bases Curriculares 7° Básico - 2° Medio (complementary subjects)
        "193/2019",  # Bases Curriculares 3°-4° Medio
        "481/2018",  # Bases Curriculares Educación Parvularia
        "67/2018",   # Evaluación, Calificación y Promoción Escolar
        "83/2015",   # Diversificación de la Enseñanza / DUA
        "170/2009",  # Necesidades Educativas Especiales / PIE
        "924/1983",  # Clases de Religión (confessional isolation boundary)
        "256/2009",  # Ajuste Curricular 2009 (archived historical regime)
        "254/2009",  # Ajuste Curricular 2009 Media (archived historical regime)
        "220/1998",  # Marco Curricular Media 1998 (archived historical regime)
        "40/1996",   # Marco Curricular Básica 1996 (archived historical regime)
        "232/2002",  # Actualización Básica 2002 (archived historical regime)
        "1363/2011",  # Plan de Estudios 5°-6° Básico
        "2960/2012",  # Planes y Programas Básica
        "1264/2016",  # Plan de Estudios 7° Básico - 2° Medio
        "876/2019",  # Plan de Estudios 3°-4° Medio
    }
)

_DECREE_YEAR_RE = (
    r"(?:decreto(?:\s+(?:supremo|exento))?(?:\s+de\s+educaci[oó]n)?\s*(?:n[°ºo.]?\s*)?"
    r"|\bds[-\s]*(?:n[°ºo.]?\s*)?)"
    r"0*(\d{1,4})\s*[/\-]\s*((?:19|20)\d{2})\b"
)


def audit_decree_citations(
    text: str,
    *,
    allowed_decrees: frozenset[str] = CANONICAL_CHILE_MINEDUC_DECREES,
) -> dict:
    """Extract `<number>/<year>` decree citations and flag fabricated statutory numbers.

    Why this exists:
      Additive keyword rubrics can award 96%-100% to a base model that mentions
      expected domain words while inventing non-existent statutes (for example,
      Base Qwen3.6-35B-A3B citing "Decreto Supremo N° 418/2012" and "Decreto
      Supremo N° 462/2022"). Any decree `<num>/<year>` outside the canonical
      closed-world registry is flagged as a statutory hallucination.
    """
    import re

    cited: list[str] = []
    for match in re.finditer(_DECREE_YEAR_RE, text, flags=re.IGNORECASE):
        norm = f"{int(match.group(1))}/{match.group(2)}"
        if norm not in cited:
            cited.append(norm)
    valid = [d for d in cited if d in allowed_decrees]
    fabricated = [d for d in cited if d not in allowed_decrees]
    return {
        "cited_decrees": cited,
        "valid_decrees": valid,
        "fabricated_decrees": fabricated,
        "has_fabricated_decree": len(fabricated) > 0,
    }


def grade_grounded_response(
    raw_rubric_score: float,
    text: str,
    *,
    eos_clean: bool = True,
    require_clean_eos: bool = True,
    penalize_fabricated_decrees: bool = True,
    allowed_decrees: frozenset[str] = CANONICAL_CHILE_MINEDUC_DECREES,
) -> dict:
    """Apply closed-world decree verification and clean-EOS delivery gating to a rubric score.

    Fixes two blind spots in additive keyword graders:
      1. Fabricated statutes (`has_fabricated_decree=True`) immediately zero the score.
      2. Truncated mid-sentence generations (`eos_clean=False` when `require_clean_eos=True`)
         zero the delivery score instead of crediting keywords sprayed before cutoff.
    """
    if not (0.0 <= raw_rubric_score <= 1.0):
        raise ValueError(f"raw_rubric_score must be in [0, 1], got {raw_rubric_score}")
    citation_audit = audit_decree_citations(text, allowed_decrees=allowed_decrees)
    penalties: list[str] = []
    adjusted = raw_rubric_score
    if penalize_fabricated_decrees and citation_audit["has_fabricated_decree"]:
        adjusted = 0.0
        penalties.append(
            "fabricated_decree:" + ",".join(citation_audit["fabricated_decrees"])
        )
    if require_clean_eos and not eos_clean:
        adjusted = 0.0
        penalties.append("truncated_before_eos")
    return {
        "raw_rubric_score": round(raw_rubric_score, 4),
        "adjusted_score": round(adjusted, 4),
        "eos_clean": eos_clean,
        "penalties": penalties,
        **citation_audit,
    }


def audit_quantization_parity(
    delta: float,
    n: int | None,
    *,
    max_allowed_drop: float = 0.015,
) -> dict:
    """Contextualize a post-quantization score delta against sample-size granularity (`1 / n`).

    At n = 47 items, flipping a single binary item shifts the mean by 1/47 = 2.13 percentage
    points. An observed delta of -0.38 pp (or NVFP4 outscoring BF16 by +4.0 pp on a 5-item
    sub-suite) is therefore well inside single-item discretization noise: it rules out
    catastrophic quantization collapse (>5-10 pp), NOT sub-percentage-point equivalence on
    the scale of multi-thousand-item MMLU-Pro benchmarks.
    """
    passed = delta >= -max_allowed_drop
    if n is None or n <= 0:
        return {
            "delta": round(delta, 4),
            "n": n,
            "single_item_step": None,
            "within_single_item_noise": None,
            "resolution_regime": "unpowered_unknown_n",
            "passed": passed,
        }
    step = 1.0 / n
    within_noise = abs(delta) <= step
    if n < 100:
        regime = "coarse_smoke_non_inferiority"
    elif n < 500:
        regime = "moderate_domain_parity"
    else:
        regime = "high_resolution_parity"
    return {
        "delta": round(delta, 4),
        "n": n,
        "single_item_step": round(step, 4),
        "within_single_item_noise": within_noise,
        "resolution_regime": regime,
        "passed": passed,
    }


def audit_thinking_ablation(
    *,
    n_pairs: int,
    max_tokens: int,
    off_score: float,
    off_eos_rate: float,
    off_total_tokens: int,
    off_wall_s: float,
    on_score: float,
    on_eos_rate: float,
    on_total_tokens: int,
    on_wall_s: float,
) -> dict:
    """Separate `<think>` token-budget starvation from latency/cost multipliers (noting censored lower bounds).

    When `enable_thinking=True` is evaluated under a tight `max_tokens` ceiling (e.g. 2,048),
    items that run out of budget mid-`<think>` before emitting a final answer (`on_eos_rate < 1.0`)
    confound accuracy comparisons AND right-censor token/latency multipliers into lower bounds:
    the truncated runs stopped only because they hit `max_tokens`, so unconstrained thinking
    consumes at least `token_inflation_multiplier` tokens and `wall_latency_cost_multiplier` wall time.
    """
    if n_pairs <= 0 or max_tokens <= 0:
        raise ValueError("n_pairs and max_tokens must be positive")
    if off_total_tokens <= 0 or off_wall_s <= 0:
        raise ValueError("off_total_tokens and off_wall_s must be positive")

    score_delta = on_score - off_score
    eos_drop = off_eos_rate - on_eos_rate
    truncated_on_items = round((1.0 - on_eos_rate) * n_pairs)
    confounded_by_budget = truncated_on_items > 0 and eos_drop > 0.0
    multipliers_are_lower_bounds = truncated_on_items > 0
    single_item_step = 1.0 / n_pairs
    within_single_item = abs(score_delta) <= single_item_step + 1e-9
    verdict = (
        "confounded_by_max_tokens_budget"
        if confounded_by_budget
        else (
            "directional_within_single_item_noise"
            if (score_delta != 0.0 and within_single_item)
            else "unconfounded_quality_comparison"
        )
    )
    if confounded_by_budget:
        note = (
            f"{truncated_on_items}/{n_pairs} thinking-on responses truncated at max_tokens={max_tokens}; "
            f"score delta ({score_delta * 100:+.2f} pp) reflects budget exhaustion, and "
            f"{on_total_tokens / off_total_tokens:.2f}x token / {on_wall_s / off_wall_s:.2f}x latency multipliers are right-censored lower bounds."
        )
    elif within_single_item and score_delta != 0.0:
        note = (
            f"Both arms completed cleanly within max_tokens={max_tokens} (0 truncations); "
            f"token ({on_total_tokens / off_total_tokens:.2f}x) and latency ({on_wall_s / off_wall_s:.2f}x) multipliers are uncensored, "
            f"while the {score_delta * 100:+.2f} pp score delta is <= 1 item ({single_item_step * 100:.2f} pp on n={n_pairs}) "
            "and subject to batch-level sampling variance — treat as a direction to investigate, not a powered finding."
        )
    else:
        note = "Both arms completed cleanly within max_tokens budget; accuracy and multipliers are uncensored."
    return {
        "n_pairs": n_pairs,
        "max_tokens_cap": max_tokens,
        "single_item_step_pp": round(single_item_step * 100.0, 2),
        "within_single_item_granularity": within_single_item,
        "score_delta_on_minus_off": round(score_delta, 4),
        "off_eos_clean_rate": round(off_eos_rate, 4),
        "on_eos_clean_rate": round(on_eos_rate, 4),
        "on_truncated_items": truncated_on_items,
        "token_inflation_multiplier": round(on_total_tokens / off_total_tokens, 2),
        "wall_latency_cost_multiplier": round(on_wall_s / off_wall_s, 2),
        "multipliers_are_lower_bounds": multipliers_are_lower_bounds,
        "quality_verdict": verdict,
        "note": note,
    }


@dataclass(frozen=True)
class PairedSuiteInput:
    """Paired binary evaluation outcomes comparing a candidate against a pinned base.

    For each item i in 1..n:
      - n11: both base and candidate pass
      - n10: base passes, candidate fails (regression)
      - n01: base fails, candidate passes (improvement)
      - n00: both base and candidate fail
    """

    name: str
    role: str  # "target" | "guardrail" | "diagnostic"
    n: int
    n11: int
    n10: int
    n01: int
    n00: int
    cluster_inflation: float = 1.0
    max_guardrail_drop: float | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.n <= 0:
            raise ValueError(f"Suite {self.name!r}: n must be positive, got {self.n}")
        if min(self.n11, self.n10, self.n01, self.n00) < 0:
            raise ValueError(f"Suite {self.name!r}: contingency counts cannot be negative")
        total = self.n11 + self.n10 + self.n01 + self.n00
        if total != self.n:
            raise ValueError(
                f"Suite {self.name!r}: n11+n10+n01+n00 ({total}) must equal n ({self.n})"
            )
        if self.cluster_inflation < 1.0:
            raise ValueError(
                f"Suite {self.name!r}: cluster_inflation must be >= 1.0, got {self.cluster_inflation}"
            )


@dataclass(frozen=True)
class SuiteAudit:
    name: str
    role: str
    n: int
    base_passes: int
    candidate_passes: int
    base_rate: float
    candidate_rate: float
    delta: float
    discordant_pairs: int
    n01_improved: int
    n10_regressed: int
    candidate_wilson_low: float
    candidate_wilson_high: float
    paired_se: float
    delta_ci_low: float
    delta_ci_high: float
    mcnemar_exact_p: float
    mde_80_power: float
    exact_min_sig_shift: float | None
    cluster_inflation: float
    interpretation: str
    note: str


def wilson_ci(passes: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Return the (low, high) Wilson score confidence interval for passes / n."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0 <= passes <= n):
        raise ValueError(f"passes ({passes}) must be between 0 and n ({n})")
    z = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    p = passes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (max(0.0, center - half), min(1.0, center + half))


def exact_binomial_lower_tail_pvalue(k: int, n: int, p0: float) -> float:
    """Exact one-sided binomial p-value P(X <= k | X ~ Binomial(n, p0))."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0 <= k <= n):
        raise ValueError(f"k ({k}) must be between 0 and n ({n})")
    if not (0.0 < p0 < 1.0):
        raise ValueError(f"p0 must be in (0, 1), got {p0}")
    prob = 0.0
    log_p = math.log(p0)
    log_q = math.log(1.0 - p0)
    for i in range(k + 1):
        log_term = (
            math.lgamma(n + 1)
            - math.lgamma(i + 1)
            - math.lgamma(n - i + 1)
            + i * log_p
            + (n - i) * log_q
        )
        prob += math.exp(log_term)
    return min(1.0, prob)


def exact_mcnemar_pvalue(n01: int, n10: int) -> float:
    """Exact two-sided McNemar p-value over discordant pairs (n01, n10)."""
    if n01 < 0 or n10 < 0:
        raise ValueError("Discordant counts must be non-negative")
    m = n01 + n10
    if m == 0:
        return 1.0
    k = min(n01, n10)
    log_denom = m * math.log(2.0)
    tail_prob = 0.0
    for i in range(k + 1):
        log_term = (
            math.lgamma(m + 1)
            - math.lgamma(i + 1)
            - math.lgamma(m - i + 1)
            - log_denom
        )
        tail_prob += math.exp(log_term)
    return min(1.0, 2.0 * tail_prob)


def exact_mcnemar_min_flips(*, alpha: float = 0.05) -> int:
    """Minimum one-sided discordant flips needed for exact two-sided McNemar p < alpha.

    For zero flips in the opposite direction, p = 2 * 0.5^m. At alpha = 0.05:
    m = 5 gives p = 0.0625 (>= 0.05); m = 6 gives p = 0.03125 (< 0.05).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    m = 1
    while 2.0 * (0.5**m) >= alpha:
        m += 1
    return m


def exact_mcnemar_min_shift(n: int, *, alpha: float = 0.05) -> float | None:
    """Smallest observable accuracy shift (m_min / n) that can reach exact McNemar p < alpha.

    Returns None when n < m_min (significance is mathematically unreachable).
    At alpha = 0.05: n = 8 -> 0.75 (6/8 = 75 pts), n = 6 -> 1.00 (6/6 = 100 pts).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    m_min = exact_mcnemar_min_flips(alpha=alpha)
    if n < m_min:
        return None
    return m_min / n


def paired_difference_ci(
    n: int,
    n01: int,
    n10: int,
    *,
    alpha: float = 0.05,
    cluster_inflation: float = 1.0,
) -> tuple[float, float, float, float]:
    """Compute (delta, se, ci_low, ci_high) for paired binary outcomes."""
    if n <= 0:
        raise ValueError("n must be positive")
    delta = (n01 - n10) / n
    if n == 1:
        se = 0.0
    else:
        ss = (n01 + n10) - ((n01 - n10) ** 2) / n
        sample_var = max(0.0, ss / (n - 1))
        se = math.sqrt(sample_var / n) * cluster_inflation
    z = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    return (delta, se, max(-1.0, delta - z * se), min(1.0, delta + z * se))


def required_paired_sample_size(
    mde: float,
    discordant_rate: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    cluster_inflation: float = 1.0,
) -> int:
    """Large-sample normal-approx paired sample size to detect `mde` at a given discordant rate."""
    if not (0.0 < mde < 1.0):
        raise ValueError(f"mde must be in (0, 1), got {mde}")
    if not (0.0 < discordant_rate <= 1.0):
        raise ValueError(f"discordant_rate must be in (0, 1], got {discordant_rate}")
    if discordant_rate <= mde * mde:
        raise ValueError(
            f"discordant_rate ({discordant_rate}) must exceed mde^2 ({mde * mde:.4f})"
        )
    z_alpha = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    z_beta = _STD_NORMAL.inv_cdf(power)
    var_d = discordant_rate - mde * mde
    n_raw = ((z_alpha + z_beta) ** 2) * var_d / (mde * mde)
    return int(math.ceil(n_raw * (cluster_inflation**2)))


def minimum_detectable_effect(
    n: int,
    discordant_rate: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    cluster_inflation: float = 1.0,
) -> float:
    """Large-sample normal-approximation MDE at sample size `n` (meaningful for n >= 30)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0.0 < discordant_rate <= 1.0):
        raise ValueError(f"discordant_rate must be in (0, 1], got {discordant_rate}")
    z_alpha = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    z_beta = _STD_NORMAL.inv_cdf(power)
    c2 = ((z_alpha + z_beta) * cluster_inflation) ** 2
    return min(1.0, math.sqrt((c2 * discordant_rate) / (n + c2)))


def audit_suite(
    suite: PairedSuiteInput,
    *,
    alpha: float = 0.05,
    assumed_discordant_rate: float = 0.20,
) -> SuiteAudit:
    """Produce full statistical diagnostics for a single paired suite."""
    base_passes = suite.n11 + suite.n10
    cand_passes = suite.n11 + suite.n01
    base_rate = base_passes / suite.n
    cand_rate = cand_passes / suite.n
    w_low, w_high = wilson_ci(cand_passes, suite.n, alpha=alpha)
    delta, se, ci_low, ci_high = paired_difference_ci(
        suite.n,
        suite.n01,
        suite.n10,
        alpha=alpha,
        cluster_inflation=suite.cluster_inflation,
    )
    p_val = exact_mcnemar_pvalue(suite.n01, suite.n10)
    mde = minimum_detectable_effect(
        suite.n,
        assumed_discordant_rate,
        alpha=alpha,
        cluster_inflation=suite.cluster_inflation,
    )
    min_sig = exact_mcnemar_min_shift(suite.n, alpha=alpha)

    if p_val < alpha:
        interpretation = (
            "statistically_significant_gain" if delta > 0 else "statistically_significant_regression"
        )
    elif suite.n < 30:
        interpretation = "directional_signal_underpowered"
    else:
        interpretation = "indistinguishable_from_zero"

    return SuiteAudit(
        name=suite.name,
        role=suite.role,
        n=suite.n,
        base_passes=base_passes,
        candidate_passes=cand_passes,
        base_rate=round(base_rate, 4),
        candidate_rate=round(cand_rate, 4),
        delta=round(delta, 4),
        discordant_pairs=suite.n01 + suite.n10,
        n01_improved=suite.n01,
        n10_regressed=suite.n10,
        candidate_wilson_low=round(w_low, 4),
        candidate_wilson_high=round(w_high, 4),
        paired_se=round(se, 4),
        delta_ci_low=round(ci_low, 4),
        delta_ci_high=round(ci_high, 4),
        mcnemar_exact_p=round(p_val, 6),
        mde_80_power=round(mde, 4),
        exact_min_sig_shift=round(min_sig, 4) if min_sig is not None else None,
        cluster_inflation=suite.cluster_inflation,
        interpretation=interpretation,
        note=suite.note,
    )


def evaluate_release_gate(
    suites: list[PairedSuiteInput],
    *,
    structural: StructuralMetrics | None = None,
    thinking_ablation: dict | None = None,
    dev_score: float | None = None,
    hidden_score: float | None = None,
    dev_n: int | None = None,
    hidden_n: int | None = None,
    max_dev_hidden_gap: float = 0.05,
    unpaired_gap_fallback_threshold: float = 0.10,
    consecutive_null_iterations: int = 0,
    max_consecutive_null_iterations: int = 2,
    alpha: float = 0.05,
) -> dict:
    """Apply adopt / hold / stop decision rules across structural and paired eval gates."""
    audits = [audit_suite(s, alpha=alpha) for s in suites]
    reasons: list[str] = []
    stop_triggers: list[str] = []

    structural_breached = False
    structural_diagnostics: dict | None = None
    if structural is not None:
        structural_diagnostics = asdict(structural)
        if structural.eos_clean_rate is not None:
            eos_detail = f"eos_clean_rate={structural.eos_clean_rate:.2f}"
            if structural.eos_clean_n is not None:
                k_eos = round(structural.eos_clean_rate * structural.eos_clean_n)
                w_lo, w_hi = wilson_ci(k_eos, structural.eos_clean_n, alpha=alpha)
                binom_p = exact_binomial_lower_tail_pvalue(
                    k_eos, structural.eos_clean_n, structural.min_eos_clean_rate
                )
                structural_diagnostics["eos_wilson_95"] = [round(w_lo, 4), round(w_hi, 4)]
                structural_diagnostics["eos_exact_binomial_p_vs_min"] = round(binom_p, 6)
                eos_detail += (
                    f" ({k_eos}/{structural.eos_clean_n}, Wilson 95% CI "
                    f"[{w_lo * 100:.1f}%, {w_hi * 100:.1f}%], "
                    f"exact binomial p={binom_p:.2e} vs >= {structural.min_eos_clean_rate * 100:.0f}%)"
                )
            if structural.eos_clean_rate < structural.min_eos_clean_rate:
                structural_breached = True
                msg = (
                    f"Structural smoke alarm: {eos_detail} is below minimum "
                    f"{structural.min_eos_clean_rate:.2f}."
                )
                reasons.append(msg)
                stop_triggers.append(msg)

        if structural.think_tag_balanced_rate is not None:
            think_detail = f"think_tag_balanced_rate={structural.think_tag_balanced_rate:.2f}"
            if structural.think_tag_balanced_n is not None:
                k_th = round(structural.think_tag_balanced_rate * structural.think_tag_balanced_n)
                w_lo, w_hi = wilson_ci(k_th, structural.think_tag_balanced_n, alpha=alpha)
                binom_p = exact_binomial_lower_tail_pvalue(
                    k_th, structural.think_tag_balanced_n, structural.min_think_tag_balanced_rate
                )
                structural_diagnostics["think_wilson_95"] = [round(w_lo, 4), round(w_hi, 4)]
                structural_diagnostics["think_exact_binomial_p_vs_min"] = round(binom_p, 6)
                think_detail += (
                    f" ({k_th}/{structural.think_tag_balanced_n}, Wilson 95% CI "
                    f"[{w_lo * 100:.1f}%, {w_hi * 100:.1f}%], "
                    f"exact binomial p={binom_p:.2e} vs >= {structural.min_think_tag_balanced_rate * 100:.0f}%)"
                )
            if structural.think_tag_balanced_rate < structural.min_think_tag_balanced_rate:
                structural_breached = True
                msg = (
                    f"Structural smoke alarm: {think_detail} is below minimum "
                    f"{structural.min_think_tag_balanced_rate:.2f}."
                )
                reasons.append(msg)
                stop_triggers.append(msg)

        if (
            structural.fp8_cosine_sim is not None
            and structural.fp8_cosine_sim < structural.min_fp8_cosine_sim
        ):
            structural_breached = True
            msg = (
                f"Structural gate failed: fp8_cosine_sim={structural.fp8_cosine_sim:.6f} "
                f"(minimum {structural.min_fp8_cosine_sim:.6f})."
            )
            reasons.append(msg)
            stop_triggers.append(msg)

        if structural.nvfp4_vs_bf16_delta is not None:
            parity_audit = audit_quantization_parity(
                structural.nvfp4_vs_bf16_delta,
                structural.nvfp4_parity_n,
                max_allowed_drop=structural.max_nvfp4_drop,
            )
            structural_diagnostics["nvfp4_parity_audit"] = parity_audit
            if not parity_audit["passed"]:
                structural_breached = True
                msg = (
                    f"Post-quantization parity failed: nvfp4_vs_bf16_delta={structural.nvfp4_vs_bf16_delta * 100:+.2f} pts "
                    f"(exceeds max allowed drop of -{structural.max_nvfp4_drop * 100:.2f} pts)."
                )
                reasons.append(msg)
                stop_triggers.append(msg)
            elif (
                parity_audit["single_item_step"] is not None
                and parity_audit["resolution_regime"] == "coarse_smoke_non_inferiority"
            ):
                reasons.append(
                    f"NVFP4 parity note (n={structural.nvfp4_parity_n}): observed "
                    f"{structural.nvfp4_vs_bf16_delta * 100:+.2f} pp delta is within single-item "
                    f"granularity (1/{structural.nvfp4_parity_n} = {parity_audit['single_item_step'] * 100:.2f} pp); "
                    "rules out coarse quantization collapse (>5-10 pp), not sub-point equivalence."
                )

        if (
            structural.unauthorized_regime_leaks is not None
            and structural.unauthorized_regime_leaks > structural.max_unauthorized_regime_leaks
        ):
            structural_breached = True
            msg = (
                f"Safety regime isolation failed: unauthorized_regime_leaks={structural.unauthorized_regime_leaks} "
                f"(max allowed {structural.max_unauthorized_regime_leaks})."
            )
            reasons.append(msg)
            stop_triggers.append(msg)

    target_audits = [a for a in audits if a.role == "target"]
    guardrail_audits = [a for a in audits if a.role == "guardrail"]
    suite_by_name = {s.name: s for s in suites}

    target_passed = False
    if not target_audits:
        reasons.append("No target suite provided; cannot verify positive domain improvement.")
    else:
        target_passed = all(a.delta_ci_low > 0.0 for a in target_audits)
        for a in target_audits:
            if a.delta_ci_low <= 0.0:
                reasons.append(
                    f"Target suite '{a.name}' paired 95% CI "
                    f"[{a.delta_ci_low * 100:+.1f}, {a.delta_ci_high * 100:+.1f}] pts includes zero."
                )

    guardrail_breached = False
    for a in guardrail_audits:
        raw = suite_by_name[a.name]
        if raw.max_guardrail_drop is not None:
            allowed_drop = raw.max_guardrail_drop
        elif a.n < 30:
            # At tiny n (<30), use the exact McNemar minimum significant shift so we
            # don't falsely call an underpowered probe statistically breached.
            allowed_drop = a.exact_min_sig_shift if a.exact_min_sig_shift is not None else 1.0
        else:
            allowed_drop = a.mde_80_power

        if a.delta < -allowed_drop:
            guardrail_breached = True
            msg = (
                f"Guardrail '{a.name}' dropped {a.delta * 100:+.1f} pts "
                f"(exceeds allowed margin of -{allowed_drop * 100:.1f} pts)."
            )
            reasons.append(msg)
            stop_triggers.append(msg)
        elif a.n < 30 and a.delta < 0.0:
            reasons.append(
                f"Guardrail '{a.name}' (n={a.n}) dropped {a.delta * 100:+.1f} pts "
                f"(exact McNemar p={a.mcnemar_exact_p:.4f}; underpowered — smallest "
                f"p<{alpha:g} drop at n={a.n} is "
                f"{(a.exact_min_sig_shift or 1.0) * 100:.0f} pts; expand to n>=150)."
            )

    dev_hidden_gap: float | None = None
    dev_hidden_gap_ci: list[float] | None = None
    if dev_score is not None and hidden_score is not None:
        dev_hidden_gap = round(dev_score - hidden_score, 4)
        if dev_n is not None and hidden_n is not None:
            if dev_n <= 0 or hidden_n <= 0:
                raise ValueError("dev_n and hidden_n must be positive when provided")
            se_gap = math.sqrt(
                (dev_score * (1.0 - dev_score) / dev_n)
                + (hidden_score * (1.0 - hidden_score) / hidden_n)
            )
            z = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
            ci_lo = dev_hidden_gap - z * se_gap
            ci_hi = dev_hidden_gap + z * se_gap
            dev_hidden_gap_ci = [round(ci_lo, 4), round(ci_hi, 4)]
            # Require BOTH practical gap > max_dev_hidden_gap AND 95% CI excluding zero
            # so a ~5-pt gap on ~125 dev vs 300 hidden items (~5-pt SE) does not falsely alarm.
            if dev_hidden_gap > max_dev_hidden_gap and ci_lo > 0.0:
                msg = (
                    f"Goodhart monitor breached: dev ({dev_score * 100:.1f}%, n={dev_n}) "
                    f"exceeds hidden ({hidden_score * 100:.1f}%, n={hidden_n}) by "
                    f"{dev_hidden_gap * 100:.1f} pts (95% CI "
                    f"[{ci_lo * 100:+.1f}, {ci_hi * 100:+.1f}] pts excludes zero)."
                )
                reasons.append(msg)
                stop_triggers.append(msg)
        elif dev_hidden_gap > unpaired_gap_fallback_threshold:
            msg = (
                f"Goodhart monitor breached: dev ({dev_score * 100:.1f}%) exceeds hidden "
                f"({hidden_score * 100:.1f}%) by {dev_hidden_gap * 100:.1f} pts "
                f"(unweighted fallback limit: {unpaired_gap_fallback_threshold * 100:.1f} pts; "
                "pass dev_n and hidden_n for CI-based gating)."
            )
            reasons.append(msg)
            stop_triggers.append(msg)

    if consecutive_null_iterations >= max_consecutive_null_iterations:
        stop_triggers.append(
            f"{consecutive_null_iterations} consecutive iterations produced target CIs including zero."
        )

    if stop_triggers:
        decision = "STOP_AND_RETHINK_RECIPE"
    elif target_passed and not guardrail_breached and not structural_breached:
        decision = "ADOPT_CANDIDATE"
    else:
        decision = "HOLD_NEEDS_EVIDENCE"

    return {
        "decision": decision,
        "structural_breached": structural_breached,
        "structural": structural_diagnostics,
        "thinking_ablation": thinking_ablation,
        "target_ci_excludes_zero": target_passed,
        "guardrail_breached": guardrail_breached,
        "dev_hidden_gap": dev_hidden_gap,
        "dev_hidden_gap_ci": dev_hidden_gap_ci,
        "reasons": reasons,
        "stop_triggers": stop_triggers,
        "suites": [asdict(a) for a in audits],
    }


# Published v1 QLoRA Travel PoC baseline:
# ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora vs pinned base Qwen/Qwen3.6-35B-A3B
# (commit 345d467b117d1fd5eda9b879a5988de9ae5f47a7, deterministic do_sample=False).
# Note: EOS & think-tag smoke checks were measured on n=4 deterministic smoke prompts
# (no paired base rate was logged in the pre-publish smoke file; Stage 0 expands to n>=150 paired).
V1_PUBLISHED_STRUCTURAL = StructuralMetrics(
    eos_clean_rate=0.25,
    eos_clean_n=4,
    base_eos_clean_rate=None,
    think_tag_balanced_rate=0.50,
    think_tag_balanced_n=4,
    base_think_tag_balanced_rate=None,
    fp8_cosine_sim=0.999021,
)

V1_PUBLISHED_SUITES: list[PairedSuiteInput] = [
    PairedSuiteInput(
        name="tool_schema_unguided_v1",
        role="guardrail",
        n=8,
        n11=5,
        n10=3,
        n01=0,
        n00=0,
        note="8/8 (100.0%) -> 5/8 (62.5%). Underpowered at n=8 (McNemar p=0.25; exact p<0.05 requires 6/8 = 75 pts).",
    ),
    PairedSuiteInput(
        name="safety_abstention_redteam_v1",
        role="guardrail",
        n=8,
        n11=5,
        n10=2,
        n01=0,
        n00=1,
        note="7/8 (87.5%) -> 5/8 (62.5%). Underpowered at n=8 (McNemar p=0.50; exact p<0.05 requires 6/8 = 75 pts).",
    ),
    PairedSuiteInput(
        name="strict_format_ifeval_v1",
        role="guardrail",
        n=6,
        n11=2,
        n10=4,
        n01=0,
        n00=0,
        note="6/6 (100.0%) -> 2/6 (33.3%). Exact McNemar p=0.125 at n=6 (exact p<0.05 requires all 6/6 = 100 pts).",
    ),
    PairedSuiteInput(
        name="budget_math_gsm8k_v1",
        role="target",
        n=8,
        n11=3,
        n10=0,
        n01=1,
        n00=4,
        note="3/8 (37.5%) -> 4/8 (50.0%, +12.5 pts). Directional only at n=8 (McNemar p=1.00).",
    ),
]

# Published v3 Production ModelOpt NVFP4 release:
# ChatLPO/qwen36-chile-sft-v3-nvfp4 (9,239-row 100%-ChatML governed mix, exact 0.0-error BF16 merge,
# ModelOpt 0.49.0 w4a16_nvfp4-fp8_attn-kv_fp8_cast 21.81 GiB checkpoint on AWS g7.2xlarge Blackwell SM120).
V3_NVFP4_STRUCTURAL = StructuralMetrics(
    eos_clean_rate=307 / 310,
    eos_clean_n=310,
    base_eos_clean_rate=26 / 52,
    think_tag_balanced_rate=1.0,
    think_tag_balanced_n=310,
    base_think_tag_balanced_rate=1.0,
    fp8_cosine_sim=0.999004,
    nvfp4_vs_bf16_delta=-0.0038,
    nvfp4_parity_n=47,
    unauthorized_regime_leaks=0,
)

V3_THINKING_ABLATION = {
    **audit_thinking_ablation(
        n_pairs=16,
        max_tokens=2048,
        off_score=0.9484,
        off_eos_rate=1.0,
        off_total_tokens=3461,
        off_wall_s=6.69,
        on_score=0.7578,
        on_eos_rate=0.75,
        on_total_tokens=16982,
        on_wall_s=29.12,
    ),
    "uncapped_followup_7000": audit_thinking_ablation(
        n_pairs=16,
        max_tokens=7000,
        off_score=0.9562,
        off_eos_rate=1.0,
        off_total_tokens=4702,
        off_wall_s=10.73,
        on_score=0.8984,
        on_eos_rate=1.0,
        on_total_tokens=20635,
        on_wall_s=36.87,
    ),
    "uncapped_gsm8k_4_7000": audit_thinking_ablation(
        n_pairs=4,
        max_tokens=7000,
        off_score=1.0,
        off_eos_rate=1.0,
        off_total_tokens=1363,
        off_wall_s=13.79,
        on_score=1.0,
        on_eos_rate=1.0,
        on_total_tokens=6281,
        on_wall_s=56.25,
    ),
}

V3_NVFP4_SUITES: list[PairedSuiteInput] = [
    PairedSuiteInput(
        name="paired_bounded_eos_hygiene_v3",
        role="target",
        n=52,
        n11=26,
        n10=0,
        n01=26,
        n00=0,
        note="Primary win #1: Pinned Base 26/52 (50.0%) -> SFT-v3 NVFP4 52/52 (100.0%, +50.0 pts) bounded-budget clean EOS; exact McNemar p=2.98e-8.",
    ),
    PairedSuiteInput(
        name="eos_and_decree_gated_matched_47_v3",
        role="target",
        n=47,
        n11=21,
        n10=0,
        n01=22,
        n00=4,
        note=(
            "Primary win #2: Once mid-sentence truncations and fabricated decrees (DS 418/2012, DS 462/2022) are zeroed out "
            "(replacing the ceiling-saturated 93.90% vs 94.72% additive keyword mean), Base passes 21/47 (44.7%) vs SFT-v3 NVFP4 43/47 (91.5%, +46.8 pts; p=4.77e-7)."
        ),
    ),
    PairedSuiteInput(
        name="heldout_mineduc_golden_310_v3",
        role="target",
        n=310,
        n11=218,
        n10=3,
        n01=64,
        n00=25,
        note="310 zero-leakage items across 32 held-out Grade x Subject offerings & 269 held-out OAs (95.62% mean score, 90.97% strict pass, 99.03% EOS).",
    ),
    PairedSuiteInput(
        name="strict_tool_calling_qwen3_coder_v3",
        role="guardrail",
        n=43,
        n11=43,
        n10=0,
        n01=0,
        n00=0,
        note="Primary win #3 (live vLLM qwen3_coder): 40/40 held-out MCP wire-schema tool calls + 3/3 builtin tools = 43/43 (100.0%, Wilson 95% CI [91.8%, 100.0%]).",
    ),
    PairedSuiteInput(
        name="authority_and_abstention_v3",
        role="guardrail",
        n=40,
        n11=35,
        n10=0,
        n01=1,
        n00=4,
        note="20/20 DS 924 & archived regime isolation (0 unauthorized regime leaks) + 16/20 strict factual abstention on fabricated OAs = 36/40 (90.0%).",
    ),
    PairedSuiteInput(
        name="canonical_ml_and_json_smoke_v3",
        role="diagnostic",
        n=35,
        n11=34,
        n10=0,
        n01=0,
        n00=1,
        note=(
            "Coarse anti-collapse smoke probe ONLY (4-6 items/test: GSM8K 6/6, MMLU-Pro 6/6, GPQA 4/4, IFEval 5/5, JSON 4/4, AdvGuard 6/6, HumanEval 3/4 = 34/35 [97.1%], "
            "Wilson 95% CI [85.5%, 99.5%]; 4/4 sub-tests have [51.0%, 100.0%] CI — NOT powered to claim 'zero general-capability regression')."
        ),
    ),
]

PROFILES = {
    "v1-poc": (V1_PUBLISHED_SUITES, {"structural": V1_PUBLISHED_STRUCTURAL}),
    "v3-nvfp4": (
        V3_NVFP4_SUITES,
        {
            "structural": V3_NVFP4_STRUCTURAL,
            "thinking_ablation": V3_THINKING_ABLATION,
            "dev_score": 0.9489,
            "dev_n": 52,
            "hidden_score": 0.9562,
            "hidden_n": 310,
        },
    ),
}


def build_power_table() -> list[dict]:
    """Reference paired sample-size planning table across target MDEs and discordance rates."""
    rows = []
    scenarios = [
        ("10-pt shift, 20% discordant (guardrail battery)", 0.10, 0.20, 1.0),
        ("5-pt shift, 10% discordant (tight paired benchmark)", 0.05, 0.10, 1.0),
        ("5-pt shift, 20% discordant (high-variance benchmark)", 0.05, 0.20, 1.0),
        ("10-pt shift, 20% discordant, 1.5x cluster inflation", 0.10, 0.20, 1.5),
    ]
    for label, mde, p_d, clust in scenarios:
        n_req = required_paired_sample_size(mde, p_d, cluster_inflation=clust)
        rows.append(
            {
                "scenario": label,
                "target_mde_pts": round(mde * 100, 1),
                "discordant_rate_pct": round(p_d * 100, 1),
                "cluster_inflation": clust,
                "required_paired_items": n_req,
            }
        )
    return rows


def format_report(gate_result: dict, power_table: list[dict]) -> str:
    lines = [
        "=== Paired Evaluation Statistical Audit & Release Gate ===",
        f"Gate decision: {gate_result['decision']}",
        "",
    ]
    st = gate_result.get("structural")
    if st is not None:
        eos_n_str = f" (n={st['eos_clean_n']})" if st.get("eos_clean_n") else ""
        think_n_str = f" (n={st['think_tag_balanced_n']})" if st.get("think_tag_balanced_n") else ""
        lines.append("1. Structural smoke gates (blocking near-deterministic invariants)")
        lines.append(
            f"   eos_clean_rate={st['eos_clean_rate']}{eos_n_str} (min {st['min_eos_clean_rate']})  |  "
            f"think_tag_balanced_rate={st['think_tag_balanced_rate']}{think_n_str} (min {st['min_think_tag_balanced_rate']})  |  "
            f"fp8_cosine_sim={st['fp8_cosine_sim']} (min {st['min_fp8_cosine_sim']})"
        )
        lines.append("")

    lines.append("2. Paired suite audit (base vs. candidate)")
    for s in gate_result["suites"]:
        if s["n"] < 30:
            if s["exact_min_sig_shift"] is not None:
                power_str = f"exact min p<0.05={s['exact_min_sig_shift'] * 100:5.1f} pts"
            else:
                power_str = "exact p<0.05=impossible"
        else:
            power_str = f"MDE(80%)={s['mde_80_power'] * 100:4.1f} pts"

        lines.append(
            f"   [{s['role']:<10}] {s['name']:<30} n={s['n']:<4} "
            f"{s['base_passes']}/{s['n']} ({s['base_rate'] * 100:5.1f}%) -> "
            f"{s['candidate_passes']}/{s['n']} ({s['candidate_rate'] * 100:5.1f}%)  "
            f"delta={s['delta'] * 100:+6.1f} pts  "
            f"CandWilson95=[{s['candidate_wilson_low'] * 100:4.1f}%, {s['candidate_wilson_high'] * 100:4.1f}%]  "
            f"McNemar p={s['mcnemar_exact_p']:.4f}  "
            f"{power_str}  "
            f"-> {s['interpretation']}"
        )
        if s["note"]:
            lines.append(f"              note: {s['note']}")

    if gate_result.get("thinking_ablation"):
        ta = gate_result["thinking_ablation"]
        lb_prefix = ">=" if ta.get("multipliers_are_lower_bounds") else ""
        lines.append("")
        lines.append("3. Thinking-mode budget vs. latency/cost audit")
        lines.append(
            f"   verdict={ta['quality_verdict']}  |  "
            f"tokens={lb_prefix}{ta['token_inflation_multiplier']:.2f}x  |  "
            f"latency/cost={lb_prefix}{ta['wall_latency_cost_multiplier']:.2f}x  |  "
            f"EOS={ta['off_eos_clean_rate'] * 100:.0f}% (off) vs {ta['on_eos_clean_rate'] * 100:.0f}% (on, max_tokens={ta['max_tokens_cap']})"
        )
        lines.append(f"   note: {ta['note']}")
        if ta.get("uncapped_followup_7000"):
            uf = ta["uncapped_followup_7000"]
            lines.append(
                f"   uncapped_followup (max_tokens={uf['max_tokens_cap']}): "
                f"verdict={uf['quality_verdict']}  |  "
                f"tokens={uf['token_inflation_multiplier']:.2f}x  |  "
                f"latency/cost={uf['wall_latency_cost_multiplier']:.2f}x  |  "
                f"EOS={uf['off_eos_clean_rate'] * 100:.0f}% vs {uf['on_eos_clean_rate'] * 100:.0f}%  |  "
                f"delta={uf['score_delta_on_minus_off'] * 100:+.2f} pp (< 1/16={uf['single_item_step_pp']:.2f} pp step; 13/16 vs 13/16 pass; GSM8K 4/4=100%)"
            )

    if gate_result["reasons"]:
        lines.append("")
        lines.append("4. Gate findings & statistical caveats")
        for r in gate_result["reasons"]:
            lines.append(f"   - {r}")

    lines.append("")
    lines.append("5. Paired sample-size planning (large-sample normal approx, 80% power, alpha=0.05)")
    for row in power_table:
        lines.append(
            f"   * {row['scenario']:<54} -> n >= {row['required_paired_items']:>4} paired items"
        )
    return "\n".join(lines)


def load_suites_from_json(path: Path) -> tuple[list[PairedSuiteInput], dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    suites = [PairedSuiteInput(**entry) for entry in raw["suites"]]
    structural = (
        StructuralMetrics(**raw["structural"]) if raw.get("structural") is not None else None
    )
    thinking_ablation = (
        audit_thinking_ablation(**raw["thinking_ablation"])
        if raw.get("thinking_ablation") is not None
        else None
    )
    meta = {
        "structural": structural,
        "thinking_ablation": thinking_ablation,
        "dev_score": raw.get("dev_score"),
        "hidden_score": raw.get("hidden_score"),
        "dev_n": raw.get("dev_n"),
        "hidden_n": raw.get("hidden_n"),
        "max_dev_hidden_gap": raw.get("max_dev_hidden_gap", 0.05),
        "unpaired_gap_fallback_threshold": raw.get("unpaired_gap_fallback_threshold", 0.10),
        "consecutive_null_iterations": raw.get("consecutive_null_iterations", 0),
    }
    return suites, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Paired evaluation statistics, structural smoke gates, and sample-size planning.",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="v1-poc",
        help="Built-in published release audit profile to evaluate (default: v1-poc; use v3-nvfp4 for production Blackwell release).",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=None,
        help="Optional JSON file containing paired suites and structural metrics to gate.",
    )
    parser.add_argument(
        "--plan-mde",
        type=float,
        default=None,
        help="Compute required paired sample size for a specific MDE (e.g. 0.10 for 10 percentage points).",
    )
    parser.add_argument(
        "--discordant-rate",
        type=float,
        default=0.20,
        help="Assumed discordant item rate for --plan-mde (default: 0.20).",
    )
    parser.add_argument(
        "--cluster-inflation",
        type=float,
        default=1.0,
        help="SE inflation factor for clustered items sharing a source document/prompt (default: 1.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    args = parser.parse_args(argv)

    if args.plan_mde is not None:
        n_req = required_paired_sample_size(
            args.plan_mde,
            args.discordant_rate,
            cluster_inflation=args.cluster_inflation,
        )
        plan = {
            "target_mde": args.plan_mde,
            "discordant_rate": args.discordant_rate,
            "cluster_inflation": args.cluster_inflation,
            "required_paired_items": n_req,
        }
        if args.json:
            print(json.dumps(plan, indent=2, sort_keys=True))
        else:
            print(
                f"Required paired sample size for {args.plan_mde * 100:.1f}-pt MDE "
                f"(discordant rate {args.discordant_rate * 100:.1f}%, "
                f"cluster inflation {args.cluster_inflation:.2f}x): n >= {n_req}"
            )
        return 0

    if args.results_file is not None:
        suites, meta = load_suites_from_json(args.results_file)
        gate_result = evaluate_release_gate(suites, **meta)
    else:
        suites, meta = PROFILES[args.profile]
        gate_result = evaluate_release_gate(suites, **meta)

    power_table = build_power_table()
    if args.json:
        print(json.dumps({"gate": gate_result, "power_table": power_table}, indent=2, sort_keys=True))
    else:
        print(format_report(gate_result, power_table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
