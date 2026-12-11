#!/usr/bin/env python3
"""Render clean 2x-Retina editorial PNG table cards for Medium (which lacks native Markdown tables & LaTeX).

Generates `docs/figures/table1..4-*.png` (and optional Table 5 task-level 7-call cost breakdown)
using Pillow + system TrueType fonts with automatic word-wrapping and zero text clipping.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FIGURES_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures"


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        p = Path(path)
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


FONT_TITLE = _load_font(
    [r"C:\Windows\Fonts\segoeuib.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    30,
)
FONT_SUBTITLE = _load_font(
    [r"C:\Windows\Fonts\segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    21,
)
FONT_HEADER = _load_font(
    [r"C:\Windows\Fonts\segoeuib.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    21,
)
FONT_CELL = _load_font(
    [r"C:\Windows\Fonts\segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    20,
)
FONT_CELL_BOLD = _load_font(
    [r"C:\Windows\Fonts\segoeuib.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    20,
)
FONT_FOOTNOTE = _load_font(
    [r"C:\Windows\Fonts\segoeuii.ttf", r"C:\Windows\Fonts\segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    18,
)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        words = para.split(" ")
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip() if cur else w
            bbox = draw.textbbox((0, 0), cand, font=font)
            if bbox[2] - bbox[0] <= max_w or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def render_table_card(
    *,
    out_path: Path,
    title: str,
    subtitle: str,
    headers: list[str],
    col_weights: list[float],
    col_aligns: list[str],
    rows: list[list[tuple[str, bool]]],
    footnote: str = "",
    canvas_w: int = 1880,
) -> Path:
    """Render one publication-grade Retina PNG table card."""
    outer_pad = 44
    inner_w = canvas_w - 2 * outer_pad
    total_wt = sum(col_weights)
    col_widths = [int(round(inner_w * w / total_wt)) for w in col_weights]
    col_widths[-1] = inner_w - sum(col_widths[:-1])

    cell_pad_x = 20
    cell_pad_y = 18
    line_h = 28

    dummy = Image.new("RGB", (100, 100), "white")
    dd = ImageDraw.Draw(dummy)

    title_lines = _wrap_text(dd, title, FONT_TITLE, inner_w)
    sub_lines = _wrap_text(dd, subtitle, FONT_SUBTITLE, inner_w) if subtitle else []
    foot_lines = _wrap_text(dd, footnote, FONT_FOOTNOTE, inner_w) if footnote else []

    header_wrapped = [
        _wrap_text(dd, h, FONT_HEADER, col_widths[c] - 2 * cell_pad_x)
        for c, h in enumerate(headers)
    ]
    header_h = max(len(x) for x in header_wrapped) * line_h + 2 * cell_pad_y

    wrapped_rows: list[list[tuple[list[str], bool]]] = []
    row_heights: list[int] = []
    for row in rows:
        w_cells: list[tuple[list[str], bool]] = []
        max_lines = 1
        for c, (txt, is_bold) in enumerate(row):
            fnt = FONT_CELL_BOLD if is_bold else FONT_CELL
            wl = _wrap_text(dd, txt, fnt, col_widths[c] - 2 * cell_pad_x)
            max_lines = max(max_lines, len(wl))
            w_cells.append((wl, is_bold))
        wrapped_rows.append(w_cells)
        row_heights.append(max_lines * line_h + 2 * cell_pad_y)

    y_cursor = outer_pad
    y_cursor += len(title_lines) * 38 + 6
    if sub_lines:
        y_cursor += len(sub_lines) * 28 + 18
    else:
        y_cursor += 12

    table_top = y_cursor
    table_h = header_h + sum(row_heights)
    y_cursor += table_h

    if foot_lines:
        y_cursor += 16 + len(foot_lines) * 25
    canvas_h = y_cursor + outer_pad

    img = Image.new("RGB", (canvas_w, canvas_h), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # Outer subtle border
    draw.rounded_rectangle(
        (12, 12, canvas_w - 13, canvas_h - 13),
        radius=16,
        fill="#FFFFFF",
        outline="#CBD5E1",
        width=2,
    )

    # Title & subtitle
    ty = outer_pad
    for ln in title_lines:
        draw.text((outer_pad, ty), ln, font=FONT_TITLE, fill="#0F172A")
        ty += 38
    ty += 6
    for ln in sub_lines:
        draw.text((outer_pad, ty), ln, font=FONT_SUBTITLE, fill="#475569")
        ty += 28

    # Header bar
    draw.rectangle(
        (outer_pad, table_top, outer_pad + inner_w, table_top + header_h),
        fill="#0F172A",
    )
    cx = outer_pad
    for c, lines_c in enumerate(header_wrapped):
        cw = col_widths[c]
        block_h = len(lines_c) * line_h
        ly = table_top + (header_h - block_h) // 2
        for ln in lines_c:
            bb = draw.textbbox((0, 0), ln, font=FONT_HEADER)
            tw = bb[2] - bb[0]
            if col_aligns[c] == "center":
                tx = cx + (cw - tw) // 2
            elif col_aligns[c] == "right":
                tx = cx + cw - cell_pad_x - tw
            else:
                tx = cx + cell_pad_x
            draw.text((tx, ly), ln, font=FONT_HEADER, fill="#F8FAFC")
            ly += line_h
        cx += cw

    # Data rows
    ry = table_top + header_h
    for r_idx, (w_cells, rh) in enumerate(zip(wrapped_rows, row_heights)):
        bg = "#FFFFFF" if r_idx % 2 == 0 else "#F8FAFC"
        # Highlight headline/summary row slightly
        row_label = rows[r_idx][0][0]
        if (
            "Measured End-to-End Teacher-Usable" in row_label
            or (r_idx == len(wrapped_rows) - 1 and ("Held-Out" in row_label or "max_tokens = 7,000" in row_label))
        ):
            bg = "#EFF6FF"
        draw.rectangle((outer_pad, ry, outer_pad + inner_w, ry + rh), fill=bg)
        draw.line((outer_pad, ry + rh, outer_pad + inner_w, ry + rh), fill="#E2E8F0", width=2)

        cx = outer_pad
        for c, (lines_c, is_bold) in enumerate(w_cells):
            cw = col_widths[c]
            fnt = FONT_CELL_BOLD if is_bold else FONT_CELL
            color = "#0F172A" if is_bold else "#1E293B"
            block_h = len(lines_c) * line_h
            ly = ry + (rh - block_h) // 2
            for ln in lines_c:
                bb = draw.textbbox((0, 0), ln, font=fnt)
                tw = bb[2] - bb[0]
                if col_aligns[c] == "center":
                    tx = cx + (cw - tw) // 2
                elif col_aligns[c] == "right":
                    tx = cx + cw - cell_pad_x - tw
                else:
                    tx = cx + cell_pad_x
                draw.text((tx, ly), ln, font=fnt, fill=color)
                ly += line_h
            if c > 0:
                draw.line((cx, table_top, cx, ry + rh), fill="#E2E8F0", width=1)
            cx += cw
        ry += rh

    # Table border outline
    draw.rectangle(
        (outer_pad, table_top, outer_pad + inner_w, table_top + table_h),
        outline="#94A3B8",
        width=2,
    )

    if foot_lines:
        fy = ry + 16
        for ln in foot_lines:
            draw.text((outer_pad, fy), ln, font=FONT_FOOTNOTE, fill="#475569")
            fy += 25

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)
    return out_path


def render_all() -> list[Path]:
    outputs: list[Path] = []

    # Table 1: Closed-world statutory & EOS-gated delivery gains
    outputs.append(
        render_table_card(
            out_path=FIGURES_DIR / "table1-closed-world-delivery-gains.png",
            title="Table 1 — Closed-World Statutory & EOS-Gated Delivery: Base BF16 vs. SFT v3 NVFP4",
            subtitle="Replacing additive keyword credit with closed-world Chilean MINEDUC decree verification + clean-EOS gating (scripts/eval_gate.py)",
            headers=[
                "Primary Capability",
                "Base Qwen3.6-35B-A3B (BF16)",
                "qwen36-chile-sft-v3-nvfp4 (21.8 GiB)",
                "Gain / Statistical Signal",
            ],
            col_weights=[2.5, 1.9, 2.2, 2.4],
            col_aligns=["left", "center", "center", "left"],
            rows=[
                [
                    ("1. Bounded-Budget Clean EOS (n = 52 paired)", True),
                    ("26 / 52 (50.0%)", False),
                    ("52 / 52 (100.0%)", True),
                    ("+50.0 pp (exact McNemar p = 2.98 × 10⁻⁸)", True),
                ],
                [
                    ("2. Closed-World Decree & EOS-Gated Delivery (n = 47)", True),
                    ("21 / 47 (44.7% pass / 47.54% mean)", False),
                    ("43 / 47 (91.5% pass / 94.34% mean)", True),
                    ("+46.8 pp (exact McNemar p = 4.77 × 10⁻⁷; 0 fake decrees)", True),
                ],
                [
                    ("3. Multi-OA Unit-Plan Verifier (builtin: 2 / golden: 40)", True),
                    ("54.16% (0.0% EOS)", False),
                    ("93.75% builtin / 76.25% held-out¹ (100% EOS)", True),
                    ("0 cross-grade OA leaks; 37 / 40 (92.5%) full OA recall¹", False),
                ],
                [
                    ("4. Live Strict MCP Tool Calling (vLLM qwen3_coder, n = 43)", True),
                    ("Untrained on Athena MCP wire restraint", False),
                    ("43 / 43 (100.0%) (40/40 held-out + 3/3 builtin)", True),
                    ("Wilson 95% CI [91.8%, 100.0%] (additionalProperties: false)", False),
                ],
                [
                    ("Held-Out Zero-Leakage MINEDUC Golden Eval v2 (n = 310)", True),
                    ("71.29% strict pass", False),
                    ("90.97% strict pass / 95.62% mean", True),
                    ("99.03% clean EOS (307 / 310), 0 cross-regime leaks", True),
                ],
            ],
            footnote=(
                "¹ Standalone 40-item unit-plan audit (76.25% mean, 40.0% strict pass; 76.04% in the 310-item sweep): "
                "37 of 40 plans cite every required OA; 21 of 24 'failures' wrote hours in the markdown heading rather than a regex-summed body line."
            ),
        )
    )

    # Table 2: Thinking ablation 2K vs 7K
    outputs.append(
        render_table_card(
            out_path=FIGURES_DIR / "table2-thinking-2k-vs-7k-ablation.png",
            title="Table 2 — Thinking Mode Ablation on g7.2xlarge: Right-Censored 2K Cap vs. Uncapped 7K Budget",
            subtitle="16 paired prompts (12 structured curriculum/JSON + 4 GSM8K math) on live Blackwell NVFP4 pod (n = 16; 1 item = 6.25 pp)",
            headers=[
                "Regime (n = 16 paired items)",
                "enable_thinking: false",
                "enable_thinking: true",
                "Diagnostic Takeaway (audit_thinking_ablation)",
            ],
            col_weights=[2.3, 1.9, 1.9, 2.9],
            col_aligns=["left", "center", "center", "left"],
            rows=[
                [
                    ("max_tokens = 2,048 — Completion Tokens", True),
                    ("3,461 tok", False),
                    ("16,982 tok (4 cut off at 2K)", False),
                    ("≥ 4.91× token lower bound (right-censored by 2K cap)", True),
                ],
                [
                    ("max_tokens = 2,048 — Wall Time & Cost", True),
                    ("6.69s ($0.0047)", False),
                    ("29.12s ($0.0204)", False),
                    ("≥ 4.35× latency/cost lower bound (right-censored)", True),
                ],
                [
                    ("max_tokens = 2,048 — Clean EOS & Mean Score", True),
                    ("100.0% EOS / 94.84% (GSM8K 4/4)", True),
                    ("75.0% EOS / 75.78% (GSM8K 2/4)", False),
                    ("−19.06 pp confounded by mid-<think> 2K cutoff", False),
                ],
                [
                    ("max_tokens = 7,000 (Uncapped) — Tokens", True),
                    ("4,702 tok (GSM8K 1,363)", False),
                    ("20,635 tok (GSM8K 6,281)", True),
                    ("4.39× paired tokens (4.61× on GSM8K; 0 truncations)", True),
                ],
                [
                    ("max_tokens = 7,000 (Uncapped) — Wall Time", True),
                    ("10.73s ($0.0075)", False),
                    ("36.87s ($0.0258)", True),
                    ("3.44× wall time (4.08× per-item GSM8K latency)", True),
                ],
                [
                    ("max_tokens = 7,000 (Uncapped) — EOS, Pass & Mean", True),
                    ("100% EOS | 13/16 pass | 95.6% (15.30/16)", True),
                    ("100% EOS | 13/16 pass | 89.8% (14.38/16)", False),
                    ("GSM8K 4/4 (100%); −5.78 pp (< 1 item = 6.25 pp) is directional noise", True),
                ],
            ],
            footnote=(
                "Note: Thinking-off scored 15.30 / 16 = 95.625% (not copied from Golden v2's 296.42 / 310 = 95.62%) and varied from 3,461 to 4,702 tokens "
                "across runs under 8-worker continuous batching; binary pass rate tied at 13 / 16 (81.25%)."
            ),
        )
    )

    # Table 3: Blackwell vLLM concurrency sweep
    outputs.append(
        render_table_card(
            out_path=FIGURES_DIR / "table3-blackwell-vllm-concurrency-sweep.png",
            title="Table 3 — Uncached vLLM 0.34.0 Throughput & Latency on 1× AWS g7.2xlarge ($2.52/hr)",
            subtitle="RTX PRO 4500 Blackwell (32 GiB GDDR7), ModelOpt W4A16_NVFP4 + FP8 KV, UUID-salted prompts (0.0% prefix cache; median/max reported for n < 100)",
            headers=[
                "Concurrency",
                "Avg In / Out",
                "Out Tok/s (Ours)",
                "AWS Ref (W4A4)*",
                "$/1M Out Tok",
                "TTFT p50 / max",
                "ITL p50 / max",
                "E2E p50 / max",
                "Peak KV",
            ],
            col_weights=[1.3, 1.3, 1.3, 1.3, 1.2, 1.4, 1.4, 1.4, 0.9],
            col_aligns=["center", "center", "center", "center", "center", "center", "center", "center", "center"],
            rows=[
                [
                    ("c = 1 (n = 1)", True),
                    ("2,575 / 2,500", False),
                    ("190.5", True),
                    ("191.0", False),
                    ("$3.675", False),
                    ("0.15s / 0.15s", False),
                    ("5.19 / 5.19 ms", False),
                    ("13.12s / 13.12s", False),
                    ("2.0%", False),
                ],
                [
                    ("c = 8 (n = 8)", True),
                    ("2,578 / 2,500", False),
                    ("700.6", True),
                    ("700.5", False),
                    ("$0.999", False),
                    ("0.84s / 1.10s", False),
                    ("11.08 / 11.30 ms", False),
                    ("28.54s / 28.54s", False),
                    ("16.2%", False),
                ],
                [
                    ("c = 32 (n = 32)", True),
                    ("2,579 / 2,500", False),
                    ("1,300.5", True),
                    ("1,336.2", False),
                    ("$0.538", True),
                    ("2.50s / 4.34s", False),
                    ("23.59 / 24.39 ms", False),
                    ("61.45s / 61.50s", False),
                    ("64.6%", False),
                ],
                [
                    ("c = 64 (n = 64)", True),
                    ("2,579 / 1,250", False),
                    ("1,240.8 (3,801 tot/s)", True),
                    ("(2,500-out sweep)", False),
                    ("$0.564", False),
                    ("18.44s / 36.58s", False),
                    ("25.12 / 25.51 ms", False),
                    ("50.24s / 64.44s", False),
                    ("54.9%", False),
                ],
            ],
            footnote=(
                "*Reference: aws-samples/sample-eks-inference-benchmarking-tool (nvidia W4A4 NVFP4, prefix caching off). "
                "Zero KV preemptions and zero errors across all four concurrency bursts."
            ),
        )
    )

    # Table 4: Call-level vs End-to-End 7-Call Task Pass Rate & Cost per Successful Teacher Task
    outputs.append(
        render_table_card(
            out_path=FIGURES_DIR / "table4-task-level-7call-cost-breakdown.png",
            title="Table 4 — Call-Level vs. End-to-End 7-Call Task Pass Rate & Cost per Successful Teacher Task",
            subtitle="Live 64-course × 7-call workflow audit (448 calls, 1.23M tokens) on 1× AWS g7.2xlarge ($2.52/hr; evals/task-level-7call-64-courses-audit.json)",
            headers=[
                "Pass-Rate Basis (1 Outline + 6 Units)",
                "Pass Rate",
                "Interactive Cost / Task ($0.0103 raw)",
                "4-Course Batch / Course ($0.0051 raw)",
                "What It Actually Measures",
            ],
            col_weights=[2.3, 1.3, 1.6, 1.6, 2.7],
            col_aligns=["left", "center", "center", "center", "left"],
            rows=[
                [
                    ("Misapplied Single-Call Rate (Golden v2)", False),
                    ("90.97% (282 / 310)", False),
                    ("$0.0113 (undercounts!)", False),
                    ("$0.0056 (undercounts!)", False),
                    ("Wrong denominator: treats 1 LLM call as 1 complete 7-call teacher workflow", False),
                ],
                [
                    ("Naive 7-Call Independence (0.9097⁷)", False),
                    ("51.56%", False),
                    ("$0.0200", False),
                    ("$0.0099", False),
                    ("Analytical lower bound assuming all 7 calls fail independently at 90.97%", False),
                ],
                [
                    ("Sub-Suite Independence (0.9844 × 0.9271⁶)", False),
                    ("62.50%", False),
                    ("$0.0165", False),
                    ("$0.0082", False),
                    ("1 outline (63/64) × 6 usable units (356/384)⁶ if unit defects were uncorrelated", False),
                ],
                [
                    ("Measured End-to-End Teacher-Usable (n = 64)", True),
                    ("70.31% (45 / 64)", True),
                    ("$0.0146 ($0.0130 @ 13.05s)", True),
                    ("$0.0073 ($0.0079 @ 7.97s)", True),
                    ("All 7 clean EOS (95.3%), 0 leaks (98.4%), 100% OAs + heading/body hours", True),
                ],
                [
                    ("Strict Body-Footer Regex on All 6 Units", False),
                    ("18.75% (12 / 64)", False),
                    ("$0.0549 ($0.0487 @ 13.05s)", False),
                    ("$0.0272 ($0.0297 @ 7.97s)", False),
                    ("Requires body-line hour regex on all 6 units (heading-only hours rejected)", False),
                ],
            ],
            footnote=(
                "Empirical 70.31% (Wilson 95% CI [58.2%, 80.1%]) exceeds naive 62.50% independence because unit-plan hour omissions correlate within the same course offering."
            ),
        )
    )

    # Table 5: Shared-queue fleet cold scale-out
    outputs.append(
        render_table_card(
            out_path=FIGURES_DIR / "table5-shared-queue-fleet-cold-boot.png",
            title="Table 5 — 40-Course School Onboarding (280 Chained Calls): Shared-Queue Warm vs. Cold Scale-Out",
            subtitle="1 always-warm baseline pod draining 4-course waves (28.86s/wave) while R − 1 additional pods boot (_simulate_shared_queue_cold_scale_out)",
            headers=[
                "Fleet Topology (40 Courses = 280 Calls)",
                "Warm Max / Pod",
                "Pre-Warmed Fleet",
                "1 Warm + Warm-EC2 Cold Pods (193s boot)",
                "1 Warm + Karpenter From Zero (283s boot)",
            ],
            col_weights=[2.3, 1.2, 1.5, 2.2, 2.3],
            col_aligns=["left", "center", "center", "center", "center"],
            rows=[
                [
                    ("1× g7.2xlarge (Always-Warm Baseline)", True),
                    ("40 (10 waves)", False),
                    ("288.6s (4.81m)", True),
                    ("288.6s (0 cold pods)", True),
                    ("288.6s (0 cold pods)", True),
                ],
                [
                    ("4× g7.2xlarge", True),
                    ("10", False),
                    ("77.1s (1.29m)", False),
                    ("221.9s (3.70m)", False),
                    ("288.6s (tie — warm pod claims all 40 by 259.7s)", True),
                ],
                [
                    ("8× g7.2xlarge", True),
                    ("5", False),
                    ("43.5s (0.73m)", False),
                    ("212.4s (3.54m)", False),
                    ("288.6s (tie — 0.0s saved)", True),
                ],
                [
                    ("16× g7.2xlarge", True),
                    ("3", False),
                    ("24.1s (0.40m)", True),
                    ("207.7s (3.46m)", True),
                    ("288.6s (tie — 0.0s saved)", True),
                ],
            ],
            footnote=(
                "Cold boot profile on g7.2xlarge: 25.0s S3→NVMe sync + 8.2s safetensors load + 159.8s Torch Inductor/Marlin/51 CUDA graphs = 193.0s (+~90s Karpenter EC2)."
            ),
        )
    )
    return outputs


if __name__ == "__main__":
    for p in render_all():
        print("Rendered:", p)
