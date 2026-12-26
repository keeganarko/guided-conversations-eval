#!/usr/bin/env python3
"""Deterministically generate assets/results.svg and the compact 6-column summary table in README.md
directly from committed results/*_48.jsonl traces.

Pass --check in CI to fail if README.md or assets/results.svg drifts from results/*_48.jsonl.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

from guided_conv_eval.metrics import aggregate_traces

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
README_PATH = ROOT / "README.md"
SVG_PATH = ROOT / "assets" / "results.svg"

MODELS = [
    ("claude-sonnet-5-6", "Claude Sonnet 5.6"),
    ("gemini-3.5-flash", "Gemini 3.5 Flash"),
    ("gpt-4.1", "GPT-4.1"),
    ("gpt-4.1-mini", "GPT-4.1 mini"),
]
ARMS = ["baseline", "schema_retry", "schema_agenda"]


def load_all() -> dict[tuple[str, str], list[dict]]:
    out: dict[tuple[str, str], list[dict]] = {}
    for mid, _ in MODELS:
        for arm in ARMS:
            p = RESULTS_DIR / f"{mid}_{arm}_48.jsonl"
            out[(mid, arm)] = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return out


def render_svg(by_ma: dict[tuple[str, str], list[dict]]) -> str:
    W, H = 820, 355
    # Left panel: Model x Arm Exact Pass (none variant)
    l_x0, l_w = 132, 265
    top = 82
    row_gap = 60
    bar_h = 13

    arm_colors = {
        "baseline": "#94a3b8",
        "schema_retry": "#60a5fa",
        "schema_agenda": "#1d4ed8",
    }

    left_grid = []
    for tick in (0, 25, 50, 75, 100):
        x = l_x0 + (tick / 100.0) * l_w
        left_grid.append(
            f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{top + row_gap * 4 - 12}" stroke="#e6ebf2" stroke-width="1"/>'
            f'<text x="{x:.1f}" y="{top + row_gap * 4 + 6}" text-anchor="middle" font-size="10.5" fill="#64748b">{tick}%</text>'
        )

    left_bars = []
    for idx, (mid, label) in enumerate(MODELS):
        y0 = top + idx * row_gap
        left_bars.append(
            f'<text x="{l_x0 - 10}" y="{y0 + 24}" text-anchor="end" font-size="12" font-weight="600" fill="#0f172a">{label}</text>'
        )
        for j, arm in enumerate(ARMS):
            pct = aggregate_traces(by_ma[(mid, arm)], variant="none")["exact_pass_rate"] * 100.0
            bw = (pct / 100.0) * l_w
            y = y0 + j * (bar_h + 3)
            left_bars.append(
                f'<rect x="{l_x0}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="2.5" fill="{arm_colors[arm]}"/>'
                f'<text x="{l_x0 + bw + 5:.1f}" y="{y + 10.2:.1f}" font-size="10.5" font-weight="600" fill="#1e293b">{pct:.1f}%</text>'
            )

    # Right panel: 2x2 Post-Dialogue Reviewer Factorial (pooled 576 frozen traces)
    all_trs = [dict(t, trial_index=f"{t['model']}_{t['arm']}") for v in by_ma.values() for t in v]
    rev_items = [
        ("none", "No review (raw)", "#0f766e"),
        ("frontier_claim8", "Claim 8 (gpt-4.1)", "#2563eb"),
        ("frontier_placebo", "Placebo (gpt-4.1)", "#60a5fa"),
        ("claim8", "Claim 8 (mini)", "#f59e0b"),
        ("placebo", "Placebo (mini)", "#ef4444"),
    ]
    r_x0, r_w = 575, 195
    r_top = 86
    r_gap = 46

    right_grid = []
    for tick in (70, 80, 90, 100):
        x = r_x0 + ((tick - 70) / 30.0) * r_w
        right_grid.append(
            f'<line x1="{x:.1f}" y1="{r_top - 8}" x2="{x:.1f}" y2="{r_top + r_gap * 5 - 12}" stroke="#e6ebf2" stroke-width="1"/>'
            f'<text x="{x:.1f}" y="{r_top + r_gap * 5 + 6}" text-anchor="middle" font-size="10.5" fill="#64748b">{tick}%</text>'
        )

    right_bars = []
    for idx, (var, label, color) in enumerate(rev_items):
        s = aggregate_traces(all_trs, variant=var)
        pct = s["exact_pass_rate"] * 100.0
        c2n = (s["review_transitions"] or {}).get("correct_to_null", 0)
        sub = "baseline" if var == "none" else f"{c2n} false nulls"
        bw = max(0.0, ((pct - 70.0) / 30.0) * r_w)
        y = r_top + idx * r_gap
        right_bars.append(
            f'<text x="{r_x0 - 10}" y="{y + 11}" text-anchor="end" font-size="11.5" font-weight="600" fill="#0f172a">{label}</text>'
            f'<text x="{r_x0 - 10}" y="{y + 24}" text-anchor="end" font-size="10" fill="#64748b">{sub}</text>'
            f'<rect x="{r_x0}" y="{y + 2}" width="{bw:.1f}" height="18" rx="3" fill="{color}"/>'
            f'<text x="{r_x0 + bw + 6:.1f}" y="{y + 14.5:.1f}" font-size="11" font-weight="600" fill="#0f172a">{pct:.1f}%</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Guided Conversations evaluation results across 4 models, 3 live arms, and 2x2 paired offline reviews">
  <rect width="{W}" height="{H}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>
  <g font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif">
    <text x="22" y="29" font-size="14.5" font-weight="700" fill="#0f172a">A. Live Arms by Model (N=48 scenarios each)</text>
    <rect x="22" y="42" width="10" height="10" rx="2" fill="#94a3b8"/>
    <text x="37" y="51" font-size="11" fill="#475569">baseline</text>
    <rect x="96" y="42" width="10" height="10" rx="2" fill="#60a5fa"/>
    <text x="111" y="51" font-size="11" fill="#475569">schema_retry</text>
    <rect x="195" y="42" width="10" height="10" rx="2" fill="#1d4ed8"/>
    <text x="210" y="51" font-size="11" fill="#475569">schema_agenda</text>
    {''.join(left_grid)}
    {''.join(left_bars)}

    <line x1="436" y1="20" x2="436" y2="{H - 20}" stroke="#e2e8f0" stroke-width="1"/>

    <text x="454" y="29" font-size="14.5" font-weight="700" fill="#0f172a">B. 2×2 Post-Dialogue Review (576 frozen traces)</text>
    <text x="454" y="48" font-size="11" fill="#64748b">Exact pass rate &amp; correct→null false deletions (axis 70–100%)</text>
    {''.join(right_grid)}
    {''.join(right_bars)}
  </g>
</svg>
"""


def render_table(by_ma: dict[tuple[str, str], list[dict]]) -> str:
    lines = [
        "| Model | Arm | Exact Pass (95% CI) | Claim 8 (mini) | Claim 8 (gpt-4.1) | Turns |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for mid, label in MODELS:
        for arm in ARMS:
            trs = by_ma[(mid, arm)]
            sn = aggregate_traces(trs, variant="none")
            sc = aggregate_traces(trs, variant="claim8")
            sf = aggregate_traces(trs, variant="frontier_claim8")
            w = sn["exact_pass_wilson_95"]
            lines.append(
                f"| {label} | `{arm}` | **{sn['exact_pass_rate']*100:.1f}%** ({w[0]*100:.0f}–{w[1]*100:.0f}%) "
                f"| {sc['exact_pass_rate']*100:.1f}% | {sf['exact_pass_rate']*100:.1f}% | {sn['mean_turns']:.2f} |"
            )
    return "\n".join(lines)


def main() -> int:
    check_only = "--check" in sys.argv
    by_ma = load_all()
    svg = render_svg(by_ma)
    table = render_table(by_ma)

    readme = README_PATH.read_text()
    pat = re.compile(r"<!-- RESULTS:START -->[\s\S]*?<!-- RESULTS:END -->")
    if not pat.search(readme):
        raise RuntimeError("README.md missing <!-- RESULTS:START --> ... <!-- RESULTS:END --> markers")
    updated = pat.sub(
        f"<!-- RESULTS:START -->\n![Guided Conversations evaluation chart](./assets/results.svg)\n\n{table}\n<!-- RESULTS:END -->",
        readme,
    )

    if check_only:
        cur_svg = SVG_PATH.read_text() if SVG_PATH.exists() else ""
        if cur_svg != svg or readme != updated:
            print("README.md or assets/results.svg is out of sync with results/*_48.jsonl. Run: uv run python scripts/render_results.py", file=sys.stderr)
            return 1
        print("OK: README.md and assets/results.svg match results/*_48.jsonl.")
        return 0

    SVG_PATH.parent.mkdir(parents=True, exist_ok=True)
    SVG_PATH.write_text(svg)
    README_PATH.write_text(updated)
    print("Updated assets/results.svg and README.md from results/*_48.jsonl.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
