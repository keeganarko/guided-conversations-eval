"""Reproduce the pooled reviewer comparison and source-linked deletion ledger offline."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any

from guided_conv_eval.metrics import (
    _vals_equal,
    compare_paired,
    score_artifact_snapshot,
    select_artifact,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("gpt-4.1-mini", "gpt-4.1", "claude-sonnet-5-6", "gemini-3.5-flash")
ARMS = ("baseline", "schema_retry", "schema_agenda")
REVIEWS = ("placebo", "claim8", "frontier_placebo", "frontier_claim8")
BEGIN = "<!-- pooled-replay:start -->"
END = "<!-- pooled-replay:end -->"


def replay(root: Path) -> str:
    rows: list[dict[str, Any]] = []
    scenarios: set[str] = set()
    versions: set[str] = set()
    fields: list[str] = []
    kinds: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    # Preserve scenario IDs as the independent units. Each model x arm defines
    # one distinct trial within a scenario for the paired comparison routine.
    for trial, (model, arm) in enumerate(product(MODELS, ARMS)):
        name = f"{model}_{arm}_48.jsonl"
        path = root / "results" / name
        ids: set[str] = set()
        for line, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            t = json.loads(raw)
            sid = t["scenario_id"]
            if t["model"] != model or t["arm"] != arm or t["trial_index"] != 0 or sid in ids:
                raise ValueError(f"Duplicate or inconsistent run at {name}:{line}")
            ids.add(sid)
            versions.add(t["dataset_sha256"])
            rows.append({**t, "trial_index": trial})
            original = t["terminal_artifact"]
            truth = t["latent_truth"]
            if len(truth) != 6 or set(original) != set(truth):
                raise ValueError(f"Unexpected original fields at {name}:{line}")
            score = score_artifact_snapshot(t, original)
            counts["none"] += score["exact_artifact_pass"]
            if model == "gpt-4.1-mini":
                counts[arm] += score["exact_artifact_pass"]
                counts[arm + "_disclosed"] += score["disclosed_exact_pass"]
            for variant in REVIEWS:
                after = select_artifact(t, variant)[0]
                if set(after) != set(truth):
                    raise ValueError(f"Missing review fields at {name}:{line}")
                for field, expected in truth.items():
                    if (
                        expected is None
                        or after[field] is not None
                        or not _vals_equal(original[field], expected)
                    ):
                        continue
                    counts[variant + "_deleted"] += 1
                    if variant != "frontier_claim8":
                        continue
                    if type(expected) is int and 0 <= expected < 10:
                        kind = "Single-digit integer"
                    elif type(expected) in (float, int):
                        kind = "Other number"
                    else:
                        kind = "Text" if isinstance(expected, str) else "Other"
                    kinds[kind] += 1
                    link = f"[{model} / {arm} / {line}](../results/{name}#L{line})"
                    verdict = t["reviews"][variant]["field_verdicts"][field]["status"]
                    value = "identifier omitted" if field == "tax_id" else str(expected)
                    fields.append(f"| {link} | `{field}` | {value} | {kind} | `{verdict}` |")
        if len(ids) != 48 or (scenarios and ids != scenarios):
            raise ValueError(f"Scenario mismatch in {name}")
        scenarios = ids
    if len(versions) != 1:
        raise ValueError("The files use different scenario suites")

    lines = [
        BEGIN,
        "",
        f"Across {len(rows)} saved conversations, {counts['none']} forms passed before review. "
        f"The comparisons group repeated observations by the {len(scenarios)} scenarios. "
        "Each row compares the same final forms before and after one review. "
        "The paired bootstrap and sign flips use 2,000 draws and seed 42.",
        "",
        "| Review | Passes | Lost | Rescued | Matching fields cleared | Change (pp) | 95% interval (pp) | Sign-flip p |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in REVIEWS:
        result = compare_paired(rows, rows, variant_a=variant, variant_b="none")
        gained = result["a_wins_b_loses"]
        lost = result["b_wins_a_loses"]
        lo, hi = result["cluster_boot_delta_pp_95"]
        lines.append(
            f"| `{variant}` | {result['both_pass'] + gained} | {lost} | {gained} | "
            f"{counts[variant + '_deleted']} | {result['delta_pp']:+.2f} | "
            f"{lo:.2f} to {hi:.2f} | {result['cluster_signflip_p']:.4f} |"
        )
    lines.extend(
        [
            "",
            "For GPT-4.1 mini as the agent, adding agenda tracking and redirection together "
            f"changed full-form passes from {counts['schema_retry']}/48 to {counts['schema_agenda']}/48. "
            f"Matches to the simulator’s disclosure record were {counts['schema_retry_disclosed']}/48 "
            f"and {counts['schema_agenda_disclosed']}/48 respectively. The simulator record may differ "
            "from the wording of the conversation.",
            "",
            f"GPT-4.1 as the Claim 8 reviewer cleared {len(fields)} matching fields. "
            f"These included {kinds['Single-digit integer']} single-digit integers, "
            f"{kinds['Other number']} other numbers and {kinds['Text']} text values. "
            "Each link points to one saved conversation. A conversation can lose multiple fields. "
            "Verdicts are the reviewer's recorded explanations.",
            "",
            "| Agent / configuration / line | Field | Original | Type | Verdict |",
            "| --- | --- | --- | --- | --- |",
            *fields,
            "",
            END,
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the published replay differs")
    args = parser.parse_args()
    report = replay(ROOT)
    if args.check:
        audit = (ROOT / "docs/AUDIT.md").read_text(encoding="utf-8")
        if audit.count(BEGIN) != 1 or audit.count(END) != 1 or report not in audit:
            raise SystemExit("Pooled results differ from docs/AUDIT.md. Run without --check to inspect.")
    print(report)


if __name__ == "__main__":
    main()
