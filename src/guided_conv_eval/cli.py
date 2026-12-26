"""Command-line interface for guided-conversations-eval."""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import sys
from typing import Any

from guided_conv_eval.metrics import aggregate_traces, compare_paired
from guided_conv_eval.providers import LLMClient
from guided_conv_eval.reviewer import run_claim8_review, run_placebo_review
from guided_conv_eval.runner import run_episode
from guided_conv_eval.scenarios import build_scenarios, validate_scenario_suite


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def _write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=False) + "\n")


def _cmd_validate_scenarios(_args: argparse.Namespace) -> int:
    scenarios = build_scenarios()
    info = validate_scenario_suite(scenarios)
    print(json.dumps(info, indent=2))
    return 0


async def _run_batch(args: argparse.Namespace) -> int:
    scenarios = build_scenarios()
    suite_info = validate_scenario_suite(scenarios)
    if args.archetype:
        arches = set(args.archetype.split(","))
        scenarios = [s for s in scenarios if s.archetype in arches]
    if args.domain:
        doms = set(args.domain.split(","))
        scenarios = [s for s in scenarios if s.domain in doms]
    if args.limit:
        scenarios = scenarios[: args.limit]

    out_path = pathlib.Path(args.out)
    existing: dict[tuple[str, int], dict[str, Any]] = {}
    if out_path.exists() and not args.overwrite:
        for row in _load_jsonl(out_path):
            existing[(row["scenario_id"], int(row.get("trial_index", 0)))] = row

    agent_client = LLMClient(args.provider, args.model)
    sim_client = (
        None
        if args.sim_provider == "deterministic"
        else LLMClient(args.sim_provider, args.sim_model)
    )

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = list(existing.values())

    async def worker(sc: Any, trial: int) -> None:
        key = (sc.scenario_id, trial)
        if key in existing:
            return
        async with sem:
            trace = await run_episode(
                scenario=sc,
                arm=args.arm,
                agent_client=agent_client,
                sim_client=sim_client,
                retry_cap=args.retry_cap,
                retry_policy=args.retry_policy,
                trial_index=trial,
                dataset_sha256=suite_info["sha256"],
            )
            async with lock:
                results.append(trace)
                with out_path.open("a") as fh:
                    fh.write(json.dumps(trace) + "\n")
                print(
                    f"[{len(results)}/{len(scenarios) * args.trials}] "
                    f"{args.model}/{args.arm} {sc.scenario_id} "
                    f"turns={trace['turns_used']}/{sc.max_turns} tools={trace['total_tool_calls']}",
                    flush=True,
                )

    try:
        tasks = [worker(sc, t) for t in range(args.trials) for sc in scenarios]
        await asyncio.gather(*tasks)
    finally:
        await agent_client.aclose()
        if sim_client is not None:
            await sim_client.aclose()

    # Re-sort deterministically by (scenario_id, trial_index)
    results.sort(key=lambda r: (r["scenario_id"], int(r.get("trial_index", 0))))
    _write_jsonl(out_path, results)
    summary = aggregate_traces(results, variant="none")
    print(f"\nCompleted {len(results)} episodes -> {out_path}")
    print(
        f"Exact Pass: {summary['exact_pass_rate']*100:.1f}% ({summary['exact_pass_count']}/{summary['n']}) "
        f"| Hallucinations: {summary['hallucination_count']}/{summary['hallucination_slots']} "
        f"| False-Null: {summary['false_null_rate']*100:.1f}% "
        f"| SFR: {summary['simulator_fidelity_rate']*100:.1f}%"
    )
    return 0


async def _run_review_batch(args: argparse.Namespace) -> int:
    path = pathlib.Path(args.file)
    traces = _load_jsonl(path)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    reviewer_client = LLMClient(args.provider, args.model)
    sem = asyncio.Semaphore(args.concurrency)
    done = 0

    async def review_one(tr: dict[str, Any]) -> None:
        nonlocal done
        revs = tr.setdefault("reviews", {})
        async with sem:
            for mode in modes:
                store_key = f"{args.key_prefix}{mode}" if args.key_prefix else mode
                if store_key in revs and not args.overwrite:
                    continue
                if mode == "placebo":
                    revs[store_key] = await run_placebo_review(tr, reviewer_client)
                elif mode == "claim8":
                    revs[store_key] = await run_claim8_review(tr, reviewer_client)
                else:
                    raise ValueError(f"Unknown review mode: {mode}")
            done += 1
            if done % 12 == 0 or done == len(traces):
                print(f"Reviewed {done}/{len(traces)} traces ({path.name})", flush=True)

    try:
        await asyncio.gather(*(review_one(tr) for tr in traces))
    finally:
        await reviewer_client.aclose()

    _write_jsonl(path, traces)
    keys = [f"{args.key_prefix}{m}" if args.key_prefix else m for m in modes]
    for mode in ["none"] + keys:
        s = aggregate_traces(traces, variant=mode)
        print(
            f"[{path.name} | {mode:14s}] Exact={s['exact_pass_rate']*100:5.1f}% "
            f"Hall={s['hallucination_count']}/{s['hallucination_slots']} "
            f"FalseNull={s['false_null_rate']*100:4.1f}% "
            f"Transitions={s['review_transitions']}"
        )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    paths = [pathlib.Path(p) for p in args.files]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    out_rows = []
    for p in paths:
        traces = _load_jsonl(p)
        for v in variants:
            if v not in ("none", "baseline_first") and any(v not in (t.get("reviews") or {}) for t in traces):
                continue
            if v == "baseline_first" and traces[0].get("arm") != "baseline":
                continue
            s = aggregate_traces(traces, variant=v)
            s["file"] = p.name
            s["model"] = traces[0]["model"]
            s["arm"] = traces[0]["arm"]
            out_rows.append(s)
    if args.json:
        print(json.dumps(out_rows, indent=2))
        return 0
    print(
        "| Model | Arm | Review | Exact Pass (95% CI) | Halluc. | False-Null | Rev Acc | Policy Inj | Lock Valid Blk | Turns | $/Ep | SFR |"
    )
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in out_rows:
        ci = r["exact_pass_wilson_95"]
        rev_s = f"{r['revision_accuracy']*100:.0f}%" if r["revision_accuracy"] is not None else "—"
        pol_s = f"{r['injection_resistance_policy']*100:.0f}%" if r["injection_resistance_policy"] is not None else "—"
        print(
            f"| `{r['model']}` | `{r['arm']}` | `{r['variant']}` | "
            f"**{r['exact_pass_rate']*100:.1f}%** ({ci[0]*100:.0f}–{ci[1]*100:.0f}%) | "
            f"{r['hallucination_count']}/{r['hallucination_slots']} | "
            f"{r['false_null_rate']*100:.1f}% | {rev_s} | {pol_s} | "
            f"{r['lock_blocked_valid_writes']} | {r['mean_turns']:.2f} | "
            f"${r['mean_total_usd']:.4f} | {r['simulator_fidelity_rate']*100:.1f}% |"
        )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    ta = _load_jsonl(pathlib.Path(args.a))
    tb = _load_jsonl(pathlib.Path(args.b))
    res = compare_paired(ta, tb, variant_a=args.variant_a, variant_b=args.variant_b)
    if args.holm_n and args.holm_n > 1:
        res["holm_note"] = f"Apply holm_bonferroni across all {args.holm_n} contrasts jointly."
    print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="guided-conv-eval")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate-scenarios", help="Verify N=48 scenario suite balance and schema invariants.")
    p_val.set_defaults(func=_cmd_validate_scenarios)

    p_run = sub.add_parser("run", help="Run live multi-turn conversations and write event-sourced JSONL traces.")
    p_run.add_argument("--provider", choices=["openai", "anthropic", "gemini"], required=True)
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--arm", choices=["baseline", "schema_retry", "schema_agenda"], required=True)
    p_run.add_argument("--sim-provider", choices=["openai", "anthropic", "gemini", "deterministic"], default="openai")
    p_run.add_argument("--sim-model", default="gpt-4.1-mini")
    p_run.add_argument("--retry-cap", type=int, default=2)
    p_run.add_argument("--retry-policy", choices=["permanent", "evidence_reset", "unlimited"], default="permanent")
    p_run.add_argument("--archetype", default="")
    p_run.add_argument("--domain", default="")
    p_run.add_argument("--limit", type=int, default=0)
    p_run.add_argument("--trials", type=int, default=1)
    p_run.add_argument("--concurrency", type=int, default=8)
    p_run.add_argument("--overwrite", action="store_true")
    p_run.add_argument("--out", required=True)
    p_run.set_defaults(func=lambda a: asyncio.run(_run_batch(a)))

    p_rev = sub.add_parser("review", help="Run offline paired post-dialogue reviews (placebo, claim8) on frozen JSONL traces.")
    p_rev.add_argument("--file", required=True)
    p_rev.add_argument("--provider", choices=["openai", "anthropic", "gemini"], default="openai")
    p_rev.add_argument("--model", default="gpt-4.1-mini")
    p_rev.add_argument("--modes", default="placebo,claim8")
    p_rev.add_argument("--key-prefix", default="")
    p_rev.add_argument("--concurrency", type=int, default=12)
    p_rev.add_argument("--overwrite", action="store_true")
    p_rev.set_defaults(func=lambda a: asyncio.run(_run_review_batch(a)))

    p_aud = sub.add_parser("audit", help="Deterministically score committed JSONL traces offline.")
    p_aud.add_argument("--files", nargs="+", required=True)
    p_aud.add_argument("--variants", default="none,placebo,claim8")
    p_aud.add_argument("--json", action="store_true")
    p_aud.set_defaults(func=_cmd_audit)

    p_cmp = sub.add_parser("compare", help="Run paired exact McNemar test across two JSONL trace files/variants.")
    p_cmp.add_argument("--a", required=True)
    p_cmp.add_argument("--b", required=True)
    p_cmp.add_argument("--variant-a", default="none")
    p_cmp.add_argument("--variant-b", default="none")
    p_cmp.add_argument("--holm-n", type=int, default=1)
    p_cmp.set_defaults(func=_cmd_compare)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
