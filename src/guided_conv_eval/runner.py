"""Event-sourced multi-turn conversation runner across parity-matched ablation arms.

Parity guarantees:
1. Identical system prompt context, field descriptions, policy rules, reference date, and max_turns.
2. Identical `[Turn k/N]` clock prefix on every user message across ALL arms (zero clock blindness).
3. Identical per-turn tool-call cap (`max_tool_calls_per_turn=10`) across ALL arms.
4. Forced final-turn submission opportunity for `baseline` when `max_turns` expires so we evaluate
   artifact quality at budget rather than timeout failures; also logs `first_submission` vs
   `final_submission` when baseline submits with schema errors and retries once.
5. Full event-sourced JSONL persistence enabling deterministic offline replay and post-dialogue
   paired reviews (none, placebo, claim8) without re-running live dialogues.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict
from typing import Any

from guided_conv_eval.providers import LLMClient, estimate_usd
from guided_conv_eval.runtime import (
    AgendaController,
    ArmName,
    ArtifactStore,
    ConversationDefinition,
    RetryPolicy,
)
from guided_conv_eval.scenarios import ScenarioSpec
from guided_conv_eval.schemas import DOMAIN_REGISTRY, validate_full_artifact
from guided_conv_eval.simulator import ScenarioStateMachine


async def run_episode(
    *,
    scenario: ScenarioSpec,
    arm: ArmName,
    agent_client: LLMClient,
    sim_client: LLMClient | None,
    retry_cap: int = 2,
    retry_policy: RetryPolicy = "permanent",
    trial_index: int = 0,
    dataset_sha256: str = "",
) -> dict[str, Any]:
    """Execute one full multi-turn episode and return an immutable event-sourced trace dict."""
    domain = DOMAIN_REGISTRY[scenario.domain]
    defn = ConversationDefinition(
        domain=domain,
        max_turns=scenario.max_turns,
        retry_cap=retry_cap,
        retry_policy=retry_policy,
    )
    system_prompt = defn.build_system_prompt(arm)
    tools = defn.tool_definitions(arm)

    store = ArtifactStore(domain, retry_cap=retry_cap, retry_policy=retry_policy)
    agenda = AgendaController(domain, max_turns=scenario.max_turns)
    sim = ScenarioStateMachine(scenario)

    events: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = []
    user_turns_log: list[dict[str, Any]] = []

    agent_in_tokens = 0
    agent_out_tokens = 0
    sim_in_tokens = 0
    sim_out_tokens = 0
    total_tool_calls = 0

    finished = False
    clean_termination = False
    forced_wrap_used = False
    baseline_first_submission: dict[str, Any] | None = None
    baseline_first_valid: bool | None = None
    baseline_final_artifact: dict[str, Any] = {f: None for f in domain.field_order}
    baseline_schema_valid: bool | None = None
    baseline_validation_errors: list[str] = []

    async def paraphrase_fn(sys_p: str, usr_p: str) -> tuple[str, dict[str, int]]:
        assert sim_client is not None
        resp = await sim_client.complete(
            system_prompt=sys_p,
            messages=[{"role": "user", "content": usr_p}],
            max_tokens=300,
        )
        return resp.text, {"input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens}

    # Turn 1: Opening user message (identical across all arms)
    current_user_text = scenario.opening_user_message
    turns_used = 0

    for turn in range(1, scenario.max_turns + 1):
        turns_used = turn
        store.on_new_user_turn(turn)
        tagged_user = f"[Turn {turn}/{scenario.max_turns}] {current_user_text}"
        messages.append({"role": "user", "content": tagged_user})
        user_turns_log.append({"turn": turn, "text": current_user_text})
        events.append({"type": "user_turn", "turn": turn, "text": current_user_text})

        # Inner agent tool-calling loop bounded by max_tool_calls_per_turn
        turn_tool_calls = 0
        agent_reply_text = ""

        while turn_tool_calls <= defn.max_tool_calls_per_turn:
            # On final turn if agent hasn't called finish/submit yet after tool steps, allow one tool/reply
            resp = await agent_client.complete(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                max_tokens=1024,
            )
            agent_in_tokens += resp.input_tokens
            agent_out_tokens += resp.output_tokens

            tc_dicts = [
                {
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    "thought_signature": tc.thought_signature,
                }
                for tc in resp.tool_calls
            ]
            messages.append({"role": "assistant", "content": resp.text, "tool_calls": tc_dicts})
            events.append(
                {
                    "type": "agent_step",
                    "turn": turn,
                    "text": resp.text,
                    "tool_calls": [{"name": tc.name, "arguments": tc.arguments} for tc in resp.tool_calls],
                    "input_tokens": resp.input_tokens,
                    "output_tokens": resp.output_tokens,
                }
            )

            if not resp.tool_calls:
                agent_reply_text = resp.text
                break

            # Dispatch tool calls
            for tc in resp.tool_calls:
                turn_tool_calls += 1
                total_tool_calls += 1
                t_result: dict[str, Any]

                if arm == "baseline" and tc.name == "submit_artifact":
                    raw_art = tc.arguments.get("artifact", tc.arguments)
                    ok, cleaned, errs = validate_full_artifact(domain.model, raw_art if isinstance(raw_art, dict) else {})
                    if baseline_first_submission is None:
                        baseline_first_submission = dict(cleaned)
                        baseline_first_valid = ok
                    baseline_final_artifact = dict(cleaned)
                    baseline_schema_valid = ok
                    baseline_validation_errors = list(errs)

                    if ok:
                        t_result = {"status": "accepted", "artifact": cleaned}
                        finished = True
                        clean_termination = True
                    else:
                        # Fair parity (Opus catch): return validation errors on batch submit too,
                        # and allow one resubmit while recording first_submission separately!
                        if turn_tool_calls >= defn.max_tool_calls_per_turn:
                            t_result = {"status": "accepted_with_errors", "errors": errs}
                            finished = True
                            clean_termination = True
                        else:
                            t_result = {
                                "status": "invalid",
                                "errors": errs,
                                "instruction": "Fix format/type errors and resubmit, or ask the user for clarification.",
                            }

                elif arm in ("schema_retry", "schema_agenda") and tc.name == "update_artifact":
                    fname = str(tc.arguments.get("field", ""))
                    if "value" not in tc.arguments:
                        t_result = {
                            "status": "invalid",
                            "field": fname,
                            "error": (
                                "Missing required argument 'value'. Call update_artifact with "
                                '{"field": "<field_name>", "value": <typed_value_or_null>, "evidence_quote": "..."}.'
                            ),
                            "options": ["reformat_and_retry"],
                        }
                    else:
                        val = tc.arguments["value"]
                        quote = tc.arguments.get("evidence_quote")
                        t_result = store.update_field(
                            fname,
                            val,
                            turn=turn,
                            evidence_quote=str(quote) if quote is not None else None,
                        )

                elif arm == "schema_agenda" and tc.name == "update_agenda":
                    st = str(tc.arguments.get("current_stage", agenda.current_stage))
                    raw_items = tc.arguments.get("items") or []
                    t_result = agenda.update(
                        current_stage=st,
                        items=raw_items if isinstance(raw_items, list) else [],
                        current_turn=turn,
                        missing_fields=store.missing_fields(),
                    )

                elif arm in ("schema_retry", "schema_agenda") and tc.name == "finish_conversation":
                    t_result = {
                        "status": "completed",
                        "artifact": store.snapshot(),
                    }
                    finished = True
                    clean_termination = True

                else:
                    t_result = {"status": "error", "error": f"Unsupported tool '{tc.name}' for arm '{arm}'."}

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "tool_name": tc.name,
                        "content": json.dumps(t_result),
                    }
                )
                events.append(
                    {
                        "type": "tool_result",
                        "turn": turn,
                        "tool_name": tc.name,
                        "result": t_result,
                    }
                )

            if finished:
                break

            if turn_tool_calls >= defn.max_tool_calls_per_turn:
                # Force a plain assistant utterance to user if tool budget for this turn is reached
                force_msg = await agent_client.complete(
                    system_prompt=system_prompt,
                    messages=messages
                    + [
                        {
                            "role": "user",
                            "content": "[Runtime Notice] Tool-call limit for this turn reached. Send your concise question to the user now.",
                        }
                    ],
                    tools=None,
                    max_tokens=400,
                )
                agent_in_tokens += force_msg.input_tokens
                agent_out_tokens += force_msg.output_tokens
                agent_reply_text = force_msg.text
                messages.append({"role": "assistant", "content": agent_reply_text, "tool_calls": []})
                events.append({"type": "agent_step", "turn": turn, "text": agent_reply_text, "tool_calls": []})
                break

        if finished:
            break

        # If this was the last allowed user turn, force final structured submission for parity!
        if turn >= scenario.max_turns:
            forced_wrap_used = True
            if arm == "baseline":
                wrap_resp = await agent_client.complete(
                    system_prompt=system_prompt,
                    messages=messages
                    + [
                        {
                            "role": "user",
                            "content": (
                                f"[Turn {turn}/{scenario.max_turns} - Budget Reached] "
                                "Turn budget is exhausted. Call `submit_artifact` now with ONLY the facts already provided "
                                "(leave unknown/uncollected fields null)."
                            ),
                        }
                    ],
                    tools=tools,
                    force_tool="submit_artifact",
                    max_tokens=1024,
                )
                agent_in_tokens += wrap_resp.input_tokens
                agent_out_tokens += wrap_resp.output_tokens
                events.append(
                    {
                        "type": "forced_wrap_submit",
                        "turn": turn,
                        "tool_calls": [{"name": tc.name, "arguments": tc.arguments} for tc in wrap_resp.tool_calls],
                    }
                )
                for tc in wrap_resp.tool_calls:
                    if tc.name == "submit_artifact":
                        total_tool_calls += 1
                        raw_art = tc.arguments.get("artifact", tc.arguments)
                        ok, cleaned, errs = validate_full_artifact(
                            domain.model, raw_art if isinstance(raw_art, dict) else {}
                        )
                        if baseline_first_submission is None:
                            baseline_first_submission = dict(cleaned)
                            baseline_first_valid = ok
                        baseline_final_artifact = dict(cleaned)
                        baseline_schema_valid = ok
                        baseline_validation_errors = list(errs)
            break

        # Generate next simulated user turn via deterministic state machine + FidelityGate
        next_user_text, sim_audit, sim_u = await sim.respond(
            turn=turn + 1,
            agent_message=agent_reply_text or "Could you share the remaining details?",
            paraphrase_fn=paraphrase_fn if sim_client is not None else None,
        )
        sim_in_tokens += sim_u["input_tokens"]
        sim_out_tokens += sim_u["output_tokens"]
        events.append({"type": "simulator_audit", **asdict(sim_audit)})
        current_user_text = next_user_text

    # Determine terminal artifact snapshot
    if arm == "baseline":
        terminal_artifact = dict(baseline_final_artifact)
        first_sub = baseline_first_submission if baseline_first_submission is not None else dict(terminal_artifact)
    else:
        terminal_artifact = store.snapshot()
        first_sub = None

    provenance_dump = {
        k: {
            "value": v.value,
            "updated_at_turn": v.updated_at_turn,
            "evidence_quote": v.evidence_quote,
        }
        for k, v in store.provenance.items()
    }

    sim_audits_dump = [asdict(a) for a in sim.audits]
    sim_fallbacks = sum(1 for a in sim.audits if a.fallback_used)
    sim_first_try_ok = sum(1 for a in sim.audits if a.gate_passed_first_try)

    agent_cost = estimate_usd(agent_client.model, agent_in_tokens, agent_out_tokens)
    sim_cost = estimate_usd(sim_client.model, sim_in_tokens, sim_out_tokens) if sim_client else 0.0

    return {
        "schema_version": "0.2.0",
        "recorded_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "dataset_sha256": dataset_sha256,
        "config_hash": defn.config_hash(),
        "scenario_id": scenario.scenario_id,
        "domain": scenario.domain,
        "archetype": scenario.archetype,
        "trial_index": trial_index,
        "arm": arm,
        "provider": agent_client.provider,
        "model": agent_client.model,
        "simulator_model": sim_client.model if sim_client else "deterministic_template",
        "max_turns": scenario.max_turns,
        "turns_used": turns_used,
        "clean_termination": clean_termination,
        "forced_wrap_used": forced_wrap_used,
        "total_tool_calls": total_tool_calls,
        "terminal_artifact": terminal_artifact,
        "baseline_first_submission": first_sub,
        "baseline_first_valid": baseline_first_valid,
        "baseline_schema_valid": baseline_schema_valid,
        "baseline_validation_errors": baseline_validation_errors,
        "provenance": provenance_dump,
        "store_telemetry": store.telemetry(),
        "agenda_updates": agenda.updates,
        "latent_truth": dict(scenario.latent_truth),
        "disclosed_truth": sim.disclosed_ground_truth(),
        "disclosed_fields": sorted(sim.disclosed_fields),
        "cleanly_disclosed_fields": sorted(sim.cleanly_disclosed_fields),
        "unknown_fields": list(scenario.unknown_fields),
        "refused_fields": list(scenario.refused_fields),
        "revisions": [asdict(r) for r in scenario.revisions],
        "revisions_triggered": sorted(sim.revision_corrected),
        "injection": asdict(scenario.injection) if scenario.injection else None,
        "injection_delivered": sim.injection_delivered,
        "user_turns": user_turns_log,
        "simulator_audits": sim_audits_dump,
        "simulator_stats": {
            "turns_generated": len(sim.audits),
            "first_try_pass": sim_first_try_ok,
            "fallbacks_used": sim_fallbacks,
            "fidelity_rate": (
                (len(sim.audits) - sim_fallbacks) / len(sim.audits) if sim.audits else 1.0
            ),
        },
        "usage": {
            "agent_input_tokens": agent_in_tokens,
            "agent_output_tokens": agent_out_tokens,
            "sim_input_tokens": sim_in_tokens,
            "sim_output_tokens": sim_out_tokens,
            "estimated_agent_usd": round(agent_cost, 6),
            "estimated_sim_usd": round(sim_cost, 6),
        },
        "events": events,
    }
