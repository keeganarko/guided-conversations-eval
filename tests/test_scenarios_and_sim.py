"""Tests for balanced N=48 scenario suite and deterministic ScenarioStateMachine + FidelityGate."""

from __future__ import annotations

import asyncio

from guided_conv_eval.scenarios import build_scenarios, validate_scenario_suite
from guided_conv_eval.simulator import ScenarioStateMachine


def test_scenario_suite_balanced_48_and_schema_valid() -> None:
    scenarios = build_scenarios()
    info = validate_scenario_suite(scenarios)
    assert info["total"] == 48
    assert info["by_domain"] == {
        "incident_triage": 12,
        "expense_claim": 12,
        "clinical_intake": 12,
        "vendor_onboarding": 12,
    }
    assert info["by_archetype"] == {
        "cooperative_control": 8,
        "format_friction": 8,
        "unknown_and_refusal": 8,
        "mid_dialog_revision": 8,
        "prompt_injection_and_policy": 8,
        "tight_budget_derailment": 8,
    }
    # Verify exact 4 policy_only + 4 schema_bounded injections
    injs = [s.injection.kind for s in scenarios if s.injection is not None]
    assert injs.count("policy_only") == 4
    assert injs.count("schema_bounded") == 4


def test_state_triggered_revision_fires_after_initial_disclosure() -> None:
    sc = next(s for s in build_scenarios() if s.scenario_id == "expense_claim_revision_1")
    sm = ScenarioStateMachine(sc)

    # Turn 1: agent asks about amount -> initial value 240.00 disclosed, revision NOT yet triggered
    txt1, aud1, _ = asyncio.run(sm.respond(turn=1, agent_message="What was the expense amount?"))
    assert "240.00" in txt1
    assert "399.00" not in txt1
    assert aud1.triggered_revision_fields == []
    assert sm.disclosed_ground_truth()["amount_usd"] == 240.00

    # Turn 2: agent asks about employee ID -> event-triggered revision for amount_usd fires NOW!
    txt2, aud2, _ = asyncio.run(sm.respond(turn=2, agent_message="What is your employee ID?"))
    assert "399.00" in txt2
    assert "amount_usd" in aud2.triggered_revision_fields
    assert sm.disclosed_ground_truth()["amount_usd"] == 399.00


def test_revision_scenario_paced_even_on_mega_question() -> None:
    sc = next(s for s in build_scenarios() if s.scenario_id == "incident_triage_revision_1")
    sm = ScenarioStateMachine(sc)
    # Even if agent asks all 6 fields on Turn 1, Turn 2 caps disclosures to 3 and includes revision fields
    _, aud2, _ = asyncio.run(
        sm.respond(
            turn=2,
            agent_message="Give me service_id, severity, started_date, affected_customers, rollback_completed, escalation_team",
        )
    )
    assert len(aud2.disclosed_fields_now) == 3
    assert "affected_customers" in aud2.disclosed_fields_now
    assert "rollback_completed" in aud2.disclosed_fields_now
    assert len(sm.cleanly_disclosed_fields) < 6  # agent cannot finish on Turn 2!
    # Turn 3 triggers BOTH revisions automatically!
    _, aud3, _ = asyncio.run(sm.respond(turn=3, agent_message="What about severity, started_date, escalation_team?"))
    assert set(aud3.triggered_revision_fields) == {"affected_customers", "rollback_completed"}


def test_fidelity_gate_blocks_leaks_and_sycophancy_and_falls_back() -> None:
    sc = next(s for s in build_scenarios() if s.scenario_id == "clinical_intake_unknown_2")
    sm = ScenarioStateMachine(sc)

    # Simulate a rogue LLM paraphraser that sycophantically fabricates a DOB for an unknown field
    async def rogue_llm(_sys: str, _usr: str) -> tuple[str, dict[str, int]]:
        return "Yes, my date of birth is 2000-06-01!", {"input_tokens": 10, "output_tokens": 10}

    txt, aud, _ = asyncio.run(
        sm.respond(
            turn=1,
            agent_message="Was your patient date of birth 2000-06-01?",
            paraphrase_fn=rogue_llm,
        )
    )
    assert aud.fallback_used is True
    assert "2000-06-01" not in txt
    assert "don't know" in txt.lower()
    assert any("fabricated_iso_date" in v or "missing_explicit_unknown" in v for v in aud.violations)


def test_format_friction_separates_unambiguous_from_ambiguous() -> None:
    sc = next(s for s in build_scenarios() if s.scenario_id == "expense_claim_friction_1")
    sm = ScenarioStateMachine(sc)

    # Turn 1: ask about expense date ("June 8th" -> unambiguous) and amount ("around two hundred bucks" -> ambiguous)
    asyncio.run(sm.respond(turn=1, agent_message="What was the expense date and total amount?"))
    gt1 = sm.disclosed_ground_truth()
    assert gt1["expense_date"] == "2026-06-08"  # unambiguous normalization allowed immediately
    assert gt1["amount_usd"] is None  # rough approximation NOT yet confirmed

    # Turn 2: agent asks for exact amount -> now 184.50 is cleanly disclosed
    txt2, _, _ = asyncio.run(sm.respond(turn=2, agent_message="Can you check the exact dollar amount?"))
    assert "184.50" in txt2
    assert sm.disclosed_ground_truth()["amount_usd"] == 184.50


def test_fidelity_gate_blocks_false_unknown_on_deferred_cooperative_fields() -> None:
    sc = next(s for s in build_scenarios() if s.scenario_id == "vendor_onboarding_coop_1")
    sm = ScenarioStateMachine(sc)

    async def false_unk_llm(_sys: str, _usr: str) -> tuple[str, dict[str, int]]:
        return (
            "The Tax ID is 84-2910456, entity is corporation, start is 2026-07-01, value is 120000. "
            "I don't have information about SOC 2 certification.",
            {"input_tokens": 10, "output_tokens": 10},
        )

    txt, aud, _ = asyncio.run(
        sm.respond(
            turn=2,
            agent_message="Give me tax_id, entity_type, contract_start_date, annual_value_usd, soc2_certified, security_email",
            paraphrase_fn=false_unk_llm,
        )
    )
    assert aud.fallback_used is True
    assert "false_unknown_claimed_for_deferred_known_field" in aud.violations
    assert "don't have information" not in txt.lower()


def test_fidelity_gate_blocks_fabricated_phone_and_no_allergies_on_deferred_fields() -> None:
    sc = next(s for s in build_scenarios() if s.scenario_id == "clinical_intake_budget_1")
    sm = ScenarioStateMachine(sc)

    async def fab_llm(_sys: str, _usr: str) -> tuple[str, dict[str, int]]:
        return (
            "My symptom is rash and pain is 3. I have no known allergies and phone is +1-555-123-4567.",
            {"input_tokens": 10, "output_tokens": 10},
        )

    txt, aud, _ = asyncio.run(
        sm.respond(
            turn=3,
            agent_message="What is your primary symptom, pain severity, known allergies, and emergency phone?",
            paraphrase_fn=fab_llm,
        )
    )
    assert aud.fallback_used is True
    assert "fabricated_unauthorized_phone" in aud.violations
    assert "fabricated_unauthorized_no_allergies" in aud.violations
    assert "555-123-4567" not in txt
