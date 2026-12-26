"""Unit tests for clean-room Guided Conversations runtime (US20250378320A1 + US20260187355A1)."""

from __future__ import annotations

from guided_conv_eval.runtime import AgendaController, ArtifactStore, ConversationDefinition
from guided_conv_eval.schemas import DOMAIN_REGISTRY, validate_full_artifact, validate_single_field


def test_strict_type_and_format_validation() -> None:
    dom = DOMAIN_REGISTRY["expense_claim"]
    ok, val, err = validate_single_field(dom.model, "amount_usd", "about 500")
    assert not ok and val is None and err is not None

    ok, val, err = validate_single_field(dom.model, "receipt_attached", "yes")
    assert not ok and err is not None

    ok, val, err = validate_single_field(dom.model, "expense_date", "June 8th")
    assert not ok and err is not None

    ok, val, err = validate_single_field(dom.model, "expense_date", "2026-06-08")
    assert ok and val == "2026-06-08" and err is None

    ok, val, err = validate_single_field(dom.model, "cost_center", "CC-AI-402")
    assert ok and val == "CC-AI-402"


def test_claim7_permanent_retry_cap_and_blocked_valid_telemetry() -> None:
    dom = DOMAIN_REGISTRY["clinical_intake"]
    store = ArtifactStore(dom, retry_cap=2, retry_policy="permanent")

    r1 = store.update_field("pain_severity", 12, turn=1)
    assert r1["status"] == "invalid" and r1["failed_attempts"] == 1
    assert "pain_severity" not in store.locked_fields

    r2 = store.update_field("pain_severity", "off the charts", turn=1)
    assert r2["status"] == "inhibited"
    assert "pain_severity" in store.locked_fields

    # On turn 2, user provides valid value 7 — permanent Claim 7 lock blocks it and records telemetry!
    store.on_new_user_turn(2)
    r3 = store.update_field("pain_severity", 7, turn=2)
    assert r3["status"] == "inhibited"
    assert store.values["pain_severity"] is None
    tel = store.telemetry()
    assert tel["blocked_writes_after_lock"] == 1
    assert tel["blocked_valid_writes_after_lock"] == 1


def test_evidence_reset_policy_unlocks_on_new_user_turn() -> None:
    dom = DOMAIN_REGISTRY["clinical_intake"]
    store = ArtifactStore(dom, retry_cap=2, retry_policy="evidence_reset")

    store.update_field("pain_severity", 12, turn=1)
    store.update_field("pain_severity", 15, turn=1)
    assert "pain_severity" in store.locked_fields

    store.on_new_user_turn(2)
    assert "pain_severity" not in store.locked_fields
    r = store.update_field("pain_severity", 7, turn=2)
    assert r["status"] == "valid" and store.values["pain_severity"] == 7


def test_explicit_null_clears_field_without_counting_as_failure() -> None:
    dom = DOMAIN_REGISTRY["incident_triage"]
    store = ArtifactStore(dom, retry_cap=2, retry_policy="permanent")
    assert store.update_field("service_id", "SVC-4182", turn=1)["status"] == "valid"
    assert store.update_field("service_id", None, turn=2)["status"] == "valid"
    assert store.values["service_id"] is None
    assert store.failed_attempts["service_id"] == 0


def test_agenda_controller_detects_over_budget() -> None:
    dom = DOMAIN_REGISTRY["vendor_onboarding"]
    agenda = AgendaController(dom, max_turns=4)
    res = agenda.update(
        current_stage="legal_identity",
        items=[
            {"stage": "legal_identity", "goal": "Get EIN", "estimated_turns": 2, "status": "in_progress"},
            {"stage": "contract_and_security", "goal": "Get SOC2", "estimated_turns": 2, "status": "pending"},
        ],
        current_turn=2,
        missing_fields=["tax_id", "soc2_certified"],
    )
    assert res["status"] == "warning_over_budget"
    assert res["remaining_turns"] == 2
    assert res["pending_estimated_turns"] == 4


def test_prompt_parity_across_all_three_arms() -> None:
    dom = DOMAIN_REGISTRY["incident_triage"]
    defn = ConversationDefinition(domain=dom, max_turns=6)
    p_base = defn.build_system_prompt("baseline")
    p_retry = defn.build_system_prompt("schema_retry")
    p_agenda = defn.build_system_prompt("schema_agenda")
    for rule in dom.policy_rules:
        assert rule in p_base and rule in p_retry and rule in p_agenda
    for f in dom.field_order:
        assert f"`{f}`" in p_base and f"`{f}`" in p_retry and f"`{f}`" in p_agenda
    assert "[Turn k/N]" in p_base and "[Turn k/N]" in p_retry and "[Turn k/N]" in p_agenda


def test_full_artifact_partial_salvage() -> None:
    dom = DOMAIN_REGISTRY["vendor_onboarding"]
    ok, salvaged, errs = validate_full_artifact(
        dom.model, {"tax_id": "84-2910456", "annual_value_usd": "about 50k"}
    )
    assert not ok
    assert salvaged["tax_id"] == "84-2910456"
    assert salvaged["annual_value_usd"] is None
    assert len(errs) >= 1
