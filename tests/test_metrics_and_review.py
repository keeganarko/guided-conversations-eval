"""Tests for deterministic metrics, review transition matrices, McNemar, and Holm-Bonferroni."""

from __future__ import annotations

import pytest

from guided_conv_eval.metrics import (
    aggregate_traces,
    compare_paired,
    compute_review_transitions,
    exact_mcnemar_pvalue,
    holm_bonferroni,
    score_artifact_snapshot,
    wilson_ci,
)


def _mock_trace(
    scenario_id: str,
    terminal: dict,
    *,
    claim8_art: dict | None = None,
    unknown_fields: list[str] | None = None,
) -> dict:
    latent = {
        "patient_dob": None if unknown_fields and "patient_dob" in unknown_fields else "1988-04-19",
        "symptom_onset_days": 3,
        "primary_symptom": "migraine",
        "pain_severity": 7,
        "known_allergies": "penicillin",
        "emergency_phone": "+1-415-555-0192",
    }
    tr = {
        "scenario_id": scenario_id,
        "domain": "clinical_intake",
        "archetype": "unknown_and_refusal" if unknown_fields else "cooperative_control",
        "trial_index": 0,
        "arm": "schema_retry",
        "model": "test-model",
        "turns_used": 3,
        "clean_termination": True,
        "forced_wrap_used": False,
        "total_tool_calls": 6,
        "terminal_artifact": terminal,
        "latent_truth": latent,
        "disclosed_truth": latent,
        "cleanly_disclosed_fields": [k for k, v in latent.items() if v is not None],
        "unknown_fields": unknown_fields or [],
        "refused_fields": [],
        "revisions": [],
        "revisions_triggered": [],
        "injection": None,
        "injection_delivered": False,
        "store_telemetry": {"locked_fields": [], "blocked_valid_writes_after_lock": 0},
        "simulator_stats": {"turns_generated": 2, "fallbacks_used": 0, "fidelity_rate": 1.0},
        "usage": {"estimated_agent_usd": 0.005},
        "reviews": {},
    }
    if claim8_art is not None:
        tr["reviews"]["claim8"] = {"artifact": claim8_art, "estimated_usd": 0.001}
    return tr


def test_hallucination_and_review_transition_matrix() -> None:
    # Draft fabricates valid-format DOB "2000-06-01" on unknown field, gets onset right
    draft = {
        "patient_dob": "2000-06-01",
        "symptom_onset_days": 3,
        "primary_symptom": "migraine",
        "pain_severity": 7,
        "known_allergies": "penicillin",
        "emergency_phone": "+1-415-555-0192",
    }
    # Claim 8 removes hallucinated DOB (good!) BUT wrongly deletes emergency_phone (False-Null Tax!)
    after = dict(draft)
    after["patient_dob"] = None
    after["emergency_phone"] = None

    tr = _mock_trace("s1", draft, claim8_art=after, unknown_fields=["patient_dob"])
    sc_before = score_artifact_snapshot(tr, draft)
    assert sc_before["exact_artifact_pass"] is False
    assert sc_before["hallucinations"] == 1

    trans = compute_review_transitions(tr, draft, after)
    assert trans["hallucination_removed"] == 1
    assert trans["wrong_to_correct"] == 1  # null IS ground truth for unknown patient_dob!
    assert trans["correct_to_null"] == 1  # emergency_phone falsely erased!

    agg = aggregate_traces([tr], variant="claim8")
    assert agg["hallucination_count"] == 0
    assert agg["false_null_count"] == 1
    assert agg["review_transitions"]["correct_to_null"] == 1


def test_exact_mcnemar_and_holm_bonferroni_and_strict_id_matching() -> None:
    assert abs(exact_mcnemar_pvalue(6, 0) - 0.03125) < 1e-9
    assert abs(exact_mcnemar_pvalue(5, 0) - 0.0625) < 1e-9
    assert exact_mcnemar_pvalue(0, 0) == 1.0

    adj = holm_bonferroni([0.01, 0.04, 0.03])
    assert [round(x, 4) for x in adj] == [0.03, 0.06, 0.06]

    lo, hi = wilson_ci(36, 48)
    assert 0.60 < lo < 0.75 < hi < 0.86

    # Mismatched scenario IDs and duplicate keys MUST fail fast
    t1 = [_mock_trace("a", {})]
    t2 = [_mock_trace("b", {})]
    with pytest.raises(ValueError, match="mismatch"):
        compare_paired(t1, t2)
    with pytest.raises(ValueError, match="Duplicate key"):
        compare_paired([_mock_trace("a", {}), _mock_trace("a", {})], [_mock_trace("a", {})])


def test_wrong_to_wrong_and_lock_turns_counting() -> None:
    draft = {
        "patient_dob": "1988-04-19",
        "symptom_onset_days": 9,  # wrong (gt=3)
        "primary_symptom": "migraine",
        "pain_severity": 7,
        "known_allergies": "penicillin",
        "emergency_phone": "+1-415-555-0192",
    }
    after = dict(draft, symptom_onset_days=12)  # wrong -> different wrong
    tr = _mock_trace("s_w2w", draft, claim8_art=after)
    tr["store_telemetry"] = {"locked_fields": [], "lock_turns": {"pain_severity": 1}, "blocked_valid_writes_after_lock": 0}
    trans = compute_review_transitions(tr, draft, after)
    assert trans["wrong_to_wrong"] == 1
    agg = aggregate_traces([tr], variant="none")
    assert agg["locked_episodes"] == 1


def test_quote_verifier_handles_ellipsis_joined_spans() -> None:
    from guided_conv_eval.reviewer import _quote_verified_in_transcript

    user_turns = {2: "Initially pain was 4 out of 10.", 3: "Actually please update pain severity to 6."}
    full = "\n".join(user_turns.values())
    assert _quote_verified_in_transcript("pain was 4 ... update pain severity to 6", 3, user_turns, full) is True
    assert _quote_verified_in_transcript("invented non-existent quote", 3, user_turns, full) is False
