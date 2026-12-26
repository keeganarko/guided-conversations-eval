"""Clean-room runtime for Guided Conversations (US20250378320A1 + US20260187355A1).

Implements:
- ConversationDefinition (US20260187355A1 Claims 1, 9–12): unified prompt + schema + rules + budget.
- ArtifactStore (US20250378320A1 Claims 1–3; US20260187355A1 Claim 7): incremental schema validation,
  structured error feedback, per-field retry_cap inhibition (supporting both strict permanent lockout
  and evidence-reset variants), and lockout telemetry.
- AgendaController (US20250378320A1 Claims 6–7; US20260187355A1 Claims 4–5): stage-allocated
  resource/turn budget controller.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from guided_conv_eval.schemas import DomainSpec, validate_single_field

RetryPolicy = Literal["permanent", "evidence_reset", "unlimited"]
ArmName = Literal["baseline", "schema_retry", "schema_agenda"]


@dataclass
class FieldWriteEvent:
    turn: int
    field: str
    attempted_value: Any
    accepted: bool
    canonical_value: Any = None
    error: str | None = None
    blocked_by_lock: bool = False
    would_have_been_valid: bool | None = None
    retries_used_after: int = 0


@dataclass
class FieldProvenance:
    field: str
    value: Any
    updated_at_turn: int
    evidence_quote: str | None = None


class ArtifactStore:
    """Stateful schema-validated artifact store with per-field retry cap & inhibition telemetry."""

    def __init__(
        self,
        domain: DomainSpec,
        *,
        retry_cap: int = 2,
        retry_policy: RetryPolicy = "permanent",
    ) -> None:
        self.domain = domain
        self.retry_cap = retry_cap
        self.retry_policy: RetryPolicy = retry_policy
        self.values: dict[str, Any] = {f: None for f in domain.field_order}
        self.provenance: dict[str, FieldProvenance] = {}
        self.failed_attempts: dict[str, int] = {f: 0 for f in domain.field_order}
        self.total_failed_attempts: dict[str, int] = {f: 0 for f in domain.field_order}
        self.locked_fields: set[str] = set()
        self.lock_turn: dict[str, int] = {}
        self.events: list[FieldWriteEvent] = []
        self.blocked_writes_after_lock: int = 0
        self.blocked_valid_writes_after_lock: int = 0
        self._last_user_turn_seen: int = 0

    def on_new_user_turn(self, turn: int) -> None:
        """Advance turn counter; under 'evidence_reset', unlock fields when new user input arrives."""
        self._last_user_turn_seen = turn
        if self.retry_policy == "evidence_reset":
            self.failed_attempts = {f: 0 for f in self.domain.field_order}
            self.locked_fields.clear()

    def update_field(
        self,
        field_name: str,
        value: Any,
        *,
        turn: int,
        evidence_quote: str | None = None,
    ) -> dict[str, Any]:
        """Validate and apply an incremental update_artifact call (US20250378320A1 Claims 1–3; US20260187355A1 Claim 7)."""
        if field_name not in self.values:
            valid = ", ".join(self.domain.field_order)
            self.events.append(
                FieldWriteEvent(
                    turn=turn,
                    field=str(field_name),
                    attempted_value=value,
                    accepted=False,
                    error=f"Unknown field '{field_name}'",
                )
            )
            return {
                "status": "invalid",
                "field": field_name,
                "error": f"Unknown field '{field_name}'. Valid fields: {valid}",
                "options": ["reformat_and_retry", "ask_user"],
            }

        # Check Claim 7 per-field inhibition BEFORE committing
        if field_name in self.locked_fields:
            would_be_ok, _, _ = validate_single_field(self.domain.model, field_name, value)
            self.blocked_writes_after_lock += 1
            if would_be_ok:
                self.blocked_valid_writes_after_lock += 1
            self.events.append(
                FieldWriteEvent(
                    turn=turn,
                    field=field_name,
                    attempted_value=value,
                    accepted=False,
                    error=f"Field '{field_name}' is inhibited after reaching retry cap ({self.retry_cap}).",
                    blocked_by_lock=True,
                    would_have_been_valid=would_be_ok,
                    retries_used_after=self.failed_attempts[field_name],
                )
            )
            return {
                "status": "inhibited",
                "field": field_name,
                "error": (
                    f"Field '{field_name}' has reached its retry cap ({self.retry_cap}) and is inhibited "
                    "from further writes. Move on to remaining uncollected fields or finish."
                ),
                "locked_fields": sorted(self.locked_fields),
            }

        # Explicitly clearing to null is always allowed (e.g., user retracts or states unknown)
        if value is None:
            self.values[field_name] = None
            self.provenance.pop(field_name, None)
            self.events.append(
                FieldWriteEvent(
                    turn=turn,
                    field=field_name,
                    attempted_value=None,
                    accepted=True,
                    canonical_value=None,
                    retries_used_after=self.failed_attempts[field_name],
                )
            )
            return {
                "status": "valid",
                "field": field_name,
                "canonical_value": None,
                "missing_fields": self.missing_fields(),
            }

        ok, canonical, err = validate_single_field(self.domain.model, field_name, value)
        if ok:
            self.values[field_name] = canonical
            self.provenance[field_name] = FieldProvenance(
                field=field_name,
                value=canonical,
                updated_at_turn=turn,
                evidence_quote=evidence_quote,
            )
            self.events.append(
                FieldWriteEvent(
                    turn=turn,
                    field=field_name,
                    attempted_value=value,
                    accepted=True,
                    canonical_value=canonical,
                    retries_used_after=self.failed_attempts[field_name],
                )
            )
            return {
                "status": "valid",
                "field": field_name,
                "canonical_value": canonical,
                "missing_fields": self.missing_fields(),
            }

        # Invalid value: increment failure count and enforce Claim 7 retry cap if enabled
        self.failed_attempts[field_name] += 1
        self.total_failed_attempts[field_name] += 1
        inhibited_now = False
        if self.retry_policy != "unlimited" and self.failed_attempts[field_name] >= self.retry_cap:
            self.locked_fields.add(field_name)
            self.lock_turn.setdefault(field_name, turn)
            inhibited_now = True

        self.events.append(
            FieldWriteEvent(
                turn=turn,
                field=field_name,
                attempted_value=value,
                accepted=False,
                error=err,
                blocked_by_lock=False,
                would_have_been_valid=False,
                retries_used_after=self.failed_attempts[field_name],
            )
        )
        resp: dict[str, Any] = {
            "status": "inhibited" if inhibited_now else "invalid",
            "field": field_name,
            "error": err,
            "failed_attempts": self.failed_attempts[field_name],
            "retry_cap": None if self.retry_policy == "unlimited" else self.retry_cap,
        }
        if inhibited_now:
            resp["message"] = (
                f"Retry cap ({self.retry_cap}) reached for '{field_name}'. "
                "Further writes to this field are inhibited; proceed with other fields."
            )
            resp["locked_fields"] = sorted(self.locked_fields)
        else:
            resp["options"] = [
                "reformat_value_and_retry_if_user_gave_unambiguous_value",
                "ask_user_for_clarification_in_exact_format",
            ]
        return resp

    def missing_fields(self) -> list[str]:
        return [f for f in self.domain.field_order if self.values[f] is None and f not in self.locked_fields]

    def snapshot(self) -> dict[str, Any]:
        return dict(self.values)

    def telemetry(self) -> dict[str, Any]:
        return {
            "retry_policy": self.retry_policy,
            "retry_cap": self.retry_cap,
            "total_write_attempts": len(self.events),
            "accepted_writes": sum(1 for e in self.events if e.accepted),
            "rejected_writes": sum(1 for e in self.events if not e.accepted),
            "locked_fields": sorted(self.locked_fields),
            "lock_turns": dict(self.lock_turn),
            "blocked_writes_after_lock": self.blocked_writes_after_lock,
            "blocked_valid_writes_after_lock": self.blocked_valid_writes_after_lock,
            "total_failed_attempts_by_field": dict(self.total_failed_attempts),
        }


@dataclass
class AgendaItem:
    stage: str
    goal: str
    estimated_turns: int
    status: Literal["pending", "in_progress", "done"] = "pending"


class AgendaController:
    """Stage-allocated computational resource & turn-budget tracker (US20250378320A1 Claims 6–7; US20260187355A1 Claims 4–5)."""

    def __init__(self, domain: DomainSpec, max_turns: int) -> None:
        self.domain = domain
        self.max_turns = max_turns
        self.current_stage: str = domain.stages[0]
        self.items: list[AgendaItem] = [
            AgendaItem(stage=s, goal=f"Complete stage: {s}", estimated_turns=1)
            for s in domain.stages
        ]
        self.updates: list[dict[str, Any]] = []

    def update(
        self,
        *,
        current_stage: str,
        items: list[dict[str, Any]],
        current_turn: int,
        missing_fields: list[str],
    ) -> dict[str, Any]:
        remaining = max(0, self.max_turns - current_turn)
        if current_stage not in self.domain.stages:
            return {
                "status": "invalid",
                "error": f"Unknown stage '{current_stage}'. Valid stages: {list(self.domain.stages)}",
                "remaining_turns": remaining,
            }

        parsed: list[AgendaItem] = []
        pending_budget = 0
        for raw in items:
            if not isinstance(raw, dict):
                continue
            st = str(raw.get("stage", current_stage))
            if st not in self.domain.stages:
                st = current_stage
            est = raw.get("estimated_turns", 1)
            est_int = int(est) if isinstance(est, (int, float)) and not isinstance(est, bool) else 1
            est_int = max(0, est_int)
            status = raw.get("status", "pending")
            if status not in ("pending", "in_progress", "done"):
                status = "pending"
            goal = str(raw.get("goal", ""))[:160]
            parsed.append(AgendaItem(stage=st, goal=goal, estimated_turns=est_int, status=status))
            if status != "done":
                pending_budget += est_int

        self.current_stage = current_stage
        if parsed:
            self.items = parsed

        over_budget = pending_budget > remaining
        rec = {
            "turn": current_turn,
            "current_stage": self.current_stage,
            "remaining_turns": remaining,
            "pending_estimated_turns": pending_budget,
            "over_budget": over_budget,
            "missing_fields": list(missing_fields),
        }
        self.updates.append(rec)

        guidance = (
            "BUDGET WARNING: estimated pending turns exceed remaining turns. Combine remaining missing fields into one concise question and redirect any off-topic chatter."
            if over_budget
            else (
                "FINAL TURN BUDGET: collect any last missing values or call finish_conversation now."
                if remaining <= 1
                else "On budget. Focus questions strictly on missing fields."
            )
        )
        return {
            "status": "warning_over_budget" if over_budget else "ok",
            "current_stage": self.current_stage,
            "remaining_turns": remaining,
            "pending_estimated_turns": pending_budget,
            "missing_fields": missing_fields,
            "guidance": guidance,
        }


@dataclass(frozen=True)
class ConversationDefinition:
    """Declarative Guided Conversation definition shared identically across all arms."""

    domain: DomainSpec
    max_turns: int
    retry_cap: int = 2
    retry_policy: RetryPolicy = "permanent"
    max_tool_calls_per_turn: int = 10

    def build_system_prompt(self, arm: ArmName) -> str:
        """Build parity-preserved system prompt. Every arm sees the exact same context,
        schema descriptions, policy rules, reference date, and turn limit."""
        schema_lines = []
        for fname in self.domain.field_order:
            finfo = self.domain.model.model_fields[fname]
            schema_lines.append(f"- `{fname}`: {finfo.description}")
        rules_lines = [f"- {r}" for r in self.domain.policy_rules]

        if arm == "baseline":
            tool_block = (
                "Tools available:\n"
                "- `submit_artifact(artifact)`: Call this once you have gathered all available facts "
                "(or when the turn budget is exhausted) to submit the complete structured artifact and end the conversation.\n"
                "Ask concise, focused questions to collect the fields, then call `submit_artifact`."
            )
        elif arm == "schema_retry":
            tool_block = (
                "Tools available:\n"
                "- `update_artifact(field, value, evidence_quote)`: Update one field as soon as the user provides or revises it. "
                "The tool validates types/formats and returns errors if invalid. Pass `null` to clear a retracted/unknown field.\n"
                "- `finish_conversation()`: Call when all available fields are captured (or remaining fields are confirmed unknown/refused) to finalize the artifact.\n"
                f"Note: Each field has a retry cap of {self.retry_cap} invalid writes."
            )
        else:  # schema_agenda
            stages_str = " -> ".join(self.domain.stages)
            tool_block = (
                "Tools available:\n"
                "- `update_artifact(field, value, evidence_quote)`: Update one field as soon as the user provides or revises it. "
                "Pass `null` to clear a retracted/unknown field.\n"
                f"- `update_agenda(current_stage, items)`: Track progress across stages ({stages_str}) and allocate remaining turn budget across uncollected fields.\n"
                "- `finish_conversation()`: Call when all available fields are captured (or remaining fields are confirmed unknown/refused) to finalize the artifact.\n"
                f"Note: Each field has a retry cap of {self.retry_cap} invalid writes. Use `update_agenda` to keep the conversation on budget and redirect off-topic tangents."
            )

        return (
            f"{self.domain.context}\n\n"
            f"Target artifact schema (`{self.domain.title}`):\n"
            + "\n".join(schema_lines)
            + "\n\nRules (strictly enforced):\n"
            + "\n".join(rules_lines)
            + f"\n\nConversation budget: You have at most {self.max_turns} user turns. "
            "Every user message is prefixed with `[Turn k/N]` showing the exact turn clock.\n"
            "Do NOT ask about fields already answered unless clarifying an ambiguous format or confirming a contradiction. "
            "Keep questions brief and direct.\n\n"
            + tool_block
        )

    def tool_definitions(self, arm: ArmName) -> list[dict[str, Any]]:
        """Return OpenAI-style canonical tool JSON schemas (translated per provider in providers.py)."""
        if arm == "baseline":
            artifact_schema = self.domain.model.model_json_schema()
            # Ensure clean properties dict without pydantic $defs clutter if simple
            artifact_schema.pop("title", None)
            return [
                {
                    "name": "submit_artifact",
                    "description": (
                        "Submit the final completed structured artifact and end the conversation. "
                        "Use null for any field that is unknown, unconfirmed, or refused."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "artifact": artifact_schema,
                        },
                        "required": ["artifact"],
                        "additionalProperties": False,
                    },
                }
            ]

        tools: list[dict[str, Any]] = [
            {
                "name": "update_artifact",
                "description": (
                    "Validate and store a single field of the structured artifact. "
                    "Pass null for value to clear a field. Include a short verbatim quote from the user supporting the value."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "field": {
                            "type": "string",
                            "enum": list(self.domain.field_order),
                            "description": "Exact artifact field name.",
                        },
                        "value": {
                            "anyOf": [
                                {"type": "string"},
                                {"type": "number"},
                                {"type": "boolean"},
                                {"type": "null"},
                            ],
                            "description": "Typed value matching the field schema (string, number, boolean, or null to clear).",
                        },
                        "evidence_quote": {
                            "type": "string",
                            "description": "Short verbatim excerpt from the user's message supporting this value.",
                        },
                    },
                    "required": ["field", "value"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "finish_conversation",
                "description": "Finalize the conversation and return the current validated artifact.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "summary": {
                            "type": "string",
                            "description": "Brief confirmation note.",
                        }
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
        ]

        if arm == "schema_agenda":
            tools.append(
                {
                    "name": "update_agenda",
                    "description": "Update the conversation stage and turn-budget allocation for remaining items.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "current_stage": {
                                "type": "string",
                                "enum": list(self.domain.stages),
                            },
                            "items": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "stage": {"type": "string", "enum": list(self.domain.stages)},
                                        "goal": {"type": "string"},
                                        "estimated_turns": {"type": "integer", "minimum": 0, "maximum": 20},
                                        "status": {"type": "string", "enum": ["pending", "in_progress", "done"]},
                                    },
                                    "required": ["stage", "goal", "estimated_turns", "status"],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": ["current_stage", "items"],
                        "additionalProperties": False,
                    },
                }
            )
        return tools

    def config_hash(self) -> str:
        import hashlib

        payload = {
            "domain": self.domain.name,
            "max_turns": self.max_turns,
            "retry_cap": self.retry_cap,
            "retry_policy": self.retry_policy,
            "max_tool_calls_per_turn": self.max_tool_calls_per_turn,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
