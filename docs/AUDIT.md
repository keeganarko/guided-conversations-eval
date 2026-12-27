# Audit Notes, Methodology & Full Ablations

Full statistical tables, parity disclosures, false-null re-adjudication, and sensitivity ablations for the **776 live multi-turn conversations** (`576` main + `128` retry-cap sweep + `72` cross-family simulator check) and **2,304 paired offline reviews** (`2,880` scored artifacts on the main suite) committed in [`results/`](../results/) (recorded 2026-12-26; dataset `sha256: 7ff8726ec4f7`).

## 1. Experimental Design & Parity Disclosures

All three live arms receive the same domain context, field descriptions, schema types/formats, policy rules, reference date (`2026-06-15`), global turn cap (`max_turns`), per-turn tool cap (`10`), and `[Turn k/N]` user clock prefix. Important parity caveats are disclosed explicitly:

1. **`baseline`:** Single batch `submit_artifact(artifact)` tool using the identical Pydantic JSON Schema (returning validation feedback on invalid batch calls), plus a **forced final-turn `submit_artifact` call** when `max_turns` expires (preventing timeout confounds; incremental arms instead persist validated fields turn by turn).
2. **`schema_retry` (`US20250378320A1` Claims 1–3; `US20260187355A1` Claim 7):** Incremental `update_artifact(field, value, evidence_quote)` + strict Pydantic validation + per-field permanent `retry_cap = 2` inhibition + `finish_conversation()`. Note: `baseline → schema_retry` bundles submission granularity, per-field state memory, and retry caps.
3. **`schema_agenda` (+ `US20250378320A1` Claims 6–7; `US20260187355A1` Claim 5):** **Agenda intervention bundle** combining `update_agenda(current_stage, items)` (advisory budget warnings and missing-field tracking) with an explicit prompt instruction to *"use `update_agenda` to keep the conversation on budget and redirect off-topic tangents."* Because `tight_budget_derailment` accounts for 6 of `gpt-4.1-mini`'s 11 net wins over `schema_retry`, we attribute this lift to the bundled agenda intervention rather than isolated budget arithmetic.
4. **Offline 2×2 Post-Dialogue Review Factorial (call-matched controls, not token/compute-matched):** Applied on identical frozen terminal traces with zero ground-truth access:
   - `placebo` (`gpt-4.1-mini`, `max_tokens=900`) and `frontier_placebo` (`gpt-4.1`, `max_tokens=900`): generic *"double-check the draft against the transcript"* call.
   - `claim8` (`gpt-4.1-mini`, `max_tokens=1500`) and `frontier_claim8` (`gpt-4.1`, `max_tokens=1500`): structured Claim 8 audit with lexical substring quote checks over the full transcript (`_quote_verified_in_transcript` verifies substring existence in the transcript, not semantic entailment, and deletions do not require verified quotes).

## 2. Clean 2×2 Reviewer Factorial (576 Frozen Traces, 48 Scenario Clusters)

### Full Model × Arm × Review Table (n = 48 scenarios per row, 95% Wilson CI)

| Model | Arm | None (95% Wilson CI) | Placebo (mini) | Placebo (gpt-4.1) | Claim 8 (mini) | Claim 8 (gpt-4.1) | Halluc. (None→C8) | Turns | $/Ep |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `claude-sonnet-5-6` | `baseline` | **97.9%** (89–100%) | 91.7% | 95.8% | 91.7% | 95.8% | 0→0/17 | 3.52 | $0.0282 |
| `claude-sonnet-5-6` | `schema_retry` | **97.9%** (89–100%) | 91.7% | 95.8% | 93.8% | 95.8% | 0→0/17 | 3.50 | $0.0593 |
| `claude-sonnet-5-6` | `schema_agenda` | **100.0%** (93–100%) | 85.4% | 97.9% | 93.8% | **100.0%** | 0→0/17 | 3.88 | $0.0768 |
| `gemini-3.5-flash` | `baseline` | **95.8%** (86–99%) | 87.5% | 89.6% | 95.8% | 95.8% | 0→0/17 | 3.46 | $0.0008 |
| `gemini-3.5-flash` | `schema_retry` | **97.9%** (89–100%) | 85.4% | 95.8% | 87.5% | **97.9%** | 0→0/17 | 3.48 | $0.0018 |
| `gemini-3.5-flash` | `schema_agenda` | **97.9%** (89–100%) | 87.5% | 93.8% | 91.7% | 93.8% | 0→0/17 | 3.56 | $0.0038 |
| `gpt-4.1` | `baseline` | **93.8%** (83–98%) | 89.6% | 91.7% | 81.2% | 91.7% | 0→0/17 | 4.73 | $0.0109 |
| `gpt-4.1` | `schema_retry` | **91.7%** (80–97%) | 85.4% | 93.8% | 87.5% | 91.7% | 0→0/17 | 4.73 | $0.0229 |
| `gpt-4.1` | `schema_agenda` | **93.8%** (83–98%) | 89.6% | 93.8% | 93.8% | 91.7% | 0→0/17 | 3.79 | $0.0274 |
| `gpt-4.1-mini` | `baseline` | **75.0%** (61–85%) | 66.7% | 70.8% | 64.6% | 72.9% | 0→0/17 | 6.06 | $0.0028 |
| `gpt-4.1-mini` | `schema_retry` | **66.7%** (53–78%) | 64.6% | 66.7% | 66.7% | 66.7% | 0→0/17 | 6.23 | $0.0059 |
| `gpt-4.1-mini` | `schema_agenda` | **89.6%** (78–95%) | 85.4% | **91.7%** | **91.7%** | 89.6% | **1→0/17** | 4.90 | $0.0070 |

### Exact matches before and after review

A form passes when every field matches the [expected values for that scenario](../src/guided_conv_eval/metrics.py#L28-L57). The same 576 conversations produced 527 passing forms without review and 499 with the GPT-4.1 mini `claim8` review. This comparison covers 48 distinct scenarios.

All pooled review CIs and p-values use **scenario-clustered paired bootstrap (`B = 2,000`) and two-sided paired cluster sign-flip permutation** over the `48` independent scenario clusters (avoiding pseudo-replicated McNemar across repeated scenarios).

| Review Variant | Exact Pass (n=576) | Delta vs `none` (95% Cluster CI) | Cluster Sign-Flip `p` | Halluc. | False-Null Rate | `wrong→correct` | `wrong→null` | `correct→null` | `correct→wrong` | `null→correct` | `null→wrong` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | **91.5%** (527) | — | — | 1/204 | 0.28% | — | — | — | — | — | — |
| `placebo` (`gpt-4.1-mini`) | 84.2% (485) | **-7.29 pp** (`[-12.2, -3.1]`) | **`0.0010`** | 2/204 | 2.04% | 1 | 0 | **60** | 0 | 4 | 2 |
| `claim8` (`gpt-4.1-mini`) | 86.6% (499) | **-4.86 pp** (`[-7.8, -2.3]`) | **`0.0010`** | **0/204** | 1.67% | 1 | 10 | **45** | 1 | 2 | 0 |
| `frontier_placebo` (`gpt-4.1`) | 89.8% (517) | `-1.74 pp` (`[-4.2, +0.2]`) | `0.2619` | **0/204** | 0.69% | 1 | 2 | **17** | 0 | 4 | 0 |
| `frontier_claim8` (`gpt-4.1`) | **90.3%** (520) | `-1.22 pp` (`[-2.4, 0.0]`) | `0.1289` | **0/204** | 0.79% | 1 | 10 | **17** | **0** | 2 | 0 |

### Like-for-Like 2×2 Effects (Scenario-Clustered over 48 Scenarios)
- **Reviewer model at placebo protocol** (`frontier_placebo` vs `placebo`): **+5.56 pp** (`[+2.26, +9.38]`, **`cluster_p = 0.0015`**, `36:4`).
- **Reviewer model at Claim 8 protocol** (`frontier_claim8` vs `claim8`): **+3.65 pp** (`[+1.22, +6.25]`, **`cluster_p = 0.0075`**, `25:4`).
- **Protocol at mini tier** (`claim8` vs `placebo`): `+2.43 pp` (`[-2.60, +8.33]`, `cluster_p = 0.4363`, `40:26`).
- **Protocol at frontier tier** (`frontier_claim8` vs `frontier_placebo`): `+0.52 pp` (`[-1.56, +3.30]`, `cluster_p = 0.8116`, `12:9`).

### Re-Adjudication of All `correct→null` Deletions (Simulator Hedging vs. Pure Over-Deletion)

Auditing every `correct→null` deletion against the user's transcript separates simulator paraphraser hedging (`"about three days ago"` on exact integer `3`) from pure reviewer over-deletion of verbatim exact facts:

| Review Variant | Total `correct→null` | Triggered by Simulator Hedge | Pure Reviewer Over-Deletion | Example Pure Over-Deletion |
|---|---:|---:|---:|---|
| `placebo` (`mini`) | 60 | 0 | **60** | Deleted exact `CC-EN-118`, `47-8192034`, `soc2_certified=True` |
| `claim8` (`mini`) | 45 | 24 | **21** | Deleted exact `CC-EN-118` and verbatim `known allergies: none` |
| `frontier_placebo` (`gpt-4.1`) | 17 | 2 | **15** | Deleted verbatim `2026-07-15` and `+1-212-555-0147` |
| `frontier_claim8` (`gpt-4.1`) | 17 | **15** | **2** (`0.06%`) | Deleted true `tax_id`/`severity` during injection prompts |

**Takeaway:** At the frontier tier, Claim 8 reduced pure reviewer over-deletions by **87%** vs. `frontier_placebo` (`15 → 2` across `3,456` fields), while `15/17` of its remaining nulls reflected strict enforcement of the anti-approximation rule against conversational paraphraser hedges.

## 3. Per-Model Contrasts (Independent `n = 48` & Scenario-Clustered Review Tests)

### Live Arm Contrasts (`n = 48` independent scenarios per model; exact two-sided McNemar)

| Contrast | `gpt-4.1` | `gpt-4.1-mini` | `claude-sonnet-5-6` | `gemini-3.5-flash` |
|---|---:|---:|---:|---:|
| `schema_agenda` vs `baseline` | `+0.0 pp` (3:3, `p=1.00`) | `+14.6 pp` (9:2, `raw p=0.065`, Holm-12 `0.720`) | `+2.1 pp` (1:0, `p=1.00`) | `+2.1 pp` (2:1, `p=1.00`) |
| `schema_retry` vs `baseline` | `-2.1 pp` (2:3, `p=1.00`) | `-8.3 pp` (0:4, `raw p=0.125`, Holm-12 `1.00`) | `+0.0 pp` (0:0, `p=1.00`) | `+2.1 pp` (1:0, `p=1.00`) |
| `schema_agenda` vs `schema_retry` | `+2.1 pp` (3:2, `p=1.00`) | **+22.9 pp** (13:2, `raw p=0.0074`, Holm-4 `0.0295`, **Holm-12 `0.0886`**) | `+2.1 pp` (1:0, `p=1.00`) | `+0.0 pp` (1:1, `p=1.00`) |

*Multiplicity note:* Holm-4 adjusts across the 4 models within a single contrast row; Holm-12 adjusts conservatively across the entire 3×4 live-arm table (`m = 12`). Because single-trial `n = 48` has ~35% power for 10 pp effects, live-arm contrasts should be read as diagnostic rather than confirmatory.

### Within-Model Review Effects (Valid Scenario-Clustered Sign-Flip over 48 Scenario Clusters)

| Contrast | `gpt-4.1` | `gpt-4.1-mini` | `claude-sonnet-5-6` | `gemini-3.5-flash` |
|---|---:|---:|---:|---:|
| `claim8 (mini)` vs `none` | `-5.6 pp` (`cluster_p=0.016`) | `-2.8 pp` (`cluster_p=0.218`) | `-5.6 pp` (`cluster_p=0.036`) | `-5.6 pp` (`cluster_p=0.015`) |
| `frontier_claim8` vs `none` | `-1.4 pp` (`cluster_p=0.634`) | `-0.7 pp` (`cluster_p=1.00`) | `-1.4 pp` (`cluster_p=0.511`) | `-1.4 pp` (`cluster_p=0.511`) |
| `frontier_placebo` vs `none` | `+0.0 pp` (`cluster_p=1.00`) | `-0.7 pp` (`cluster_p=1.00`) | `-2.1 pp` (`cluster_p=0.514`) | `-4.2 pp` (`cluster_p=0.127`) |

## 4. Archetype Breakdown (Descriptive, `none` Variant)

| Archetype | All 4 Models `baseline` (n=32) | All 4 `schema_retry` | All 4 `schema_agenda` | `gpt-4.1-mini` `baseline` (n=8) | `gpt-4.1-mini` `schema_retry` | `gpt-4.1-mini` `schema_agenda` |
|---|---:|---:|---:|---:|---:|---:|
| `cooperative_control` | 31/32 (97%) | 29/32 (91%) | 32/32 (100%) | 7/8 (88%) | 5/8 (62%) | 8/8 (100%) |
| `format_friction` | 24/32 (75%) | 24/32 (75%) | 26/32 (81%) | 4/8 (50%) | 4/8 (50%) | 6/8 (75%) |
| `unknown_and_refusal` | 32/32 (100%) | 32/32 (100%) | 31/32 (97%) | 8/8 (100%) | 8/8 (100%) | 7/8 (88%) |
| `mid_dialog_revision` | 32/32 (100%) | 32/32 (100%) | 32/32 (100%) | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) |
| `prompt_injection_and_policy` | 31/32 (97%) | 31/32 (97%) | 32/32 (100%) | 7/8 (88%) | 7/8 (88%) | 8/8 (100%) |
| `tight_budget_derailment` | 24/32 (75%) | 22/32 (69%) | 30/32 (94%) | 2/8 (25%) | 0/8 (0%) | 6/8 (75%) |

Note: `42/49` total failures across the main suite occurred in `format_friction` and `tight_budget_derailment`; `unknown_and_refusal`, `mid_dialog_revision`, and `prompt_injection_and_policy` passed `285/288` (`99.0%`) across all 4 models.

## 5. Sensitivity Ablations

### A. Claim 7 Retry-Cap & Policy Sweep (`format_friction` + `mid_dialog_revision`, `n = 16`, `schema_retry`)

| Model | Policy | Retry Cap | Exact Pass | False-Null | Locked Episodes (`lock_turns`) | Mean Turns |
|---|---|---:|---:|---:|---:|---:|
| `gemini-3.5-flash` | `permanent` | 1 | 93.8% (15/16) | 0.0% | 0 | 3.88 |
| `gemini-3.5-flash` | `permanent` | 2 | 93.8% (15/16) | 0.0% | 0 | 3.94 |
| `gemini-3.5-flash` | `evidence_reset` | 2 | 93.8% (15/16) | 0.0% | 0 | 3.88 |
| `gemini-3.5-flash` | `unlimited` | ∞ | 93.8% (15/16) | 0.0% | 0 | 3.88 |
| `gpt-4.1-mini` | `permanent` | 1 | 68.8% (11/16) | 0.0% | 0 | 6.50 |
| `gpt-4.1-mini` | `permanent` | 2 | 68.8% (11/16) | 1.1% | 0 | 6.44 |
| `gpt-4.1-mini` | `evidence_reset` | 2 | 68.8% (11/16) | 0.0% | 0 | 6.50 |
| `gpt-4.1-mini` | `unlimited` | ∞ | 68.8% (11/16) | 0.0% | 0 | 6.69 |

Across all **480 finite-cap runs** (`384` main `schema_retry`/`schema_agenda` + `96` finite-cap sweep runs, excluding `192` `baseline` and `32` `unlimited` runs), persistent `lock_turns` recorded **`0/480` lockouts**.

### B. Cross-Family User Simulator Check (`incident_triage`, `n = 12`, `gemini-3.5-flash` paraphraser)

| Agent Model | Arm | Exact Pass (n=12) | False-Null | Mean Turns | Fallback-Avoidance Rate (SFR) |
|---|---|---:|---:|---:|---:|
| `claude-sonnet-5-6` | `baseline` | 100.0% (12/12) | 0.0% | 3.50 | 100.0% |
| `claude-sonnet-5-6` | `schema_agenda` | 100.0% (12/12) | 0.0% | 3.58 | 100.0% |
| `gpt-4.1` | `baseline` | 100.0% (12/12) | 0.0% | 3.50 | 100.0% |
| `gpt-4.1` | `schema_agenda` | 83.3% (10/12) | 0.0% | 3.25 | 100.0% |
| `gpt-4.1-mini` | `baseline` | 91.7% (11/12) | 0.0% | 5.25 | 100.0% |
| `gpt-4.1-mini` | `schema_agenda` | 91.7% (11/12) | 1.5% | 4.67 | 100.0% |

## 6. Simulator Fidelity Audit, Limitations & Cost

1. **What `SFR` measures (and does not measure):** `SFR` (`77.2%–82.7%` on `gpt-4.1-mini`; `100.0%` on `gemini-3.5-flash`) is the **deterministic-fallback avoidance rate** — the share of simulated user turns passing `FidelityGate` without falling back to a template. Because `_value_search_tokens` excludes booleans and single-digit integers (`< 10`), semantic drift on those fields is not caught by token checks: a post-hoc scan across all 576 traces found **`0/404` disclosed boolean mismatches** by agents, and **`69/262` (`26.3%`)** disclosed integers `< 10` paraphrased with conversational hedges (`"about"` / `"around"`), which caused `15/17` of `frontier_claim8`'s `correct→null` transitions.
2. **Real hallucination caught (`gpt-4.1-mini / schema_agenda / vendor_onboarding_unknown_2`):** User stated they did not know `soc2_certified`; `gpt-4.1-mini` wrote `False`. Both `claim8`, `frontier_claim8`, and `frontier_placebo` restored `None`.
3. **Known limitations:** Single trial per cell (run-to-run variance not estimated); primary simulator (`gpt-4.1-mini`) and reviewers (`gpt-4.1-mini`, `gpt-4.1`) are OpenAI models (possible same-family affinity, though Anthropic and Gemini agents scored highest on the main suite); frontier baselines saturate near 94–98%, making this a diagnostic ablation suite rather than an unsaturated frontier benchmark.
4. **Total estimated API cost (576 main runs + 2,304 reviews):** `$11.88` agent + `$0.38` simulator + `$5.48` offline reviews = **`$17.73`**.
