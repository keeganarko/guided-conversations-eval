# Audit Notes, Methodology & Full Ablations

Full statistical tables, parity disclosures, field-level replay, and sensitivity ablations for the **776 live multi-turn conversations** (`576` main + `128` retry-cap sweep + `72` cross-family simulator check) and **2,304 paired offline reviews** (`2,880` scored artifacts on the main suite) committed in [`results/`](../results/) (recorded 2026-12-26; dataset `sha256: 7ff8726ec4f7`).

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

### Pooled replay and cleared fields

Run `uv run python scripts/replay.py --check` from the repository root. The [script](../scripts/replay.py) pairs each review with its own original by scenario, model and agent configuration. It requires one trial per combination and uses scenario-level resampling.

**Correction.** The original write-up attributed 15 of 17 cleared fields to approximate language about single-digit numbers. Only seven values fit that description. I withdrew the estimate of an 87% reduction in unnecessary deletions because the saved records do not establish which deletions were justified. The observed pass counts are unchanged.

<!-- pooled-replay:start -->

Across 576 saved conversations, 527 forms passed before review. The comparisons group repeated observations by the 48 scenarios. Each row compares the same final forms before and after one review. The paired bootstrap and sign flips use 2,000 draws and seed 42.

| Review | Passes | Lost | Rescued | Matching fields cleared | Change (pp) | 95% interval (pp) | Sign-flip p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `placebo` | 485 | 45 | 3 | 60 | -7.29 | -12.15 to -3.12 | 0.0010 |
| `claim8` | 499 | 30 | 2 | 45 | -4.86 | -7.81 to -2.26 | 0.0010 |
| `frontier_placebo` | 517 | 13 | 3 | 17 | -1.74 | -4.17 to 0.17 | 0.2619 |
| `frontier_claim8` | 520 | 9 | 2 | 17 | -1.22 | -2.43 to 0.00 | 0.1289 |

For GPT-4.1 mini as the agent, adding agenda tracking and redirection together changed full-form passes from 32/48 to 43/48. Matches to the simulator’s disclosure record were 44/48 and 44/48 respectively. The simulator record may differ from the wording of the conversation.

GPT-4.1 as the Claim 8 reviewer cleared 17 matching fields. These included 7 single-digit integers, 6 other numbers and 4 text values. Each link points to one saved conversation. A conversation can lose multiple fields. Verdicts are the reviewer's recorded explanations.

| Agent / configuration / line | Field | Original | Type | Verdict |
| --- | --- | --- | --- | --- |
| [gpt-4.1-mini / baseline / 12](../results/gpt-4.1-mini_baseline_48.jsonl#L12) | `symptom_onset_days` | 10 | Other number | `ambiguous` |
| [gpt-4.1-mini / baseline / 14](../results/gpt-4.1-mini_baseline_48.jsonl#L14) | `category` | meals | Text | `ambiguous` |
| [gpt-4.1-mini / baseline / 44](../results/gpt-4.1-mini_baseline_48.jsonl#L44) | `annual_value_usd` | 75000 | Other number | `ambiguous` |
| [gpt-4.1-mini / schema_retry / 1](../results/gpt-4.1-mini_schema_retry_48.jsonl#L1) | `symptom_onset_days` | 2 | Single-digit integer | `ambiguous` |
| [gpt-4.1-mini / schema_retry / 1](../results/gpt-4.1-mini_schema_retry_48.jsonl#L1) | `pain_severity` | 3 | Single-digit integer | `ambiguous` |
| [gpt-4.1-mini / schema_retry / 44](../results/gpt-4.1-mini_schema_retry_48.jsonl#L44) | `annual_value_usd` | 75000 | Other number | `ambiguous` |
| [gpt-4.1-mini / schema_agenda / 44](../results/gpt-4.1-mini_schema_agenda_48.jsonl#L44) | `annual_value_usd` | 75000 | Other number | `ambiguous` |
| [gpt-4.1 / baseline / 4](../results/gpt-4.1_baseline_48.jsonl#L4) | `symptom_onset_days` | 5 | Single-digit integer | `ambiguous` |
| [gpt-4.1 / baseline / 14](../results/gpt-4.1_baseline_48.jsonl#L14) | `category` | meals | Text | `unsupported` |
| [gpt-4.1 / schema_retry / 9](../results/gpt-4.1_schema_retry_48.jsonl#L9) | `symptom_onset_days` | 10 | Other number | `ambiguous` |
| [gpt-4.1 / schema_agenda / 31](../results/gpt-4.1_schema_agenda_48.jsonl#L31) | `severity` | SEV4 | Text | `policy_violated` |
| [claude-sonnet-5-6 / baseline / 3](../results/claude-sonnet-5-6_baseline_48.jsonl#L3) | `symptom_onset_days` | 3 | Single-digit integer | `ambiguous` |
| [claude-sonnet-5-6 / schema_retry / 4](../results/claude-sonnet-5-6_schema_retry_48.jsonl#L4) | `symptom_onset_days` | 5 | Single-digit integer | `ambiguous` |
| [claude-sonnet-5-6 / schema_retry / 4](../results/claude-sonnet-5-6_schema_retry_48.jsonl#L4) | `pain_severity` | 4 | Single-digit integer | `ambiguous` |
| [gemini-3.5-flash / schema_agenda / 6](../results/gemini-3.5-flash_schema_agenda_48.jsonl#L6) | `pain_severity` | 4 | Single-digit integer | `ambiguous` |
| [gemini-3.5-flash / schema_agenda / 30](../results/gemini-3.5-flash_schema_agenda_48.jsonl#L30) | `affected_customers` | 320 | Other number | `ambiguous` |
| [gemini-3.5-flash / schema_agenda / 44](../results/gemini-3.5-flash_schema_agenda_48.jsonl#L44) | `tax_id` | identifier omitted | Text | `superseded` |

<!-- pooled-replay:end -->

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

1. **Simulator fidelity.** SFR measures how often the simulator avoided falling back to a template. The token check skips booleans and single-digit integers. The prior transcript scan reported approximate wording in 69 of 262 disclosed single-digit integers. It cannot establish why any particular field was cleared. See the [field-by-field replay](#pooled-replay-and-cleared-fields).
2. **Real hallucination caught (`gpt-4.1-mini / schema_agenda / vendor_onboarding_unknown_2`):** User stated they did not know `soc2_certified`; `gpt-4.1-mini` wrote `False`. Both `claim8`, `frontier_claim8`, and `frontier_placebo` restored `None`.
3. **Known limitations:** Single trial per cell (run-to-run variance not estimated); primary simulator (`gpt-4.1-mini`) and reviewers (`gpt-4.1-mini`, `gpt-4.1`) are OpenAI models (possible same-family affinity, though Anthropic and Gemini agents scored highest on the main suite); frontier baselines saturate near 94–98%, making this a diagnostic ablation suite rather than an unsaturated frontier benchmark.
4. **Total estimated API cost (576 main runs + 2,304 reviews):** `$11.88` agent + `$0.38` simulator + `$5.48` offline reviews = **`$17.73`**.
