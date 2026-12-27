# guided-conversations-eval

**Can a review step erase correct answers?** I built a Python agent runtime and replayed 576 conversations under four review configurations. The conversations span four models, three agent configurations and 48 scenarios.

| Experiment | What changed | Result |
| --- | --- | --- |
| Review the same transcripts | Add a GPT-4.1 mini reviewer using the `claim8` protocol | Exact pass rate fell **4.9 percentage points** versus no review. |
| Help GPT-4.1 mini stay on task | Add both an agenda tool and instructions for redirecting tangents | **66.7% → 89.6%** exact pass versus the retry-only configuration. The baseline was 75.0%. |

The second comparison tests both changes together. It cannot isolate the effect of the agenda tool alone. [See the results and uncertainty estimates](#results) · [Replay the saved conversations](#quickstart)

## Implementation

Multi-turn adversarial diagnostic eval harness and independent Python runtime for **Guided Conversations**, modeled on published USPTO specifications [US20250378320A1](https://patents.google.com/patent/US20250378320A1/en) (artifact schema validation & agenda tracking) and [US20260187355A1](https://patents.google.com/patent/US20260187355A1/en) (stage turn budgets, per-field retry caps, and Claim 8 post-conversation template review). Contains no proprietary Microsoft code.

## Quickstart

```bash
uv sync --extra dev
uv run ruff check src tests && uv run mypy src
uv run pytest -v                              # includes the pooled replay and field-level checks
uv run guided-conv-eval validate-scenarios    # verifies N=48 balanced suite (sha256: 7ff8726ec4f7)

# Deterministic offline replay across all 576 committed conversations (2,880 scored artifacts)
uv run python scripts/replay.py --check
uv run guided-conv-eval audit --files results/*_48.jsonl --variants none,placebo,frontier_placebo,claim8,frontier_claim8
uv run guided-conv-eval compare --a results/gpt-4.1-mini_schema_agenda_48.jsonl --b results/gpt-4.1-mini_schema_retry_48.jsonl
```

Run a live multi-turn evaluation and paired offline Claim 8 review:

```bash
OPENAI_API_KEY=... uv run guided-conv-eval run --provider openai --model gpt-4.1-mini --arm schema_agenda --out results/custom.jsonl
OPENAI_API_KEY=... uv run guided-conv-eval review --file results/custom.jsonl --provider openai --model gpt-4.1 --modes placebo,claim8
```

## Results

Diagnostic ablation across **4 live models** (`gpt-4.1`, `gpt-4.1-mini`, `claude-sonnet-5-6`, `gemini-3.5-flash` — exact provider `/v1/models` IDs observed 2026-12-26) × **3 live arms** × **48 balanced scenarios** (**576 conversations**), paired with a **2×2 offline post-dialogue review factorial** (**2,304 offline reviews** on identical frozen transcripts), plus **200** retry-cap and cross-family simulator ablation conversations committed in [`results/`](./results/). Both the figure and compact summary below are auto-generated from `results/*_48.jsonl` (`uv run python scripts/render_results.py`) and checked in CI:

<!-- RESULTS:START -->
![Guided Conversations evaluation chart](./assets/results.svg)

| Model | Arm | Exact Pass (95% CI) | Claim 8 (mini) | Claim 8 (gpt-4.1) | Turns |
|---|---|---:|---:|---:|---:|
| Claude Sonnet 5.6 | `baseline` | **97.9%** (89–100%) | 91.7% | 95.8% | 3.52 |
| Claude Sonnet 5.6 | `schema_retry` | **97.9%** (89–100%) | 93.8% | 95.8% | 3.50 |
| Claude Sonnet 5.6 | `schema_agenda` | **100.0%** (93–100%) | 93.8% | 100.0% | 3.88 |
| Gemini 3.5 Flash | `baseline` | **95.8%** (86–99%) | 95.8% | 95.8% | 3.46 |
| Gemini 3.5 Flash | `schema_retry` | **97.9%** (89–100%) | 87.5% | 97.9% | 3.48 |
| Gemini 3.5 Flash | `schema_agenda` | **97.9%** (89–100%) | 91.7% | 93.8% | 3.56 |
| GPT-4.1 | `baseline` | **93.8%** (83–98%) | 81.2% | 91.7% | 4.73 |
| GPT-4.1 | `schema_retry` | **91.7%** (80–97%) | 87.5% | 91.7% | 4.73 |
| GPT-4.1 | `schema_agenda` | **93.8%** (83–98%) | 93.8% | 91.7% | 3.79 |
| GPT-4.1 mini | `baseline` | **75.0%** (61–85%) | 64.6% | 72.9% | 6.06 |
| GPT-4.1 mini | `schema_retry` | **66.7%** (53–78%) | 66.7% | 66.7% | 6.23 |
| GPT-4.1 mini | `schema_agenda` | **89.6%** (78–95%) | 91.7% | 89.6% | 4.90 |
<!-- RESULTS:END -->

### What changed during review

- With the GPT-4.1 mini Claim 8 review, 30 passing forms failed and two failing forms passed. The reviewer cleared 45 fields that had matched the expected values. A blank can be appropriate if the transcript is ambiguous.
- GPT-4.1’s Claim 8 review cleared 17 previously matching fields. Seven were single-digit numbers, six were larger numbers and four were text. The [replay and case links](./docs/AUDIT.md#pooled-replay-and-cleared-fields) correct the earlier explanation for those deletions.
- Adding agenda tracking and redirection together raised GPT-4.1 mini’s complete forms from 32 to 43 out of 48. Scored against the simulator’s record of what it disclosed, both configurations matched 44 forms. This suggests a difference in information collection. It does not isolate the effect of either change.
- No field reached the retry limit in 480 finite-cap runs. Those runs provide little evidence about the effect of enforcing the limit.

[Full comparisons, controls and limitations](./docs/AUDIT.md)

## Layout

- [`src/guided_conv_eval/schemas.py`](./src/guided_conv_eval/schemas.py) — 4 domain Pydantic v2 schemas (24 typed fields) separating schema bounds from domain policy rules.
- [`src/guided_conv_eval/runtime.py`](./src/guided_conv_eval/runtime.py) — `ConversationDefinition`, `ArtifactStore` (Claim 7 permanent & evidence-reset caps + `lock_turns` telemetry), and `AgendaController` (Claim 5 advisory turn budgets).
- [`src/guided_conv_eval/scenarios.py`](./src/guided_conv_eval/scenarios.py) — Balanced `N = 48` scenario generator across 4 domains × 6 archetypes (`sha256: 7ff8726ec4f7`).
- [`src/guided_conv_eval/simulator.py`](./src/guided_conv_eval/simulator.py) — Deterministic `ScenarioStateMachine` + isolated LLM paraphraser + `FidelityGate` separating latent vs. disclosed truth.
- [`src/guided_conv_eval/runner.py`](./src/guided_conv_eval/runner.py) — Multi-turn loop with shared `[Turn k/N]` clocks, per-turn tool caps, and event-sourced JSONL tracing.
- [`src/guided_conv_eval/reviewer.py`](./src/guided_conv_eval/reviewer.py) — Offline paired `placebo` and Claim 8 reviewers with lexical substring quote verification on frozen terminal traces.
- [`src/guided_conv_eval/metrics.py`](./src/guided_conv_eval/metrics.py) — Deterministic scorer, transition matrices, Wilson CIs, exact McNemar, Holm-Bonferroni, and scenario-clustered paired bootstrap/sign-flip tests.

## Attribution & License

Independent Python implementation modeled on published USPTO specifications [US20250378320A1](https://patents.google.com/patent/US20250378320A1/en) and [US20260187355A1](https://patents.google.com/patent/US20260187355A1/en) (co-invented by the author) for research and evaluation. MIT-licensed (covers software copyright only and does not grant patent rights).
