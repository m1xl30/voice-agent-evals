# How the external eval lab is used by this project

> **Attribution.** The lab is
> [atagents/local-llm-eval-lab](https://github.com/atagents/local-llm-eval-lab) by
> [atagents](https://github.com/atagents), built on
> [DeepEval](https://github.com/confident-ai/deepeval). It is a **separate,
> third-party project — not part of this repository and not my work.** Its results
> belong to it and are not reproduced here or claimed as this project's.

> The lab repo is NOT imported as code. The parser is stdlib-only and offline-testable
> by design. The lab is used as the **method and pattern source**: every time the
> parser needed an eval mechanism, the working, already-validated implementation in
> the lab was copied as a *pattern* and re-implemented against call data.

## 1. What the lab repo is, in one paragraph

The lab (FreeStack Evals) is a self-contained laboratory for measuring
AI systems honestly on a $0 local stack (LM Studio + free OpenRouter judges). Its core
thesis: never trust a change — measure it on a held-out test with statistics, and ship
only when the numbers clear the noise. It proved the method end-to-end on a fine-tune
loop ("Mira" companion): the eval caught two fine-tune regressions before shipping and
showed the real lever was data quality, not prompts or hyperparameters.

## 2. How the lab basically works

The lab is a set of independent **engines** plus a **method**:

- **Jury** (`jury/jury.py`) — the same question is scored by several *different LLM
  families* (never one model judging alone). The aggregate is the **median** (robust
  to one crazy judge), plus a **disagreement flag** when judges split. Judges answer
  in strict JSON with a reason.
- **Calibration** (`jury/calibrate.py`) — a small **gold set** with known true scores
  is scored by every judge; each judge gets `bias = mean(judge − truth)` (negative =
  strict, positive = lenient) and MAE. A bias-corrected aggregate then tracks truth
  better than raw means.
- **Statistical rigor** (`dashboard/stats.py`) — a delta between two variants counts
  only if the **confidence-interval lower bound** (BCa bootstrap, paired tests) clears
  zero; a +0.1 point estimate is noise.
- Specialized engines (trajectory, injection-gate, judge-bias probes, CI regression
  gate, RAGAS, garak, …) — each answers one narrow question about a model or agent.
- **The method** (`EVAL-DRIVEN-PLAYBOOK.md`): baseline → one change → re-measure on a
  held-out, hard test with a strict rubric; watch failure-rate and spread, not just
  the mean; beware ceiling effects and lenient judges.

## 3. Exact pattern borrowings (lab → parser)

| Lab source | Pattern taken | Where it landed in `parser/` |
|---|---|---|
| `jury/jury.py` | Multi-family judge ensemble; median across judges; spread; DISAGREE flag (spread ≥ 2); one judge per GPU sequentially | `src/jury.py` — 3 families (Qwen2.5-7B, GLM-4-9B, Phi-4-AWQ) over the same calls; `--report` matrix per check |
| `jury/calibrate.py` | Gold set → per-judge bias (strict/lenient) + error; bias-corrected aggregate | `src/calibrate.py` — human labels are the gold; agreement %, strict/lenient bias on the pass=3/partial=2/fail=1 scale, mismatch review queue |
| Jury results docs (`jury/results-*.md`) | Drop the outlier family, keep the trio that agrees with ground truth | Llama-3.1-8B retired to `runs/jury/retired/` after being the outlier in most splits |
| `EVAL-DRIVEN-PLAYBOOK.md` | Never ship on vibes; measure each change against held-out truth | Scripted ground-truth calls (Anna / "New Address" scenario = known truth); snapshot regression tests; `optimize.py --versions` A/B by prompt version |
| Strict-rubric / ceiling-effect lesson | Lenient judges + easy cases make everything a 5 → force spread | Check-name enums, verdict enums, `n/a`-never-guess policy in every rubric |
| JSON-only judge replies | Judges must emit machine-parseable verdicts with reasons | `verdict.py` JSON schemas + validating parsers, schema-forced via `response_format`/`guided_json` |
| `dashboard/stats.py` (CI gating) | Delta must clear noise before it counts | planned for Phase 5 (`analyze.py` regression gate) — not built yet |
| `evals/judge-bias/` | Probe the judge itself for bias | future: after calibration data exists |

## 4. Where the parser deliberately differs

- **Domain**: the lab scores *answers/agents in general*; the parser scores **sales
  voice calls** — so the unit is a call, evidence is turn ids, and half the metrics
  (latency, overlaps, dead air) are computed by **code, never by a judge**.
- **Dependencies**: the lab uses Streamlit/pytest/OpenRouter etc.; the parser is
  **stdlib-only**, any OpenAI-compatible endpoint via 3 env vars, unit tests offline
  with fake transports.
- **Judge tasks are structured checks** (pass/partial/fail/n-a per named check), not
  1–5 scores — scores exist in the schema but are treated as noise until calibrated
  (a lab lesson: uncalibrated judge scores lie).
- **The optimizer** (`src/optimize.py`) goes one step beyond the lab: it not only
  measures, it **searches for the fix** (rubric/config/agent-prompt edits) and tracks
  prompt versions so the lab-style A/B has something to compare.

## 5. The pipeline the borrowings add up to

```
call dumps (Retell/Vapi)
  → adapters → canonical turns + meta (incl. prompt_version)     [parser only]
  → code metrics (latency/overlaps/…)                            [parser only]
  → LLM jury per rubric-task, median + DISAGREE                  [lab: jury]
  → deterministic funnel rules over the extracted profile        [parser only]
  → one merged scorecard per call
  → calibration vs human labels (bias per judge)                 [lab: calibrate]
  → optimize.py: cons → fixes → config/prompt edits              [lab: method, extended]
  → A/B by prompt_version after the edit                         [lab: method]
```
