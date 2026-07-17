# parser — voice-call eval engine

All parser code, its data model, and call samples. Business/strategy docs (metrics, reports) live at the project root.

## Contents

| File | What it is |
|---|---|
| `src/eval_mvp.py` | Parser: Retell/Vapi adapters → canonical format → metrics in code (no LLM) |
| `src/scorecard.py` | Graded scorecard (traffic lights) + judge/rules merge + per-call JSON artifact |
| `src/llm_serialize.py` | Call → numbered timestamped turns for the LLM (evidence anchors) |
| `src/verdict.py` | Verdict + profile JSON contracts (schemas + validating parsers) |
| `src/judge.py` | Judge runner: OpenAI-compatible transport, retry→n/a, cache, orchestrator |
| `src/tasks.py` | Rubric pack: profile, CTA, objection, needs, funnel, goal-return, script |
| `src/rules.py` | Deterministic funnel rules over the profile (gate / completeness / skip) |
| `src/config.py` | Loader for `config/eval_config.json` — the adjustable surface (funnel fields, rubric extras) |
| `src/run_judge.py` | Real judge run on the samples: merged scorecard + ground-truth check |
| `src/jury.py` | Several judge LLMs on the same calls: median, spread, DISAGREE matrix |
| `src/calibrate.py` | Judge vs human labels: sheets, agreement %, mismatch review queue |
| `src/optimize.py` | Improvement loop: detect cons in saved runs → fix search → config + agent-prompt edits |
| `config/eval_config.json` | The mutable eval config (edited by humans and `optimize.py --apply`) |
| `model-output-cons.md` | Cons of every model output (judges + agent) and the fix map |
| `model-changes.md` | Change log of everything that alters model behavior (auto-appended by `optimize.py --apply`) |
| `../inf/eval-lab-usage.md` | How the external eval lab ([atagents/local-llm-eval-lab](https://github.com/atagents/local-llm-eval-lab), third-party) works and which of its patterns this parser borrows |
| `../inf/project-structure.md` | How the service works end-to-end (no code): pipeline, usage modes, topology |
| `eval-canonical-format.md` | Canonical format + adapters |
| `eval-funnel-code-vs-llm.md` | What code checks vs what the LLM checks |
| `samples/` | Synthetic call dumps in the real platform wire formats (`call_retell.json`, `call_vapi1.json`) |
| `tests/` | Unit tests (synthetic ground truth) + regression on real dumps |

## Run

```powershell
py -3 parser\src\eval_mvp.py
```
The script finds calls in `parser/samples/` itself.

## Test

```powershell
py -3 -m unittest discover -s parser\tests -v
```
Synthetic dialogs with known ground truth cover the calculators and thresholds; snapshot tests on `samples/` lock adapter + overlap-detector behavior.

## What it computes now (code, no LLM)

Response latency (p50/p90 + jitter), talk time, voice overlaps (backchannels / barge-ins / ignored), speech rate, monologue length, fillers, question ratio, dead air, TTS stalls + intra-turn silence, call outcome. Adjacent same-speaker ASR fragments are merged first (`merge_same_speaker`) to avoid false barge-ins.

## Next

LLM judge (understanding/objection/hallucination) via a `judge()` in `src/`, run locally through LM Studio ($0); paid API (Claude) optional.
