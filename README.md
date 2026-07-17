# voice-agent-evals — eval system for voice sales agents

## What this project contains and what it does

**What it does.** Takes raw call dumps from voice-agent platforms (Retell, Vapi — later
others) of **B2B real-estate cold calls** (qualify the lead → book a viewing) and produces
an auditable judgment of every call:

- does the agent **talk** well — latency, interruptions, dead air (measured by code);
- does it **sell** well — needs discovery, objection handling, CTA/close (judged by LLMs);
- does it **follow the funnel** — all gate questions asked before booking (deterministic rules);
- is prompt/version **B better than A** — every call is tagged with its agent prompt version;
- and does it **lie** — every LLM verdict must cite turn ids + a quote, so any claim is hand-checkable.

> ⚠️ **This is a reference / portfolio copy — intentionally not runnable as a product,
> for IP and safety reasons.** The tuned content that makes the system actually work is
> withheld: the judge-rubric and agent-fix **payloads** (`optimize.py`, `tasks.py`,
> `eval_config.json`), the full failure-mode catalogue (`model-output-cons.md`), and
> the **real call data**. The offline test suite (211 tests) passes and exercises the
> mechanics; the live judge/optimizer pipeline will not produce meaningful output
> without the withheld payloads and your own endpoint. This is by design.

**What it contains.**

| Path | What it is |
|---|---|
| [parser/](parser/) | The eval engine: adapters, code metrics, LLM judge, jury, rules, scorecard, calibration, optimizer. Own [README](parser/README.md) with the per-file table |
| [gpupanel/](gpupanel/) | Local web panel for the rented GPU box: download/swap judge models, run vLLM, hand the endpoint to the parser. Own [README](gpupanel/README.md) + [USAGE](gpupanel/USAGE.md) |
| [RESULTS.md](RESULTS.md) | What was tested, on what, and what came out — test suite, jury runs, judge comparison, calibration status |
| [parser/config/eval_config.json](parser/config/eval_config.json) | The single mutable surface: funnel gate fields + judge rubric extras (applied values redacted here) |
| [parser/samples/](parser/samples/) | Synthetic call dumps in the real Retell/Vapi wire formats — the scripted ground-truth scenario, with every code detector exercised |
| [parser/model-output-cons.md](parser/model-output-cons.md) | Failure-mode catalogue of every model output (high-level overview in this copy) |
| [parser/model-changes.md](parser/model-changes.md) | Change log of everything that alters model behavior (auto-appended by the optimizer) |
| [inf/project-structure.md](inf/project-structure.md) | The service end-to-end in plain language (no code) |
| [inf/eval-lab-usage.md](inf/eval-lab-usage.md) | How the external eval lab works and which patterns the parser borrows from it |
| [local-llm-eval-lab](https://github.com/atagents/local-llm-eval-lab) (external) | The **eval**-method lab this project's jury/calibration/rigor patterns come from — by **atagents**, written based on [DeepEval](https://github.com/confident-ai/deepeval). Not shipped in this repo |
| [ai-agent-eval-metrics.md](ai-agent-eval-metrics.md) | Business doc: the metric definitions (what to measure and why) |
| [eval-report-data-and-format.md](eval-report-data-and-format.md) | Business doc: report format, packaging, marketing |

## The parts (non-tech)

**parser — the examiner.** A sales call happens; the platform records who said what and
when. The parser reads that record and fills out a report card: was the agent slow to
respond, did it interrupt the client, did it ask about budget and timing, did it handle
"that's too expensive", did it actually propose a viewing. Every row is green / yellow /
red, and every claim written by an AI comes with the exact quote from the call — so a
human can check any verdict in seconds instead of listening to the whole recording.

**The AI judges and the jury.** Timing questions ("how long did the agent take to
answer?") are answered by plain arithmetic — no AI, no guessing. Meaning questions ("was
the objection handled?") are answered by an AI judge reading the transcript. Because one
judge can be wrong, three different AI models judge the same call and the middle opinion
wins; when they split, the call is flagged for a human instead of averaged away.

**gpupanel — the control room.** The AI judges run on a GPU server rented by the hour.
This panel is a local web page with buttons for the annoying parts: put a judge model on
the server, swap it for the next one (the disk only fits one), start the engine, check
it's alive, and copy-paste the connection settings the examiner needs. No terminal
commands to remember.

**The external eval lab — the proving ground for evals.** Evaluation is the heart of this
whole project, and the eval methods themselves were tested in a separate lab before being
trusted here: does a jury actually beat a single judge, how to calibrate judges against
human answers, how to catch a judge being lenient. That lab is
[atagents/local-llm-eval-lab](https://github.com/atagents/local-llm-eval-lab) by
**atagents**, written based on [DeepEval](https://github.com/confident-ai/deepeval); this
repo borrows its patterns, not its code — which ones and why:
[inf/eval-lab-usage.md](inf/eval-lab-usage.md).

**The self-improvement loop.** Every weakness found in the agent's calls (and in the
judges themselves) is written down; the optimizer reads those, picks the smallest set of
fixes, updates the judging rules and the agent's instructions, and logs the change. New
calls made with the new instructions are tagged, so "did the fix help?" is measured, not
felt.

## The parts (for engineers)

### Pipeline — what happens to one call

```
platform JSON dump (Retell / Vapi)
  ▼
[1] ADAPTER        one canonical format: turns + meta + capability flags
  ▼                (incl. agent prompt hash → prompt_version for A/B)
[2] CODE METRICS   latency p50/p90, barge-ins both ways, dead air, talk ratio,
  ▼                wpm, TTS stalls… — deterministic, a model never estimates time
[3] SERIALIZER     numbered transcript for the LLM:
  ▼                "T07 [45.2-48.1] client: And how many options? (barge-in)"
[4] LLM JUDGE      7 rubric tasks → profile (13 fields) + checks
  ▼                (pass/partial/fail/n-a + evidence turns + quote),
  ▼                JSON-schema-forced replies, disk cache, retry→n/a
[5] RULES          code judges the LLM's extraction: gate passed? booked
  ▼                before qualified (funnel-skip)? completeness N/13?
[6] SCORECARD      one card, one 🟢/🟡/🔴 scale for code AND LLM rows
  ▼                + self-contained per-call JSON artifact
[7] JURY           the same tasks run by 3 LLM families (Qwen2.5-7B, GLM-4-9B,
  ▼                Phi-4) → median per check, DISAGREE flag on splits
[8] OPTIMIZER      cons of every model output → smallest fix set →
                   edits judge rubrics (config) + the agent's system prompt
```

Steps 1–3 and 5–6 run locally in milliseconds; step 4 is the only GPU/network step and
its verdicts are disk-cached (keyed by rubric hash, so a config edit re-judges exactly
the affected tasks).

### Services and how they connect

```
┌─ this machine ────────────────────────────────┐        ┌─ rented GPU box (Vast/RunPod) ─┐
│                                               │        │                                │
│  parser/            gpupanel/ (web UI :8642)──┼─ ssh ──┼→ manage weights, launch vLLM   │
│  steps 1–3,5–8         │                      │        │                                │
│      │                 │ env block            │        │  vLLM + one judge model        │
│      ▼                 ▼                      │        │  OpenAI-compatible /v1,        │
│  judge / jury  ←  LLM_BASE_URL, LLM_API_KEY, ─┼─ HTTP ─┼→ Bearer auth, forced JSON      │
│  (step 4 client)  LLM_MODEL                   │        │  schema (LM Studio locally =   │
│      │                                        │        │  same protocol, free dev)      │
│      ▼                                        │        └────────────────────────────────┘
│  runs/*.json artifacts → optimize.py          │
│      → config/eval_config.json + prompt patch │        only transcript text crosses
└───────────────────────────────────────────────┘        this line — no audio, no CRM
```

| Service | Runs where | Talks to | Interface |
|---|---|---|---|
| parser eval core (steps 1–3, 5–6) | this machine, offline | filesystem only | JSON dumps in → scorecard + `parser/runs/*.json` out |
| LLM judge/jury client (step 4) | this machine | judge endpoint | OpenAI-compatible `/v1/chat/completions`, forced JSON schema, retry→`n/a`, disk cache |
| judge endpoint | rented GPU (vLLM) or local LM Studio | — | 3 env vars: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` — the entire coupling |
| gpupanel | this machine, `127.0.0.1:8642`, stdlib only | GPU box over `ssh`; user's clipboard | web UI; emits the exact env block the judge reads |
| optimizer (step 8) | this machine, offline | saved runs + config | edits `eval_config.json`, emits patched agent prompt, appends `model-changes.md` |
| eval lab | external repo ([atagents/local-llm-eval-lab](https://github.com/atagents/local-llm-eval-lab)) | — | pattern donor (jury, calibration, rigor), no runtime coupling |

### Design rules

- **Two extractors, strict division of labor.** Code measures everything time-based
  exactly; the LLM reads only transcript text and produces only semantics. Timing is
  never guessed by a model; meaning is never regexed by code.
- **n/a, never guessed.** Adapters declare capability flags; any metric or judge task
  with missing inputs degrades to `n/a` with a reason instead of crashing or hallucinating.
- **Jury over a single judge.** Three model families vote; the median absorbs one wrong
  judge; splits are flagged, not averaged away. The jury / median-vote and calibration
  patterns are borrowed from **[atagents/local-llm-eval-lab](https://github.com/atagents/local-llm-eval-lab)**
  (written based on [DeepEval](https://github.com/confident-ai/deepeval)) — which patterns
  and why: [inf/eval-lab-usage.md](inf/eval-lab-usage.md).
- **Ground truth before trust.** Scripted test calls (we played the client, so the right
  answers are known) + human labels calibrate the judges before their scores are trusted.
  Calibration is built but **not yet run** — see [RESULTS.md](RESULTS.md).
- **Everything tunable is config, not code.** Funnel gate fields, rubric extras, the
  shared judge preamble live in [parser/config/eval_config.json](parser/config/eval_config.json).
- **The loop closes itself.** [optimize.py](parser/src/optimize.py) reads saved runs,
  matches documented cons ([model-output-cons.md](parser/model-output-cons.md)), picks
  the smallest covering fix set (greedy set cover), applies config edits + a patched
  agent prompt, and logs to [model-changes.md](parser/model-changes.md). New calls carry
  the new prompt hash, so the improvement is A/B-measurable.

### Status

Phases 0–3 (code metrics, LLM judge, rules) are built and were validated on real call
dumps; the 3-family jury ran and agreed with the scripted ground truth; the adjustable
config + optimizer loop is live (first fixes applied 2026-07-07). Currently blocked on
data: 20–50 real calls and two filled label files unlock judge calibration (Phase 4) and
aggregation / A-B reporting (Phase 5). **Judge-vs-human calibration has not been run
yet** — no agreement numbers are claimed anywhere in this repo. What has and hasn't been
measured: [RESULTS.md](RESULTS.md).

## Everything you can run

**Requirements: Python 3.12+. No dependencies** — the parser and the panel are
stdlib-only on purpose. All commands run with `py -3` from the repo root. Remember the
public-copy caveat above: everything offline runs and is tested; the live judge and the
optimizer's tuned payloads are inert here by design.

### The two front doors

| Command | What you get |
|---|---|
| `py -3 gpupanel\src\server.py` | **GPU panel** web UI at http://127.0.0.1:8642 (`--port N` to change): manage the rented box, swap judge models, launch vLLM, copy the env block. Local-only on purpose — the config holds tokens |
| `py -3 parser\src\scorecard.py` | **Scorecard** for every call in `parser/samples/`: 🟢/🟡/🔴 rows for code metrics (+ judge/rules when present). `--json` also writes the self-contained per-call artifact to `parser/runs/` |

### Eval pipeline scripts ([parser/src/](parser/src/))

Offline — no LLM, no network:

| Command | What it does |
|---|---|
| `py -3 parser\src\eval_mvp.py` | Code metrics on the sample calls: latency, barge-ins, dead air, talk ratio, wpm, stalls, outcome |
| `py -3 parser\src\llm_serialize.py` | Preview of the numbered, timestamped transcript exactly as the LLM judge sees it |
| `py -3 parser\src\calibrate.py --sheets` | Generate human labeling sheets for every sample call (`--agreement` — judge-vs-human agreement once labels are filled) |
| `py -3 parser\src\optimize.py` | Improvement loop: detect documented cons in saved runs + propose the smallest fix set (fix payloads are redacted markers in this copy) |
| `py -3 parser\src\optimize.py --apply` | Apply the fixes: edit `eval_config.json`, write the patched agent system prompt, log to `model-changes.md` |
| `py -3 parser\src\optimize.py --versions` | Calls grouped by agent prompt version (A/B view) |

Need a live judge endpoint — **inert in this public copy** (withheld payloads + no real
data), shown to document how the live pipeline is wired. Set the env block (gpupanel
generates it):

```powershell
$env:LLM_BASE_URL = "http://<ip>:<port>/v1"
$env:LLM_API_KEY  = "<secret>"
$env:LLM_MODEL    = "Qwen/Qwen2.5-7B-Instruct"
```

| Command | What it does |
|---|---|
| `py -3 parser\src\run_judge.py` | Real judge run on the samples: merged code+LLM scorecard + check against the scripted ground truth |
| `py -3 parser\src\jury.py --run` | One jury member judges all samples (swap `LLM_MODEL` + box model, rerun for the next member) |
| `py -3 parser\src\jury.py --report` | Median / spread / DISAGREE matrix across all saved jury runs |

### Tests (offline, no network — 211 total)

| Command | What it covers |
|---|---|
| `py -3 -m unittest discover -s parser\tests` | 165 tests: synthetic dialogs with known ground truth + snapshot regression on the sample dumps |
| `py -3 -m unittest discover -s gpupanel\tests` | 46 tests: SSH faked, config/boxops/server logic |

### The eval lab (external)

The jury/calibration methodology was proven in
**[atagents/local-llm-eval-lab](https://github.com/atagents/local-llm-eval-lab)** — a
separate eval project by **atagents**, written based on
[DeepEval](https://github.com/confident-ai/deepeval). It is not shipped in this repo;
its runnable engines (jury, objective verifier, CI gate, trajectory eval, …) are listed
in its own README. What this parser borrowed from it and why:
[inf/eval-lab-usage.md](inf/eval-lab-usage.md).

## Notes on this repository

- The calls shipped in [parser/samples/](parser/samples/) are **synthetic fixtures**
  in the real platform wire formats. Development ran against real dumps of scripted
  test calls; those are not published, so the repo carries no recording URLs or
  platform account identifiers.
- Four of the seven judge rubrics in [parser/src/tasks.py](parser/src/tasks.py) are
  published **condensed to their intent** rather than in their tuned wording. The
  pipeline, the schemas, the check names and the grading contract are complete.
- The optimizer's **fix payloads** are withheld: `optimize.py`'s `FIXES` keep their
  id / mechanism / target / coverage but the tuned text is replaced with a marker,
  and the applied values in [parser/config/eval_config.json](parser/config/eval_config.json)
  and [parser/model-changes.md](parser/model-changes.md) are redacted to match. The
  failure-mode catalogue [parser/model-output-cons.md](parser/model-output-cons.md)
  is reduced to a high-level overview. Detectors, greedy set-cover and apply logic
  are fully public and tested.

## Usage

Copyright © 2026 Maksim m1xl30 Paulau. ALL RIGHTS RESERVED.

No license is granted. This repository is published as a portfolio/reference only.
The code may not be copied, reused, modified, or redistributed, in whole or in part,
without the author's prior written permission.
