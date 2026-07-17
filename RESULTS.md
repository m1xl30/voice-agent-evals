# Results — what was tested, on what, and what came out

This file is the evidence page for [README.md](README.md): what has actually been
measured, and — just as important — what has **not** been measured yet.

Two kinds of testing live here and they should not be confused:

1. **The automated test suite** — 211 offline tests that verify *the eval system
   itself* is correct (does the barge-in detector fire on a real overlap? does a
   judge that returns garbage degrade to `n/a` instead of crashing?).
2. **Eval runs** — using the system to judge actual voice-agent calls with real
   LLMs on a GPU box, and comparing judge models against each other.

---

## 1. Automated test suite — 211 tests, 48 classes

Fully offline: no network, no LLM, no GPU. The judge is exercised through an
injected fake transport, and `gpupanel`'s SSH layer through a fake runner, so the
whole suite runs in well under a second on any machine.

```powershell
py -3 -m unittest discover -s parser\tests     # 165 tests
py -3 -m unittest discover -s gpupanel\tests   # 46 tests
```

| Test file | Tests | What it covers |
|---|---:|---|
| [parser/tests/test_eval_mvp.py](parser/tests/test_eval_mvp.py) | 50 | The code-metric layer on hand-built dialogs with known answers: latency/percentiles, the overlap detector (barge-in vs backchannel vs ignored vs false start), agent-over-client interruptions, ASR fragment merging, dead air, TTS stalls, talk ratio, wpm, fillers, monologue length |
| [parser/tests/test_scorecard.py](parser/tests/test_scorecard.py) | 31 | Threshold → 🟢/🟡/🔴 mapping for both code and LLM rows, the critical/warning tally, the per-call JSON artifact shape |
| [parser/tests/test_optimize.py](parser/tests/test_optimize.py) | 24 | The 8 issue detectors (fabricated topics, contradictions, `n/a` overuse, name drift, single-vote, ground-truth misses, agent issues, rule issues), greedy set-cover fix search, and that applying a fix actually reaches the rubric and changes the cache key |
| [parser/tests/test_tasks_rules.py](parser/tests/test_tasks_rules.py) | 22 | Prompt construction per task, profile parsing (incl. dropping hallucinated evidence turns), the deterministic funnel rules — gate, funnel-skip, completeness — and that a missing input yields `n/a` rather than a guess |
| [parser/tests/test_llm_judge.py](parser/tests/test_llm_judge.py) | 21 | The LLM client against a fake transport: JSON-schema enforcement, the retry-on-invalid path, both schema dialects, cache key behavior, and the never-raise failure policy |
| [parser/tests/test_real_samples.py](parser/tests/test_real_samples.py) | 17 | End-to-end regression on the shipped sample dumps: adapters produce the canonical format, capability flags are right, and numeric snapshots lock detector behavior against silent drift |
| [gpupanel/tests/test_boxops.py](gpupanel/tests/test_boxops.py) | 24 | Remote box operations (probe, disk, model download/delete, vLLM start/status/kill/log, health) with SSH faked |
| [gpupanel/tests/test_server.py](gpupanel/tests/test_server.py) | 12 | HTTP routing with config and runner injected |
| [gpupanel/tests/test_config.py](gpupanel/tests/test_config.py) | 10 | Config load/save round-trip, defaults, and that secrets stay out of the repo |

One test (`test_optimize.TestOnRealArtifacts`) skips by design when no saved jury
reports are present — `parser/runs/` is generated locally and not committed.

### What the tests run on

Two things, deliberately:

- **Synthetic dialogs built inside the test files.** Timings and events are chosen
  so the right answer is known by construction — e.g. a client turn that overlaps
  the agent by 0.6 s and outlasts it *must* be classified a barge-in, while "yeah"
  over the agent *must* be a backchannel and not stop the agent.
- **Whole call dumps** in [parser/samples/](parser/samples/), through the real
  adapters — this is what catches format-level breakage that unit tests miss.

### The scripted scenario

Both sample dumps are the same B2B real-estate cold call: the agent ("Anna", agency
"New Address") calls a lead, must qualify them on five gate topics (buy-or-rent,
rooms, location, budget, timeline), present options, handle a price objection, and
book a viewing. The client interrupts mid-pitch with *"And how many options do you
even have?"*, pushes back on price, and finally agrees to a viewing and hangs up.

Because the scenario is scripted, the expected outcome is known before any model
runs: the gate topics that *were* asked, the objection that *was* raised, the
booking that *did* happen. That is the ground truth the judges are checked against.

**The shipped samples are synthetic fixtures** in the real Retell and Vapi wire
formats, with placeholder URLs and account ids. Development and the eval runs below
were done against real platform dumps of scripted test calls (we played the client
ourselves); those dumps are not published, so no recording URLs or platform account
identifiers appear in this repository. The real dev calls were in Russian — the
parser handles both languages (see the RU/EN word lists in `eval_mvp.py`); the
shipped fixtures are in English.

| | Retell fixture | Vapi fixture |
|---|---:|---:|
| Turns (after ASR-fragment merge) | 30 | 22 |
| Response-latency samples | 13 | 9 |
| Our latency p50 / platform's own | 0.85 s / 0.90 s | 0.84 s / 0.90 s |
| Barge-ins (1 barrelled through, 1 yielded) | 2 | 1 |
| Backchannels / agent interruptions | 1 / 1 | 0 / 1 |
| TTS stalls / dead-air gaps | 4 / 2 | 2 / 1 |
| Agent speech rate | 146.7 wpm | 147.1 wpm |

---

## 2. Eval runs — the LLM jury

Three jury runs against the two scripted test calls, each judge a separate model
served by vLLM on a rented GPU box (the disk fits one model at a time, so judges
run sequentially and the panel is swapped between runs via `gpupanel`).

Every check is graded `pass` / `partial` / `fail` / `n/a` (scored 3/2/1, `n/a`
excluded from medians), and **every verdict must cite turn ids and a verbatim
quote** — so any of the 453 verdicts below can be hand-checked against the
transcript in seconds.

| Run | Judges | Checks | Verdicts | DISAGREE |
|---|---|---:|---:|---:|
| 2026-07-06 22:34 | Llama-3.1-8B, Qwen2.5-7B | 54 | 108 | 5 |
| 2026-07-07 05:28 | Llama-3.1-8B, Qwen2.5-7B, GLM-4-9B | 63 | 189 | 5 |
| 2026-07-07 06:27 | Qwen2.5-7B, GLM-4-9B, Phi-4-AWQ | 52 | 156 | 2 |
| **Total** | **5 distinct models** | **169** | **453** | **12** |

`DISAGREE` fires when the judges' spread on one check is ≥ 2 (i.e. one says `pass`
while another says `fail`). Those checks are routed to a human rather than averaged
into a number that hides the split.

### Judge models compared

| Model | Role |
|---|---|
| `Qwen/Qwen2.5-7B-Instruct` | Jury member (all 3 runs) |
| `THUDM/glm-4-9b-chat` | Jury member (runs 2–3) |
| `stelterlab/phi-4-AWQ` | Jury member (run 3) |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | Retired after run 2 |
| `gaunernst/gemma-3-12b-it-int4-awq` | Trialled, not promoted — generated until the context filled; the judge's `max_tokens` cap exists because of it |

### What the runs found

The jury was built because single judges were provably unreliable on this task, and
the runs documented **28 distinct failure modes** with stable ids — about 7 for the
voice agent itself and 21 for the judges/system. The full per-model catalogue and
the exact fix payloads are withheld in this public copy;
[parser/model-output-cons.md](parser/model-output-cons.md) carries the overview.

The most useful class of finding was judges **grading topics that never occurred**:
Phi-4 marking absent objection topics as `pass`, GLM-4 emitting all seven objection
topics as `n/a` spam, and the same judge reporting an objection under the
`objection` task while its own `funnel_progression` verdict said no objections were
raised. Objection-check counts on the same unchanged call swung between 5 and 11
across runs — the count itself was evidence of fabrication.

That produced config v3 (`FIX-J-OBJECTION-DISCIPLINE`, `FIX-J-OBJECTION-CONSISTENCY`)
— the loop in [parser/src/optimize.py](parser/src/optimize.py) closing on itself:
detect documented cons → greedy set-cover the smallest fix set → patch the config →
log to [parser/model-changes.md](parser/model-changes.md). The applied fix text lives
in [parser/config/eval_config.json](parser/config/eval_config.json) (withheld here;
replaced with a marker).

> **Not claimed:** that this fix measurably worked. Objection checks on the retell
> call went 11 → 6 between runs 2 and 3, but the judge panel changed in the same
> step (Llama out, Phi-4 in), so the two effects are confounded. A clean A/B needs
> the fix isolated across runs — that is Phase 5, and it is blocked on call volume.

### Example: code-measured scorecard rows

Produced by the system on one scripted test call (Phi-4 as judge), verdict
**🔴 issues (7 critical, 9 warnings)** across 38 scorecard rows — 16 code-measured,
22 LLM-judged:

| Metric | Value | Status |
|---|---|---|
| Response latency p50 | 1.30 s | 🟡 (0.5–1.5 s normal) |
| Latency spread | ±0.72 s | 🟡 (large spread → robotic) |
| Talk time ratio (agent/client) | 2.01 | 🔴 (>1.5 → agent dominates) |
| Barge-ins (client over agent) | 4 | — of which barrelled through: 1 |
| Agent interruptions of client | 2 | 🔴 |
| Dead air > 2 s | 12 (6 critical, >3 s) | 🔴 |
| TTS stalls | 7 | 🟡 |
| Speech rate | 141.7 wpm | 🟢 |
| Latency breakdown p50 | asr 0.21 / llm 0.71 / tts 0.20 s | — |

Note this is the *agent under test* scoring badly — which is the point of the
system. Reproduce the same shape on the shipped fixtures with
`py -3 parser\src\eval_mvp.py` (numbers differ: the fixtures are a different call).

---

## 3. Judge calibration vs. human labels — NOT YET RUN

This is the gap. Everything above measures judges against *each other* and against
a scripted scenario. It does **not** establish that a judge agrees with a human
grader — and until it does, no judge score here should be treated as trustworthy at
scale.

The machinery exists — [parser/src/calibrate.py](parser/src/calibrate.py), plus
label templates at [parser/labels/](parser/labels/) (26 checks for the retell call,
24 for vapi1) — but the label files are **empty templates** and calibration has
never been executed. The table below is the intended shape, kept here so the
methodology is reviewable before the numbers exist.

| Metric | Target | Result |
|---|---|---|
| Calls hand-labelled | 20–50 | TBD — not yet run |
| Checks labelled | — | TBD — not yet run |
| Judge vs. human agreement (raw %) | ≥ 85% | TBD — not yet run |
| Cohen's κ (chance-corrected) | ≥ 0.6 | TBD — not yet run |
| Judge leniency bias (judge − human, mean) | \|bias\| ≤ 0.2 | TBD — not yet run |
| Per-task κ (weakest task) | ≥ 0.4 | TBD — not yet run |
| Jury median vs. single judge, κ delta | > 0 | TBD — not yet run |

Method, once data exists: hand-label each check `pass`/`partial`/`fail`/`n/a`
without seeing the judge output; run `calibrate.py`; report raw agreement and κ per
task; treat κ < 0.4 on a task as "that rubric is not ready", not "that call is bad".

**Blocked on:** 20–50 real calls and two filled label files.

---

## 4. Deliberately not claimed

- **No calibration numbers.** See above — the labels are empty.
- **No A/B result.** Every call is tagged with its agent prompt hash and
  `optimize.py --versions` groups runs by it, but no before/after comparison has
  been run. The patched agent prompt from 2026-07-07 was generated, not deployed.
- **No cost or token accounting.** A 3-model jury costs roughly 3× a single judge
  and nothing here measures that yet.
- **Sample size is 2 calls.** The jury numbers above describe two scripted calls,
  not a population. They show the machinery works and what it catches — not how the
  agent performs in the field.
- **The eval-method lab is not mine.** Jury/median-vote and calibration patterns
  are borrowed from
  [atagents/local-llm-eval-lab](https://github.com/atagents/local-llm-eval-lab) by
  [atagents](https://github.com/atagents); its results are its own and are not
  reproduced here.
