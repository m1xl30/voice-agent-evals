# LLM-only metrics — what only the model can rate, and what each needs

> **Purpose.** These are the rating criteria that live in the **conversation content**, so
> only the LLM can produce them (code can't measure meaning). For each metric: **what it
> rates**, **what it needs to proceed** (inputs / reference material), and **how it degrades**
> when a reference is missing. The second half of this file is the companion **input-
> degradation cases** (who handles what when timing/audio data is missing) — that answers
> "when data is absent"; this first half answers "which metrics are the LLM's alone".
>
> **Status: DRAFT for review.**

---

## Shared prerequisites (every LLM metric needs these)

- **Role-labeled transcript** (agent/client per turn). If roles are missing → run role
  attribution first (see degradation case A2/D2 below).
- **Serialized as numbered, timestamped turns** — `T07 [45.2–48.1] client: …` — so every
  verdict can cite `evidence_turns` and be hand-checked.
- **The requirements-profile extractor** (`extract_profile`) is a shared dependency for the
  needs / funnel / benefit metrics — run once per call, reuse the result.
- **Uniform verdict schema**: `checks[]` with `verdict (pass/partial/fail/n-a) · score 1–5 ·
  evidence_turns · quote · reason`.
- **Judge runner**: LM Studio (`temperature=0`, `response_format=json_schema`); jury-median
  across models later for unstable tasks.

Reference material each metric may additionally need (this is the "what it also needs"):
`script_ref` (system prompt) · `knowledge_base` · `brand/offer reference` · `CRM/client card`
· `code-detected events` (barge-ins) · `audio` (for voice quality). If a reference is absent,
the metric runs in a **reduced** mode rather than failing.

---

## The LLM-only metrics

| # | Metric | What it rates | Needs to proceed (beyond the transcript) | If reference missing |
|---|---|---|---|---|
| 1 | **CTA / close** | did the agent propose a concrete next step (booking, payment, meeting) and push to close; did the client agree | — (transcript enough to detect a CTA) · `script_ref` to check it's the *intended* CTA · structured outcome/booking event if present | detect CTA generically; can't verify it's the scripted one |
| 2 | **Objection handling** | per objection: detected → handled with an argument → moved forward or lost | — · `script_ref` for the *expected* objections | rate handling of whatever objections appear |
| 3 | **Requirements profile** (13 fields: rooms/budget/intent/…) | extract values from free speech + "asked about X" flags | — (transcript only) | n/a — always available; it's the extractor others depend on |
| 4 | **Needs discovery** | did the agent ask the key qualifying questions and grasp the client's task | the extracted **profile** (#3) · `script_ref` for the required-question list | rate against a default cold-call question set |
| 5 | **Funnel progression** | passed stages greeting → discovery → presentation → objections → close; where it stuck | `script_ref` funnel-stage definition | use a default stage model; less client-specific |
| 6 | **Return-to-goal after interruption** (hybrid) | after being interrupted / topic-changed, did the agent return to the sale / next step | **code-detected interruption events** (barge-ins from `analyze_overlaps`) + transcript | no interruption events → n/a (do NOT invent them) |
| 7 | **Script / instruction compliance** | required steps done (intro, recording consent, warnings); rule violations; stayed in role; didn't leak instructions | `script_ref` (system prompt) | reduced: generic best-practice checklist only |
| 8 | **Understanding / answer relevance** | did the agent answer what was said; misunderstanding cases; re-ask rate | — · labeled ground truth for "caught the gist right" | skip the gist-accuracy check; keep relevance + re-asks |
| 9 | **Grounding / fabrications** | claims contradicting or unsupported by facts; **fabricated promises**; out-of-scope answers | `knowledge_base` | reduced: internal contradictions + fabricated promises only (no external fact-check) |
| 10 | **Brand / offer alignment** | said something off-brand; distorted the offer or price | `brand/offer reference` | can't run; needs the client's positioning |
| 11 | **Context retention** | reply matches what was discussed; didn't lose the thread | — (transcript only) | full |
| 12 | **Benefit presentation** | named a benefit matched to the need, not just facts | the extracted **needs profile** (#3/#4) | rate generic benefit-vs-facts without need-matching |
| 13 | **Tone / pushiness** | pushy and aggressive vs passive | — (transcript only) | full |
| 14 | **Personalization** | used the name, details, the client's own words | — · `CRM/client card` for the true name/details | rate use of in-call details only |
| 15 | **Outcome / disposition** (when structured absent, case E2) | goal achieved; disposition (booked/qualified/…) | — · structured outcome if the platform has it (then code, not LLM) | full from text |
| 16 | **Speech quality** (optional) | pronunciation, naturalness, pace, intonation | **audio** (not just text) + an audio-capable model | can't run on text alone |

Notes on the tricky ones:

- **CTA (#1)** is the case the user flagged: many source systems won't return a structured
  outcome, so the LLM must decide from the text whether the agent actually asked for the next
  step and whether the client agreed. If a booking/outcome signal *is* present, code uses it
  and the LLM verdict becomes a cross-check.
- **Return-to-goal (#6)** is **hybrid**, not pure LLM: the interruption *event* comes from code
  (timing), the LLM only judges the *meaning* ("did it return"). No event → no verdict.
- **Grounding (#9)** and **compliance (#7)** each have a **full** mode (with KB / script) and a
  **reduced** mode (without) — the reduced mode is still worth running.
- **Speech quality (#16)** is the one "LLM" metric that needs **audio**, not text — it's out of
  scope until an audio-capable judge is added.

**Cold-call build priority** (chosen earlier): #1 CTA, #2 objection, #3 profile, #4 needs
discovery, #5 funnel, #6 return-to-goal, #7 script compliance. The rest follow in a later batch.

---

## Companion: input-degradation cases (when data is missing)

> Every case where a source system gives less than the ideal input, and **all** the ways to
> handle each (code / diarization / VAD / own ASR / LLM / leave `n/a`). Some cases the LLM
> handles; timing cases it must not.

### The ideal input (baseline all cases degrade from)

Stereo audio (separate agent/client channels) · per-word timestamps · internal events
(asr_final / llm_first_token / tts_first_byte) · role-labeled transcript · structured outcome ·
knowledge base · system prompt / script. Retell and Vapi give most of this; smaller or custom
systems (LiveKit, Pipecat, Twilio, in-house) give much less. Each `capabilities` flag in the
canonical format (`eval-canonical-format.md` §3) is one degradation axis below.

### Axis A — Audio channels

| Case | What we lose | Handling (best → fallback) | LLM's role |
|---|---|---|---|
| **A1. Stereo** (ideal) | nothing | exact who-speaks-when from channels | — |
| **A2. Mono** (one mixed track) | exact overlap / interruption attribution | (a) **diarization** (VAD + speaker clustering, e.g. pyannote); (b) role-labeled transcript if present; (c) **LLM role attribution** from text | fallback for roles only; timing stays **approximate**, never LLM |
| **A3. No audio** (transcript only) | all acoustic metrics | rely on transcript timestamps (Axis B); else those metrics → **n/a** | — (semantic metrics unaffected) |

### Axis B — Timestamps

| Case | What we lose | Handling | LLM's role |
|---|---|---|---|
| **B1. Per-word** (ideal) | nothing | stalls, intra-turn silence, precise overlaps | — |
| **B2. Turn-level only** | word-level: TTS stalls, intra-turn silence, exact overlap precision | latency / talk-ratio / monologue / dead-air still computable; word-level → **n/a** or own **forced alignment / ASR** | none |
| **B3. No timestamps** (bare text) | **all** timing | own **ASR on audio** if audio exists; else all timing → **n/a** | none for timing |

### Axis C — Internal events (asr/llm/tts stage timings)

| Case | What we lose | Handling | LLM's role |
|---|---|---|---|
| **C1. Present** | nothing | per-stage latency breakdown | — |
| **C2. Absent** | stage breakdown | end-to-end latency from audio/turn ts (coarser); breakdown → **n/a** | none — no "by eye" timing |

### Axis D — Transcript

| Case | What we lose | Handling | LLM's role |
|---|---|---|---|
| **D1. Role-labeled** (ideal) | nothing | agent/client per turn | — |
| **D2. No roles** | who said what | (a) **diarization** from audio; (b) **LLM role attribution** | fallback |
| **D3. No transcript** (audio only) | everything text/semantic | own **ASR** (Whisper / Groq) → transcript + word ts (adapter D) | none — ASR is the fix |

### Axis E — Outcome

| Case | What we lose | Handling | LLM's role |
|---|---|---|---|
| **E1. Structured** | nothing | code maps it directly | — |
| **E2. Absent** | goal achieved / disposition / CTA reached | **LLM from text** (did the agent make a CTA, did the client agree) | **primary** — see metric #1/#15 above |

### Axis F — Requirement fields

| Case | What we lose | Handling | LLM's role |
|---|---|---|---|
| **F1. Tool calls present** (rare) | nothing | direct map → profile | — |
| **F2. Absent** (all our dumps) | the requirements profile | **LLM extractor** → profile + "asked about X"; then **same code rules** run | **primary** — metric #3 |

### Axis G — Knowledge base

| Case | What we lose | Handling | LLM's role |
|---|---|---|---|
| **G1. Present** | nothing | full grounding / fact-check | LLM + KB |
| **G2. Absent** | grounding, fact-check | **reduced**: LLM flags internal contradictions + fabricated promises without a KB | partial — metric #9 |

### Axis H — Script / system prompt

| Case | What we lose | Handling | LLM's role |
|---|---|---|---|
| **H1. Present** | nothing | check required steps against the client's script | LLM + script |
| **H2. Absent** | client-specific compliance | **reduced**: generic best-practice checklist | partial — metric #7 |

### Cross-cutting robustness cases

- **Low ASR quality / mixed language** — brittle code metrics (fillers, question ratio via
  regex/dict) degrade → **LLM cross-check** of the same signal; flag low-confidence spans.
- **Very short / voicemail / no-answer call** — most metrics n/a by design; outcome still
  classifiable. Capability gate returns n/a with a reason; don't force verdicts.
- **Tools used mid-call but no log** — funnel path unknown → same as F2 (LLM reconstructs),
  tag `funnel_source = llm`.

### Governing rule

**Semantic/content gaps (outcome, requirements, CTA, objection, script, grounding) → the LLM
is the robust path.** **Timing/acoustic gaps (latency, interruptions, stalls) → code, VAD,
diarization, or own ASR — else `n/a`, never the LLM.**

### Open decisions

- Mono default: invest in **diarization** now, or lean on platform role labels + accept
  approximate timing? (ties into the open question at the end of `eval-canonical-format.md`)
- Own-ASR fallback (adapter D): build now, or require platforms to provide a transcript?
- How much of the G2/H2 "reduced checks" is worth doing before a KB / script exists?

---

> **Next:** once the LLM-only metric list and its "needs to proceed" column are agreed, we
> design the LLM handling plan — for each metric, the task, input serialization, and verdict
> schema.
