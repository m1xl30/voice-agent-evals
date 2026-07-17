# How the system works — service structure, no code

> What this is: an **evaluation service for B2B real-estate cold-calling voice agents**
> (qualify the lead → book a viewing). It takes raw call data from any voice platform and
> produces an auditable judgment: does the agent talk well (timing), sell well (semantics),
> follow the rules (funnel), and is version B better than version A.

---

## 1. What the system relies on (foundations)

1. **Platform JSON dumps are the raw material.** Retell/Vapi (and later others) return, per
   call: role-labeled transcript, timestamps (per-word on good platforms), latency internals,
   recordings, end reason, their own "success" bit. Verified on real dumps: **none of the
   sales substance** (was budget asked? objection handled? CTA made?) arrives structured —
   it lives only in the transcript text.
2. **One canonical format as the contract.** Every source is normalized by an adapter into
   the same shape (turns + events + outcome + capability flags). Everything downstream is
   source-agnostic: metrics don't know or care which platform the call came from.
3. **Two extractors, strict division of labor:**
   - **Code** measures everything time-based exactly (latency, interruptions both ways, dead
     air, talk ratio, TTS stalls). A model is never asked to estimate time "by eye".
   - **The LLM judge** reads only the transcript text and produces the semantic layer:
     the client-requirements profile (13 fields), CTA/close, objection handling, needs
     discovery, funnel stages, script compliance. It cites turn ids + quotes as evidence.
4. **Deterministic rules over the LLM's output.** The LLM only *extracts* ("client wants
   2 rooms, budget 12M, viewing agreed"); pure code rules then *judge* it (gate fields
   filled? booked before qualifying? profile completeness N/13). Same rules regardless of
   whether the data came from tool calls or the LLM.
5. **Capability flags + graceful degradation.** Each adapter declares what the source
   actually provides. A metric whose inputs are missing returns `n/a` with a reason —
   never crashes, never gets guessed by the LLM.
6. **Ground truth before trust.** Scripted test calls (we play the client, so we know the
   right answers) plus hand-labeled real calls calibrate the judge before its scores are
   trusted at scale.
7. **Open-source LLM on rented GPU, provider-agnostic.** The judge speaks the standard
   OpenAI-compatible protocol with a forced JSON schema; LM Studio locally, Vast/RunPod
   serverless in production — switching is 3 environment variables. Data stays ours:
   only transcript text goes to the model, no audio, no client database.

## 2. The pipeline (what happens to one call)

```
platform API/webhook          (Retell / Vapi / later: Bland, raw audio)
        │  raw JSON dump
        ▼
[1] ADAPTER          → canonical call: turns, meta, capabilities, audio refs
        ▼
[2] CODE METRICS     → latency p50/p90, interruptions both ways, dead air,
                       talk ratio, wpm, stalls…  (deterministic, exact)
        ▼
[3] SERIALIZER       → numbered transcript for the LLM:
                       "T07 [45.2-48.1] client: And how many options? (barge-in)"
        ▼
[4] LLM JUDGE        → profile (13 fields) + verdicts per task
    (GPU endpoint)     each check: pass/partial/fail/n-a + score 1-5
                       + evidence turn ids + quote        ← auditable
        ▼
[5] RULES            → gate passed? funnel-skip? completeness N/13
        ▼
[6] SCORECARD        → one card, one scale (🟢/🟡/🔴) for code AND LLM rows
                       + per-call JSON artifact (self-contained: turns with ids,
                       metrics, verdicts, profile, rules)
        ▼
[7] AGGREGATION      → table across calls: compare agent versions, surface
    (next phase)       worst calls first, catch regressions
```

Steps 1–3, 5–6 run on our machine in milliseconds. Step 4 is the only paid/GPU step and
it's cached — re-running an eval with tweaked thresholds costs nothing.

## 3. How we use it on our data (operating workflow)

**Mode A — single-call QA.** A call happened → dump is pulled by call id → pipeline runs →
a scorecard says what was wrong (e.g. "agent dominated 2:1, ignored the price objection,
never proposed a time") with quotes to verify by hand. Used by whoever tunes the agent.

**Mode B — batch over a period.** All calls for a day/week → pipeline over each → flat
table. Questions it answers: what % of calls reached a CTA, where does the funnel stick,
which calls are the worst (they get listened to first). Replaces a manager listening to
hundreds of calls.

**Mode C — version comparison (the core eval use).** The agent's prompt/voice/model
changed → run the same eval over version A's calls and version B's calls → compare
distributions (p50/p90, verdict rates), worst-cases first, not averages. Ship/rollback
decision with evidence. Every call is tagged `agent_version`/`prompt_hash` for exactly this.

**Calibration loop (before trusting Mode B/C at scale).** Scripted calls with known
answers → hand-label 20–50 real calls → measure judge-vs-human agreement per task → tune
rubrics → only then rely on the scores. Re-calibrate when the judge model changes (that's
why the model+version is pinned).

**Client-specific references plug in, they don't rebuild.** The client's sales script →
script-compliance goes from generic checklist to exact step checking; knowledge base →
fabrication checks gain grounding; CRM outcome → booking truth stops depending on the
platform's bit. Each reference just unlocks a deeper mode of an existing task.

## 4. Deployment topology (who runs where)

- **Eval core + data: our machine / cheap always-on box.** Dumps, canonical calls,
  artifacts, judge cache, ground-truth labels — plain files (later Parquet/DB). Nothing of
  this lives on a GPU.
- **LLM judge: serverless GPU endpoint (Vast/RunPod, vLLM, pinned open-source model).**
  Stateless: transcript in → JSON verdict out. Scale-to-zero: idle costs $0. Local
  LM Studio is the free dev fallback — same protocol.
- **Privacy line:** only transcript text crosses to the GPU box; recordings, client KB and
  CRM data never leave our storage.

## 5. Why the results can be trusted (design guarantees)

- **Determinism where possible** — all timing metrics are exact arithmetic, reproducible.
- **Evidence everywhere** — every LLM verdict carries turn ids + a quote; artifacts store
  the same turn ids, so any claim is checkable in seconds.
- **Schema-forced answers** — the model physically cannot reply outside the JSON contract;
  a malformed reply gets one retry, then an honest `n/a` (never a crash, never a guess).
- **No silent drift** — 140 offline tests incl. numeric snapshots of real dumps; a refactor
  that changes a metric fails CI; a changed rubric/script invalidates the verdict cache.
- **Calibrated, pinned judge** — scores mean something because they were measured against
  humans on a pinned model version.

## 6. Where we are / what's next

Everything through the scorecard (steps 1–6) is built and green offline; the judge runs
against a mock endpoint. The only missing piece is the live GPU endpoint (Vast payment),
then: first real run vs the scripted ground truth → calibration → aggregation (step 7).
