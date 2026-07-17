# Report: data sources and result packaging

## Part 1. What comes from the recording vs from outside

**From the recording** (audio + VAD + transcript): end-to-end latency (no per-stage breakdown), pauses/dead air/TTS stalls, who-talks-how-much + monologue + interruptions (exact if channels are separate), speech rate/fillers/question ratio, the transcript itself (basis for meaning metrics), voice quality.

**From external sources:**

| Source | What it gives |
|---|---|
| Bot logs / platform | latency breakdown (ASR → think → TTS): where it lags |
| Platform | end reason, who hung up: agent-caused drops |
| CRM | outcome (booked/qualified/transferred/sold): goal & conversion |
| Knowledge base | fact-check the bot's claims: fabrications, grounding |
| System prompt / script | required steps: scenario compliance |
| Metadata | bot & instruction version: version compare, regressions |

Both needed together: **fact-check** = transcript + KB; **precise latency breakdown** = log events (recording can't give it).

### Marketing metrics (sales view) — [AI judge over text + client's sales script]
Brand/offer alignment · context retention · **return to goal after interruption** (main conversion leak) · needs discovery · benefit presentation · objection handling · call-to-action & close · funnel progression · tone/pushiness · personalization.

Method: AI judge checks the transcript against the client's script (brand message, offer, funnel stages, required questions). "Return to goal after interruption" links the interruption event (timeline) with meaning (did it return in later turns). Every verdict cites a spot in the conversation. Calibrate on labeled good/bad calls.

> Works only if the client provides their sales script + offer. Without a reference — only generic things (returned to topic? was there a CTA?), not "fits your positioning".

---

## Part 2. Packaging the result — three layers, not one format

| Option | Pros | Cons |
|---|---|---|
| Plain JSON | universal, readable, flexible | no field/type guarantees, drifts, late errors |
| JSON + schema | fixed contract, junk rejected at input, readable | must maintain the schema |
| Typed model (ORM-style) | type checks in code, DB-friendly | language-bound, sync with schema |
| Binary + schema (Protobuf/Avro) | fast, small, strict versioning | not human-readable, more tooling |
| Columnar (Parquet) | fast analytics over millions of rows | not for real-time exchange |

**Recommendation:**
1. **Between services: JSON + schema** — our single conversation format; schema guards against malformed data.
2. **Inside a service: typed model** — same format as typed objects; convenient for calculators + DB.
3. **Dashboards/analytics: columnar (Parquet)** — fast reports over many calls.

Protobuf/Avro only if a real high-volume stream appears. **In one line:** outside JSON+schema, inside typed objects, analytics columnar.
