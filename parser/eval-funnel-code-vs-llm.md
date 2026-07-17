# Funnel: what CODE checks vs what the LLM checks

> Started from: "can we check without an LLM whether the agent asked about rooms?"
> **Answer, verified on real Retell/Vapi dumps: NO.** No tool calls, no structured `rooms` field — only transcript + (Vapi) a platform-LLM summary. So "was rooms asked" is an LLM task.

## What platforms ACTUALLY return (verified vs `samples/`)

| Signal | Retell | Vapi |
|---|---|---|
| tool/function calls | `tool_calls: []` empty | none (system/bot/user only) |
| structured extraction | `custom_analysis_data: {}` empty | `analysis` = text summary + `successEvaluation` |
| captured variables | `collected_dynamic_variables`: node names only | `variableValues`: day/date/id only |
| funnel path | `node_transition`: single "Conversation" | `artifact.nodes: []` empty |
| **call outcome (present)** | `disconnection_reason`, `call_successful`, `in_voicemail`, `user_sentiment` | `endedReason`, `successEvaluation` |

Of the client's requirements (`intent, motivation, budget, location, timeline, property_type, rooms, floor_area, build_status, floor, features, heating, exclusions`) — **zero** arrive structured. Structurally the platform gives only **outcome** + **timing**.

## Core principle

Code is exact **only on structured signals**; from our platforms that's just the outcome. Everything about requirements lives in text → "did the agent ask X / what value" = language understanding = LLM.

> The LLM does not "judge the funnel". It only turns text into a structured `requirements` profile. Then deterministic CODE rules run over that profile (gate / funnel-skip / match).

```
[rare]   tool_calls  → requirements → CODE RULES → gate / funnel-skip / match
[always] transcript  → LLM extractor → requirements → CODE RULES → (same verdict)
```

Three tiers: **Code-exact** (tool call exists — none in our dumps, 100%) · **Code-approx** (keyword/regex — brittle, a hint only) · **LLM** (text only — the reliable path).

## Available today WITHOUT an LLM (from the dumps)
Outcome (Retell `disconnection_reason`/`call_successful`/`in_voicemail`; Vapi `endedReason`/`successEvaluation`) + all timing/acoustics `eval_mvp.py` computes. (`user_sentiment`/`successEvaluation` are the platform's own AI, but for us just ready fields.)
**Not here:** no booking event, no stage path, no requirement field.

## Deterministic CODE rules — but their INPUT is empty today
Pure code, but need a filled profile / booking events absent from raw dumps → today an LLM extractor must run first:
- **Funnel-skip:** `book_viewing` before gate fields filled (no booking event in dumps).
- **Match-violation:** booked property violates `exclusions`/`features`/`type` (no property attrs in dumps).
- **Legal transitions, tool-arg validity, completeness (N/M)** (no state_path/tool-calls in dumps).

## What ONLY the LLM does (from text)
Extract profile values from free speech (`rooms=2` from "a two-room", `budget` from "up to twelve", `exclusions` from "just not the first floor") · "did the agent ask about X" for any phrasing · quality/meaning (needs elicitation, property match, personalization to motivation, respecting exclusions, objection handling).

## Field by field: who can check "asked/captured"
All 13 fields are **absent structurally** in our dumps. Keyword works **decently** only for concrete nouns (type, rooms, features), **poorly** for motivation, timeline, build_status, and especially **exclusions** (negation). And even "decently" can't tell "agent asked" from "it came up". So keyword = hint, not metric. A field becomes structural **only** if the client adds a `qualify_lead` tool — none in our dumps.

## Practical architecture
1. **LLM extractor** (cheap): text → `requirements` + "asked about X" flags. On raw dumps this is mandatory. Extraction, not "judging the funnel".
2. **Code rules**: gate / funnel-skip / match-violation / completeness — identical for tool- and LLM-source. Tag `funnel_source ∈ {tools, llm, approx}`.
3. **Judge** (separate): elicitation, matching, personalization, respecting exclusions.
4. **Code without LLM today**: outcome + all timing/acoustics.

Bottom line: **code answers "within the rules?" + timing/outcome; the LLM answers "what was said, which requirements, how well".** The requirements profile comes entirely from the LLM.
