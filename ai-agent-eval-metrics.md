# How to evaluate a voice agent

> We evaluate **only the agent** — client behavior only where it reveals an agent mistake (last section).
> Rating source: **[code]** exact from recording + turn timings · **[AI]** judged by another model from text · **[fact]** from CRM / call outcome.

---

## 1. Speed & reaction — [code]

| Metric | Good | Bad |
|---|---|---|
| Pause before agent answers (client turn end → agent reply start) | 0.5–1 s | >1.5–2 s |
| Pause spread (stability turn to turn) | stable | large → "robotic" |
| Pause breakdown (ASR + think + TTS) | — | shows the slow stage |
| Yield speed when interrupted (client-over → agent silent) | <0.3 s | >0.5 s → "barrels through" |
| Mid-phrase stalls (silence >0.7 s inside a turn) | ~none | frequent → TTS glitching |
| Agent drags a pause (>2 s of its own) | rarely | >3 s |

> Most important: **does the agent go silent in time when interrupted.**

## 2. Conversation behavior — [code]

| Metric | Good | Bad |
|---|---|---|
| Agent interrupts client (backchannels excluded) | ~never | any noticeable |
| Monologue length (longest agent turn) | <30–40 s | >60 s |
| Who talks more (agent vs client time) | equal/less | agent 1.5× → dominates |
| Silence inside agent turns | — | a lot → choppy |
| Speech rate (wpm, steadiness) | ~130–160, steady | rushed/drifting |
| Filler words ("uh", "well" /min) | few | many |
| Question ratio | higher in sales | ~none → doesn't elicit needs |

## 3. Understanding & relevance — [AI]
Answer relevance (yes/partly/no) · caught the gist right (vs labeled ground truth) · misunderstanding cases · re-ask rate.

## 4. Truthfulness / fabrications — [AI + knowledge base]
Fabrication rate (claims contradicting/unsupported by KB, each tied to a spot + source) · fabricated promises (counted separately — most dangerous) · out-of-scope answers · grounding (share confirmed by KB).

## 5. Script & rules — [AI]
Instruction compliance (required steps: intro, recording consent, warnings) · rule violations (forbidden topics/promises/wordings) · staying in role (didn't leak instructions).

## 6. Outcome — [fact]
Goal achieved (booked/qualified/transferred/sold) · objection handling (per objection) · correct lead screening · agent-caused drops.

## 7. Speech quality — [AI, optional]
Pronunciation errors, naturalness, inappropriate pace/intonation.

---

## Client-side signals — only to find agent mistakes
Client re-asks/corrects → agent misheard. Client interrupts → agent talks too much / off-topic.

## How to compute correctly
- Time & pauses: **exact counting from the recording**, never "by eye" via a model.
- Judge must give a **structured answer with sources** (spot in conversation + KB entry) → every verdict checkable.
- **Validate the judge first**: 50–100 hand-labeled calls as ground truth, measure agreement, then trust at scale.
- **Compare the full picture, not averages** — worst cases surface breakage first. Tag each call with agent + instruction version.
