# Model output cons — overview

> **Public-repo note.** This file normally holds the full catalogue of every
> documented failure mode (per-model evidence tables) and the con→fix map with the
> exact tuned fix payloads. That catalogue and those payloads are the core IP of
> this project and are **withheld here**. What follows is a high-level overview of
> what the file does and what the model comparison found; the machinery that
> consumes it (detectors + greedy fix search in `src/optimize.py`) is public and
> fully tested.

## What this file does

It is the human-readable contract for the improvement loop: it **detects and
compares the models in the system** and catalogues, with stable ids, every way
their output goes wrong. There are two kinds of "model output":

- **judge outputs** — what the LLM judges (Qwen / GLM / Phi-4) say about a call;
  their verdicts can be wrong in *model-specific* ways;
- **agent outputs** — the voice agent's own behaviour in the call, which is what
  the eval exists to measure.

Each catalogued con has an id. `src/optimize.py` implements a **detector** per con
(finds it in saved jury artifacts) and a **fix** per con (a rubric/config or
agent-prompt edit), then greedily searches for the smallest fix set covering the
detected issues. Roughly **28 failure modes** are catalogued — about **7 on the
agent side** and **21 across the judges and the jury/system**.

## Which judge did better, which worse (summary)

- **Phi-4-AWQ** — best at matching the scripted ground truth, but **fabricates
  verdicts for topics that never occurred** (grades absent objections as pass) and
  is the **slowest by ~2×**. Net: accurate when right, but needs strict topic
  discipline and costs the most latency.
- **Qwen2.5-7B** — **reliable verdicts**, the jury workhorse; weak spots are a
  noisy/uncalibrated `score` field and occasionally imprecise `evidence_turns`.
- **GLM-4-9B** — decent, but **loose with required check naming** and prone to
  **`n/a` over-use** and over-producing the objection checklist, which can *miss* a
  real objection.
- **Llama-3.1-8B** — **retired.** Over-invented objections, free-form check names,
  and the slowest/outlier in most jury splits; replaced by Phi-4.

The system-level lessons (not any one model's fault): `n/a` is semantically
overloaded, single-vote rows can masquerade as consensus, objection existence was
decided in two independent places (so one judge could contradict itself), and the
1–5 `score` is uncalibrated today — verdict is the only trustworthy signal.

## How the fixes are applied (mechanisms)

Each con maps to a fix with one of these mechanisms — the *structure* is public in
`src/optimize.py`; the tuned *text* of each fix is withheld:

- **rubric extra** — text appended to one judge task's rubric via
  `config/eval_config.json → judge.rubric_extras` (the cache auto-invalidates:
  its key hashes the rubric text).
- **common extra** — text appended to the shared judge preamble.
- **rules config** — `funnel.gate_fields` / `funnel.required_fields` edits.
- **agent prompt edit** — a concrete instruction appended to the voice agent's
  system prompt (Vapi embeds it in dumps → patch + hash-track; Retell → track
  `agent_version`).
- **ops** — not a prompt problem: rerun, purge cache, or a code change.

## How this stays adjustable

`config/eval_config.json` is the single mutable surface: funnel fields, rubric
extras, judge preamble extras, embedded-script usage. `optimize.py --apply` edits
it; humans can too. Because the judge cache hashes rubric+payload, any config edit
re-judges exactly the affected tasks and nothing else. The voice agent's prompt is
tracked per call (`meta.prompt_version`), so runs group by prompt version and A/B
comparison of a patched prompt is mechanical.
