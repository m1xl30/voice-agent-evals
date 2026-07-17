# Model change log

Every change that alters what a model sees or how its output is treated — judge
rubrics/preambles, eval config, the voice agent's system prompt. Newest first.
`optimize.py --apply` appends entries here automatically; manual edits welcome
(keep the format). Why it exists: when a metric moves, this file answers "what
changed for the models between those two runs".

Format per entry: date · who/what applied it · the change · why (con ids from
`model-output-cons.md`) · how to verify.

---

## 2026-07-07 — optimize.py --apply — agent system prompt patch PROPOSED (not yet live)

- **Change:** patched Anna/"New Address" prompt written to
  `runs/optimize/agent_prompt_970bc69b1f11_to_05ea16fb49d3.md` — the original
  Vapi embedded prompt + 5 appended rules: close ritual, gate-before-booking,
  present options first, one-question-at-a-time, return-to-goal.
- **Why:** AGENT-1..5, AGENT-7 (unanimous partial CTA on both calls, 2–3 of 5
  gate questions asked, funnel skip on vapi1, thin presentation, interrogation
  feel, lost goal after interruptions).
- **Status:** file generated; NOT applied on any platform yet. Apply in the Vapi
  assistant settings (and/or paste the same rules into the Retell agent prompt —
  its `agent_version` bumps automatically).
- **Verify:** new calls carry `meta.prompt_version = 05ea16fb49d3` (Vapi) /
  higher `agent_version` (Retell); `optimize.py --versions` groups them; compare
  jury medians new-vs-old, expect the AGENT-* issue count to drop.

## 2026-07-07 — optimize.py --apply — judge config v3 (`config/eval_config.json`)

- **Change (rubric extra, `objection` task):** applied `FIX-J-OBJECTION-DISCIPLINE`
  (tuned payload withheld in the public repo).
  **Why:** PHI-1/PHI-2 (Phi-4 graded absent topics as pass), GLM-2 (all-7-topics
  n/a spam), J-FABRICATED-TOPIC, J-CONTRADICTION-OBJ.
- **Change (rubric extra, `funnel_progression` task):** applied
  `FIX-J-OBJECTION-CONSISTENCY` (tuned payload withheld in the public repo).
  **Why:** QWEN-3, SYS-4, J-CONTRADICTION-FUNNEL (objection found by the
  objection task while the same judge's funnel verdict said "no objections").
- **Change (common preamble extra, ALL tasks):** applied `FIX-J-NA-POLICY`
  (tuned payload withheld in the public repo).
  **Why:** QWEN-2, GLM-3, SYS-3, J-NA-OVERUSE (n/a as an "unsure" escape hatch).
- **Cache impact:** the preamble extra changes EVERY task's system prompt, so the
  entire judge cache re-runs on the next real run (~13 requests/model: Qwen ~136 s,
  GLM ~117 s, Phi-4 ~235 s).
- **Verify:** rerun `jury.py --run` per judge + `--report`, then `optimize.py` —
  expect J-FABRICATED-TOPIC / J-CONTRADICTION-* / J-NA-OVERUSE counts to drop
  without agent-side medians shifting (judge fixes must not move agent scores).

## 2026-07-07 — manual (this session) — embedded script fed to script_compliance

- **Change:** `judge_call` now passes the Vapi-embedded agent prompt as the
  script (`config: judge.use_embedded_script = true`), so `script_compliance`
  runs in FULL mode against the real script instead of the generic reduced list.
- **Why:** the dump carries the ground-truth instructions; judging against a
  generic checklist wastes them.
- **Side effects:** full-mode check names are free-form → that task's rows stop
  aligning across judges in the jury matrix (known trade-off; the reduced-mode
  enum still applies to Retell calls, which embed no prompt). Vapi
  script_compliance cache re-runs next real run.
- **Rollback:** set `judge.use_embedded_script` to `false` in the config.

## 2026-07-07 — manual (this session) — funnel rules moved to config

- **Change:** `rules.py` gate fields + completeness fields now come from
  `config/eval_config.json → funnel.*` (values unchanged: same 5 gate fields,
  same 13 required fields — behavior identical, surface now editable).
- **Why:** a client's funnel change must be a config edit, not a code edit; the
  optimizer needs a mutable surface for rules.

## 2026-07-07 (earlier, plan §2c) — manual — check names schema-enforced

- **Change:** enum on `checks[].name` per task, `maxItems` cap, `max_tokens` cap
  (`LLM_MAX_TOKENS`, default 2000), retry keeps user/assistant alternation.
- **Why:** GLM-1/LLAMA-3 free-form naming broke jury row alignment; the enum
  immediately caught Qwen's invented `return_T27`.
- **Residue:** pre-enum cached runs still pollute reports (SYS-1) until purged
  and re-run — see FIX-OPS-PURGE-STALE.
