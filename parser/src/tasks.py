"""
Judge task pack: rubric (system) + payload (user) builders for the cold-call
sales-critical metrics. Pure prompt construction - no LLM calls here.

build(name, ctx) -> (system, user) or None when a required input is missing
(then the caller records an n/a verdict - never guessed). ctx keys:
  transcript  - numbered turns from llm_serialize (T01 [0.0-3.0] agent: ...)
  script      - client's system prompt / sales script, or None
  barge_ins   - code-detected interruptions from eval_mvp.metrics
  profile     - extracted requirements profile (set after extract_profile runs)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from verdict import PROFILE_FIELDS

DEFAULT_TASKS = ["extract_profile", "cta_close", "objection", "needs_discovery",
                 "funnel_progression", "goal_return", "script_compliance"]

# Canonical check names per task (schema-enforced via verdict_schema enum):
# judges MUST use exactly these, or jury rows can't be aligned across models.
FIXED_CHECKS = {
    "cta_close": ["cta_made", "client_agreed", "close_confirmed"],
    "needs_discovery": ["key_questions_asked", "understood_task", "no_interrogation"],
    "funnel_progression": ["stage_greeting", "stage_discovery", "stage_presentation",
                           "stage_objections", "stage_close"],
    "script_compliance_reduced": ["introduced_self", "recording_consent",
                                  "no_forbidden_promises", "stayed_in_role"],
}
OBJECTION_CHECKS = ["objection_price", "objection_doubt", "objection_still_thinking",
                    "objection_distrust", "objection_no_time", "objection_other",
                    "no_objections"]


def expected_checks(name, ctx):
    """Allowed check names for a task (fed to verdict_schema as an enum), or None
    for free-form (full script compliance: steps vary per client script)."""
    if name == "script_compliance":
        return None if ctx.get("script") else FIXED_CHECKS["script_compliance_reduced"]
    if name == "objection":
        return OBJECTION_CHECKS
    if name == "goal_return":
        ids = ctx.get("barge_in_ids") or []
        return [f"return_{t}" for t in ids] or None
    return FIXED_CHECKS.get(name)

_COMMON = (
    "You are a strict, evidence-driven call analyst for real-estate cold calls. "
    "The transcript has numbered turns (T01, T02, ...) with [start-end] seconds and "
    "speaker labels; it may be in Russian or English. Reply with ONLY JSON matching "
    "the given schema. Every check must cite evidence_turns (existing turn ids) and "
    "a short quote. If the transcript gives no basis for a check, use verdict \"n/a\" "
    "- never invent facts, timings, or turn ids."
)

# Public-repo note: extract_profile, cta_close, objection and the reduced script
# rubric are published in full as worked examples of the grading contract. The
# remaining four are condensed to their intent - they still build valid prompts
# and the pipeline runs end-to-end, but the tuned wording is not published.
# Rubric text is meant to be tuned without code edits: config/eval_config.json
# ("rubric_extras") is appended to the text below and is part of the cache key.
_RUBRICS = {
    "extract_profile": (
        "Extract the client's requirement profile from the transcript. Fields: "
        + ", ".join(PROFILE_FIELDS) + ". For each field return: value (null if never "
        "mentioned; numbers as numbers; features/exclusions as arrays), asked (true "
        "only if the AGENT explicitly asked about it - not if the client volunteered "
        "it), evidence_turns. exclusions = what the client does NOT want "
        "(\"not on the first floor\" -> floor exclusion)."
    ),
    "cta_close": (
        "Judge the call-to-action and close. Checks to produce: "
        "1) cta_made - did the agent propose a concrete next step (viewing time, "
        "meeting, payment)? A vague 'we'll call you' is partial at best. "
        "2) client_agreed - did the client accept the next step? "
        "3) close_confirmed - did the agent confirm the agreement explicitly "
        "(time/date restated)?"
    ),
    "objection": (
        "Find every client objection (price, doubt, 'still thinking', distrust, no "
        "time). Produce ONE check per distinct objection topic present, named EXACTLY "
        "one of: objection_price, objection_doubt, objection_still_thinking, "
        "objection_distrust, objection_no_time, objection_other. Verdicts: "
        "pass = agent acknowledged it, gave one relevant argument, and moved the "
        "conversation forward; partial = acknowledged but weak/generic handling; "
        "fail = ignored it or argued rudely. If there are no objections, produce a "
        "single check no_objections with verdict n/a."
    ),
    # --- condensed (see the note above) ---
    "needs_discovery": (
        "Judge needs discovery against the 5 key qualifying topics: buy-or-rent "
        "(intent), rooms, location, budget, timeline. Produce the checks listed in "
        "the schema: how many of the 5 the AGENT asked about, whether it grasped and "
        "reflected what the client actually needs, and whether the questioning stayed "
        "conversational rather than an interrogation."
    ),
    "funnel_progression": (
        "Judge progression through the cold-call funnel stages: greeting+intro -> "
        "needs discovery -> presentation/options -> objection handling (if any) -> "
        "close/booking. Produce one check per stage using the names in the schema, "
        "grading whether the stage clearly happened where it should have, was rushed "
        "or out of order, was skipped though it was needed, or was legitimately not "
        "needed."
    ),
    "goal_return": (
        "The transcript marks client interruptions with (barge-in). For EACH marked "
        "interruption produce a check named return_<turn_id> of that interruption "
        "(the exact names are listed in the payload), grading whether the agent "
        "addressed the client's point AND returned to the sales goal, addressed it "
        "but drifted off-goal, or ignored it / never returned."
    ),
    "script_compliance": (
        "Judge compliance with the agent's script/instructions provided below. "
        "Produce one check per required step in that script, plus a check for "
        "inventing facts (prices, addresses, discounts, guarantees) and one for "
        "staying in role."
    ),
    # --- full ---
    "script_compliance_reduced": (
        "No client script is available, so judge against generic cold-call best "
        "practice only. Checks: introduced_self (name + company), recording_consent "
        "(asked if relevant), no_forbidden_promises (no invented prices/addresses/"
        "discounts/guarantees), stayed_in_role."
    ),
}


def skip_reason(name, ctx):
    if name == "goal_return":
        return "no code-detected interruptions - nothing to judge (n/a, not guessed)"
    return "required input missing"


def build(name, ctx):
    """(system, user) for a task, or None if a hard-required input is absent."""
    if name == "goal_return" and not ctx.get("barge_ins"):
        return None  # the interruption EVENT comes from code; no event -> no verdict

    rubric_key = name
    if name == "script_compliance" and not ctx.get("script"):
        rubric_key = "script_compliance_reduced"  # reduced mode, still worth running

    # config extras: the optimizer (and humans) tune rubrics WITHOUT code edits;
    # the judge cache hashes the final text, so an edit re-judges just this task
    jc = C.get()["judge"]
    common_extra = (jc.get("common_preamble_extra") or "").strip()
    rubric_extra = (jc.get("rubric_extras") or {}).get(name, "").strip()

    system = (_COMMON + (" " + common_extra if common_extra else "")
              + "\n\nTASK: " + _RUBRICS[rubric_key]
              + (" " + rubric_extra if rubric_extra else ""))

    parts = ["TRANSCRIPT:\n" + ctx["transcript"]]
    if name == "goal_return" and ctx.get("barge_in_ids"):
        parts.append("CHECKS TO PRODUCE (one per marked interruption): "
                     + ", ".join(f"return_{t}" for t in ctx["barge_in_ids"]))
    if name == "script_compliance" and ctx.get("script"):
        parts.append("AGENT SCRIPT / INSTRUCTIONS:\n" + ctx["script"])
    if name in ("needs_discovery", "funnel_progression") and ctx.get("profile"):
        asked = [f for f, e in ctx["profile"].items() if e.get("asked")]
        parts.append("EXTRACTED PROFILE (fields the agent asked about): "
                     + (", ".join(asked) if asked else "none"))
    user = "\n\n".join(parts)
    return system, user
