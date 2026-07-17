"""
The verdict contract shared by every judge task. Stdlib only (no pydantic).

- `verdict_schema()` is the JSON schema we hand the model (OpenAI `response_format`
  json_schema / vLLM guided_json) so it's forced to emit exactly this shape.
- `parse_verdict()` validates the model's reply back into typed objects and drops
  hallucinated turn ids. It raises ValueError on a bad shape, which the judge uses
  to trigger its single retry.

Every check carries evidence (turn ids + a quote) so any verdict is hand-checkable.
"""
import json
from dataclasses import dataclass, field

VERDICTS = ("pass", "partial", "fail", "n/a")

# The 13 client-requirement fields (funnel doc). The extractor fills them from text.
PROFILE_FIELDS = (
    "intent", "motivation", "budget", "location", "timeline", "property_type",
    "rooms", "floor_area_m2", "build_status", "floor", "features", "heating",
    "exclusions",
)


def verdict_schema(check_names=None):
    """JSON schema for one task's verdict: a task name + a list of checks.

    Strict-mode compatible (OpenAI structured outputs / vLLM guided_json): every
    property is listed in `required` and there are no open {} schemas - grammar
    compilers reject both. The model must emit evidence_turns/quote explicitly
    (empty array/string when it has none); the parser stays lenient anyway.

    check_names: allowed check names -> enum on `name` (enum is strict-mode safe).
    Enforces one naming across judge models so jury rows align; None = free-form
    (tasks whose check set isn't known upfront, e.g. full script compliance)."""
    check = {
        "type": "object",
        "properties": {
            "name": ({"type": "string", "enum": list(check_names)} if check_names
                     else {"type": "string"}),
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "score": {"type": "integer", "minimum": 1, "maximum": 5},
            "evidence_turns": {"type": "array", "items": {"type": "string"}},
            "quote": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["name", "verdict", "score", "evidence_turns", "quote", "reason"],
        "additionalProperties": False,
    }
    checks = {"type": "array", "items": check, "minItems": 1,
              # cap the array: a looping model otherwise appends grammar-legal
              # checks until max_tokens (seen with phi-4 on funnel_progression)
              "maxItems": len(check_names) if check_names else 12}
    return {
        "type": "object",
        "properties": {
            "task": {"type": "string"},
            "checks": checks,
        },
        "required": ["task", "checks"],
        "additionalProperties": False,
    }


@dataclass
class Check:
    name: str
    verdict: str          # one of VERDICTS
    score: int            # 1-5
    reason: str
    evidence_turns: list = field(default_factory=list)
    quote: str = ""


@dataclass
class Verdict:
    task: str
    checks: list          # list[Check]

    def as_dict(self):
        return {"task": self.task, "checks": [vars(c) for c in self.checks]}


def na_verdict(task, reason):
    """A non-crashing 'no answer' verdict - used when the judge fails or a required
    input is missing (same graceful degradation as the code metrics)."""
    return Verdict(task, [Check("_na", "n/a", 1, reason)])


def profile_schema():
    """JSON schema for the extract_profile task: one object per requirement field.
    `value` is any type (string/number/array) or null when not mentioned; `asked`
    records whether the AGENT asked about it (not just that it came up)."""
    entry = {
        "type": "object",
        "properties": {
            # concrete union instead of an open {} schema (strict/guided-compatible):
            # string | number | boolean | array of strings | null (not mentioned)
            "value": {"anyOf": [{"type": "string"}, {"type": "number"},
                                {"type": "boolean"},
                                {"type": "array", "items": {"type": "string"}},
                                {"type": "null"}]},
            "asked": {"type": "boolean"},
            "evidence_turns": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["value", "asked", "evidence_turns"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {f: entry for f in PROFILE_FIELDS},
        "required": list(PROFILE_FIELDS),
        "additionalProperties": False,
    }


def parse_profile(raw, valid_turn_ids=None):
    """Validate an extractor reply into a normalized profile dict:
    {field: {value, asked, evidence_turns}} for every PROFILE_FIELDS entry.
    Missing fields become {value: None, asked: False}. Raises ValueError if the
    reply isn't a JSON object."""
    d = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(d, dict):
        raise ValueError("profile reply is not a JSON object")
    out = {}
    for f in PROFILE_FIELDS:
        e = d.get(f)
        if not isinstance(e, dict):
            out[f] = {"value": None, "asked": False, "evidence_turns": []}
            continue
        ev = [t for t in (e.get("evidence_turns") or [])
              if valid_turn_ids is None or t in valid_turn_ids]
        out[f] = {"value": e.get("value"), "asked": bool(e.get("asked")),
                  "evidence_turns": ev}
    return out


def parse_verdict(raw, valid_turn_ids=None):
    """Validate a model reply (JSON str or dict) into a Verdict.
    Raises ValueError on a malformed shape. If valid_turn_ids is given, evidence
    turns not in that set are dropped (the model sometimes invents turn ids)."""
    d = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(d, dict) or "task" not in d or "checks" not in d:
        raise ValueError("reply missing 'task'/'checks'")
    if not isinstance(d["checks"], list) or not d["checks"]:
        raise ValueError("'checks' must be a non-empty list")
    checks = []
    for c in d["checks"]:
        for k in ("name", "verdict", "score", "reason"):
            if k not in c:
                raise ValueError(f"check missing '{k}'")
        if c["verdict"] not in VERDICTS:
            raise ValueError(f"bad verdict {c['verdict']!r}")
        if not isinstance(c["score"], int) or not (1 <= c["score"] <= 5):
            raise ValueError(f"bad score {c['score']!r}")
        ev = list(c.get("evidence_turns") or [])
        if valid_turn_ids is not None:
            ev = [t for t in ev if t in valid_turn_ids]
        checks.append(Check(c["name"], c["verdict"], int(c["score"]),
                            c["reason"], ev, c.get("quote", "")))
    return Verdict(str(d["task"]), checks)
