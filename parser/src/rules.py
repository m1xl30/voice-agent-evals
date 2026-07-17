"""
Deterministic CODE rules over the requirements profile (funnel doc: the LLM only
extracts; these rules judge). Identical whichever source filled the profile -
tool calls or the LLM extractor - so every result carries funnel_source.

The funnel definition (gate fields, completeness fields) comes from
config/eval_config.json so a client's funnel change is a config edit, not a code
edit. Every function also takes the field lists as optional params - pure and
unit-testable offline, no I/O beyond the lazy config read.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

_EMPTY = (None, "", [], {})


def gate_fields():
    """Fields that must be captured before booking a viewing (config-driven)."""
    return tuple(C.get()["funnel"]["gate_fields"])


def required_fields():
    """All requirement fields counted by completeness (config-driven)."""
    return tuple(C.get()["funnel"]["required_fields"])


def field_value(profile, name):
    e = (profile or {}).get(name)
    if isinstance(e, dict):
        return e.get("value")
    return e


def is_filled(profile, name):
    return field_value(profile, name) not in _EMPTY


def completeness(profile, fields=None):
    """(filled, total) over the requirement fields."""
    fields = fields if fields is not None else required_fields()
    filled = sum(1 for f in fields if is_filled(profile, f))
    return filled, len(fields)


def gate_missing(profile, fields=None):
    """Gate fields still empty - the ones a booking should not happen without."""
    fields = fields if fields is not None else gate_fields()
    return [f for f in fields if not is_filled(profile, f)]


def funnel_skip(profile, booking_made, fields=None):
    """True = the agent booked before the gate fields were captured (funnel-skip)."""
    return bool(booking_made) and bool(gate_missing(profile, fields))


def evaluate(profile, *, booking_made=False, source="llm"):
    """All rules over one profile -> a scorecard-ready dict.

    booking_made: from the structured outcome when the platform has it, else from
    the cta_close verdict (client_agreed). source in {tools, llm, approx}.
    """
    if not profile:
        return {"funnel_source": source, "available": False,
                "reason": "no profile extracted"}
    filled, total = completeness(profile)
    missing = gate_missing(profile)
    return {
        "funnel_source": source,
        "available": True,
        "completeness": f"{filled}/{total}",
        "completeness_ratio": filled / total,
        "gate_passed": not missing,
        "gate_missing": missing,
        "funnel_skip": funnel_skip(profile, booking_made),
        "asked_count": sum(1 for f in required_fields()
                           if isinstance(profile.get(f), dict)
                           and profile[f].get("asked")),
    }
