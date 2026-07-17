"""
The single adjustable surface of the eval (config/eval_config.json).

Everything a funnel/prompt change may need to retune lives here, NOT in code:
gate fields, completeness fields, judge rubric extras, the shared judge preamble
extra, whether the embedded agent prompt is used as the script. Both humans and
optimize.py edit the same file; rules.py/tasks.py read it lazily through get().

The judge cache hashes rubric+payload (judge.judge_call), so editing a rubric
extra here automatically re-judges exactly the affected tasks - nothing else.

Stdlib only. Missing file or missing keys fall back to DEFAULTS, so the eval
runs identically with no config file at all.
"""
import copy
import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "eval_config.json"

# The 13 requirement fields duplicated from verdict.PROFILE_FIELDS on purpose:
# config must be able to DIFFER from the code default when a client's funnel does.
DEFAULTS = {
    "config_version": 1,
    "funnel": {
        # must all be captured before booking (rules.gate_missing/funnel_skip)
        "gate_fields": ["intent", "rooms", "location", "budget", "timeline"],
        # completeness denominator (rules.completeness)
        "required_fields": ["intent", "motivation", "budget", "location",
                            "timeline", "property_type", "rooms", "floor_area_m2",
                            "build_status", "floor", "features", "heating",
                            "exclusions"],
    },
    "judge": {
        # appended to the shared _COMMON preamble of every judge task
        "common_preamble_extra": "",
        # task name -> text appended to that task's rubric
        "rubric_extras": {},
        # use the agent system prompt embedded in the dump (Vapi) as the
        # script for script_compliance (full mode instead of reduced)
        "use_embedded_script": True,
    },
}


_cache = None


def _merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def get(path=None):
    """The effective config: file contents deep-merged over DEFAULTS. Cached;
    call reload() after writing the file (optimize.py --apply does)."""
    global _cache
    if path is not None:
        return _load(Path(path))
    if _cache is None:
        _cache = _load(CONFIG_PATH)
    return _cache


def reload():
    global _cache
    _cache = None
    return get()


def _load(path):
    if path.exists():
        return _merge(DEFAULTS, json.loads(path.read_text(encoding="utf-8-sig")))
    return copy.deepcopy(DEFAULTS)


def save(cfg, path=None):
    """Write the config (full dict, not a diff) and refresh the cache."""
    p = Path(path) if path else CONFIG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n",
                 encoding="utf-8")
    reload()
    return p
