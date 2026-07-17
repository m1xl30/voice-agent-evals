"""
The improvement loop (con ids match model-output-cons.md). Reads SAVED eval
artifacts - latest jury report + jury runs - so it needs NO endpoint:

    detect issues (cons of every model output: judges AND the voice agent)
    -> search the fix library for the smallest set of edits covering them
    -> emit the edits per mechanism:
         rubric/preamble extras -> config/eval_config.json  (judge fixes)
         patched system prompt  -> runs/optimize/agent_prompt_*.md (agent fixes)
         ops instructions       -> printed (stale cache, reruns)

The search is greedy weighted set cover: every issue carries a severity weight,
every fix declares which con ids it covers; repeatedly pick the fix with the
highest uncovered weight until nothing improves. Deterministic and offline -
the LLM is only involved later, when the edited rubrics/prompt are re-run.

Usage:
  py -3 src\\optimize.py             detect + print + save the proposal
  py -3 src\\optimize.py --apply     also write config edits + patched prompt
  py -3 src\\optimize.py --versions  calls grouped by agent prompt version (A/B)
"""
import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import eval_mvp as E
import jury as JY
import tasks as T

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RUNS = Path(__file__).resolve().parent.parent / "runs"
OUT = RUNS / "optimize"
CHANGELOG = Path(__file__).resolve().parent.parent / "model-changes.md"

REAL = ("pass", "partial", "fail")          # verdicts that carry information
SCORE = JY.SCORE                            # pass=3 partial=2 fail=1


# ---------- artifact loading ----------

def latest_report():
    files = sorted(RUNS.glob("jury_report_*.json"))
    if not files:
        sys.exit("[optimize] no jury_report_*.json in runs/ - run jury.py --report first.")
    return json.loads(files[-1].read_text(encoding="utf-8")), files[-1].name


def votes(row):
    return [v for v in row["verdicts"].values() if v in REAL]


# ---------- detectors: one per con family ----------
# Every issue: {con, target, call, task, check, model, severity 1-3, description}

def detect_agent_issues(report):
    """Jury-median partial/fail rows -> the agent misbehaved (AGENT-*)."""
    CON_BY_CHECK = {
        ("cta_close", None): "AGENT-1",
        ("needs_discovery", "key_questions_asked"): "AGENT-2",
        ("needs_discovery", "no_interrogation"): "AGENT-5",
        ("funnel_progression", "stage_presentation"): "AGENT-4",
        ("objection", None): "AGENT-6",
        ("goal_return", None): "AGENT-7",
    }
    out = []
    for call, rows in report["calls"].items():
        for r in rows:
            if r["median"] is None or r["median"] > 2:
                continue
            n = len(votes(r))
            con = (CON_BY_CHECK.get((r["task"], r["check"]))
                   or CON_BY_CHECK.get((r["task"], None)) or "AGENT-GEN")
            out.append({
                "con": con, "target": "agent", "call": call,
                "task": r["task"], "check": r["check"], "model": None,
                "severity": 3 if r["median"] <= 1.5 else 2,
                "votes": n, "unanimous": n >= 2 and r["spread"] == 0,
                "description": f"jury median {r['median']} on {r['task']}:{r['check']}",
            })
    return out


def detect_rule_issues(jury_runs):
    """Deterministic funnel-rule hits saved with each jury run (AGENT-2/3)."""
    out, seen = [], set()
    for call, by_model in jury_runs.items():
        for run in by_model.values():
            rr = run.get("rules") or {}
            if not rr.get("available"):
                continue
            if rr.get("funnel_skip") and (call, "AGENT-3") not in seen:
                seen.add((call, "AGENT-3"))
                out.append({"con": "AGENT-3", "target": "agent", "call": call,
                            "task": "rules", "check": "funnel_skip", "model": None,
                            "severity": 3, "votes": None, "unanimous": None,
                            "description": "booked before gate fields captured: "
                                           + ", ".join(rr.get("gate_missing", []))})
            if rr.get("completeness_ratio", 1) < 0.6 and (call, "AGENT-2r") not in seen:
                seen.add((call, "AGENT-2r"))
                out.append({"con": "AGENT-2", "target": "agent", "call": call,
                            "task": "rules", "check": "completeness", "model": None,
                            "severity": 2, "votes": None, "unanimous": None,
                            "description": f"profile completeness {rr['completeness']}"})
    return out


# tasks with a hard canonical check-name set (full script_compliance is free-form)
def _canonical(task):
    if task == "objection":
        return set(T.OBJECTION_CHECKS)
    if task == "goal_return":
        return None  # pattern-checked below
    return set(T.FIXED_CHECKS.get(task) or []) or None


def detect_name_drift(report):
    """Check names outside the canonical enum: stale pre-enum cache or a judge
    ignoring naming instructions (SYS-1)."""
    out = []
    for call, rows in report["calls"].items():
        for r in rows:
            task = r["task"]
            if task == "goal_return":
                ok = bool(re.fullmatch(r"return_T\d{2,}", r["check"]))
            else:
                canon = _canonical(task)
                ok = canon is None or r["check"] in canon
            if ok:
                continue
            models = [m for m, v in r["verdicts"].items() if v is not None]
            out.append({"con": "SYS-1", "target": "judge", "call": call,
                        "task": task, "check": r["check"],
                        "model": ",".join(models), "severity": 2,
                        "votes": len(votes(r)), "unanimous": None,
                        "description": "non-canonical check name (stale pre-enum "
                                       "run or naming drift)"})
    return out


def detect_na_overuse(report, min_rows=2):
    """A judge voting n/a where other judges produced real verdicts (QWEN-2/GLM-3)."""
    counts = {}
    for call, rows in report["calls"].items():
        for r in rows:
            others = [v for v in r["verdicts"].values() if v in REAL]
            for m, v in r["verdicts"].items():
                if v == "n/a" and others:
                    counts.setdefault(m, []).append(
                        f"{call}:{r['task']}:{r['check']}")
    return [{"con": "J-NA-OVERUSE", "target": "judge", "call": None,
             "task": None, "check": None, "model": m, "severity": 2,
             "votes": None, "unanimous": None,
             "description": f"n/a on {len(rows)} checks where other judges "
                            f"voted: {', '.join(rows[:4])}"}
            for m, rows in counts.items() if len(rows) >= min_rows]


def detect_fabricated_topics(report):
    """A single judge grading an objection topic no other judge even produced -
    the absent-topic-as-pass pattern (PHI-1)."""
    out = []
    for call, rows in report["calls"].items():
        for r in rows:
            if r["task"] != "objection" or r["check"] == "no_objections":
                continue
            voters = [m for m, v in r["verdicts"].items() if v in ("pass", "partial")]
            absent = [m for m, v in r["verdicts"].items() if v is None]
            if len(voters) == 1 and len(absent) >= len(r["verdicts"]) - 1:
                out.append({"con": "J-FABRICATED-TOPIC", "target": "judge",
                            "call": call, "task": "objection", "check": r["check"],
                            "model": voters[0], "severity": 2,
                            "votes": 1, "unanimous": False,
                            "description": "sole judge grades a topic no other "
                                           "judge saw - likely absent from the call"})
    return out


def detect_contradictions(jury_runs):
    """Same judge, same call: objection task found a real objection while its
    funnel verdict says stage_objections n/a - or no_objections emitted next to
    real topic checks (QWEN-3 / PHI-2 / SYS-4)."""
    out = []
    for call, by_model in jury_runs.items():
        for model, run in by_model.items():
            v = run.get("verdicts") or {}
            obj = (v.get("objection") or {}).get("checks", [])
            real = [c for c in obj if c["name"] != "no_objections"
                    and c["verdict"] in REAL]
            has_no_obj = any(c["name"] == "no_objections" for c in obj)
            if real and has_no_obj:
                out.append({"con": "J-CONTRADICTION-OBJ", "target": "judge",
                            "call": call, "task": "objection",
                            "check": "no_objections", "model": model,
                            "severity": 2, "votes": None, "unanimous": None,
                            "description": "no_objections emitted alongside real "
                                           "topic checks in one reply"})
            fp = (v.get("funnel_progression") or {}).get("checks", [])
            stage = next((c for c in fp if c["name"] == "stage_objections"), None)
            if real and stage and stage["verdict"] == "n/a":
                out.append({"con": "J-CONTRADICTION-FUNNEL", "target": "judge",
                            "call": call, "task": "funnel_progression",
                            "check": "stage_objections", "model": model,
                            "severity": 2, "votes": None, "unanimous": None,
                            "description": "found an objection in the objection "
                                           "task but graded stage_objections n/a"})
    return out


def detect_single_vote(report):
    """Rows whose median rests on ONE judge - flagged, not trusted (SYS-2)."""
    out = []
    for call, rows in report["calls"].items():
        for r in rows:
            if r["median"] is not None and len(votes(r)) == 1:
                m = next(m for m, v in r["verdicts"].items() if v in REAL)
                out.append({"con": "SYS-2", "target": "jury", "call": call,
                            "task": r["task"], "check": r["check"], "model": m,
                            "severity": 1, "votes": 1, "unanimous": False,
                            "description": "median computed from a single vote"})
    return out


def detect_gt_misses(jury_runs):
    """Scripted ground-truth misses per judge (needs a human/labels, no auto-fix)."""
    out = []
    for call, by_model in jury_runs.items():
        for model, run in by_model.items():
            gt = run.get("ground_truth") or {}
            missed = [k for k in ("rooms_ok", "budget_ok", "objection_ok",
                                  "booking_ok") if gt.get(k) is False]
            if missed:
                out.append({"con": "J-GT-MISS", "target": "judge", "call": call,
                            "task": None, "check": ",".join(missed), "model": model,
                            "severity": 2, "votes": None, "unanimous": None,
                            "description": "scripted ground truth missed: "
                                           + ", ".join(missed)})
    return out


def collect_issues():
    report, report_name = latest_report()
    jury_runs = JY.load_runs()
    issues = (detect_agent_issues(report) + detect_rule_issues(jury_runs)
              + detect_name_drift(report) + detect_na_overuse(report)
              + detect_fabricated_topics(report) + detect_contradictions(jury_runs)
              + detect_single_vote(report) + detect_gt_misses(jury_runs))
    return issues, report_name


# ---------- the fix library ----------
# covers: con ids the fix addresses.
#
# PUBLIC-REPO NOTE: the actual tuned fix payloads (the prompt/rubric text the
# optimizer writes into the judge config and the agent system prompt) are the
# core IP of this project and are WITHHELD here. Each fix keeps its id, mechanism,
# target and coverage so the detector -> greedy-cover -> apply loop runs and is
# fully testable end-to-end; only the tuned wording is replaced with a marker.
_WH = " - full tuned payload withheld in public repo."

FIXES = [
    {"id": "FIX-J-OBJECTION-DISCIPLINE", "mechanism": "rubric_extra",
     "task": "objection",
     "covers": {"J-FABRICATED-TOPIC", "J-CONTRADICTION-OBJ"},
     "text": "Objection-topic discipline rule" + _WH},
    {"id": "FIX-J-NA-POLICY", "mechanism": "common_extra",
     "covers": {"J-NA-OVERUSE", "SYS-3"},
     "text": "n/a usage policy" + _WH},
    {"id": "FIX-J-OBJECTION-CONSISTENCY", "mechanism": "rubric_extra",
     "task": "funnel_progression",
     "covers": {"J-CONTRADICTION-FUNNEL", "SYS-4"},
     "text": "Objection/funnel consistency rule" + _WH},
    {"id": "FIX-J-EVIDENCE-PRECISION", "mechanism": "common_extra",
     "covers": {"QWEN-4"},
     "text": "Evidence-precision rule" + _WH},
    {"id": "FIX-J-SCORE-ANCHORS", "mechanism": "common_extra",
     "covers": {"QWEN-1", "SYS-5"},
     "text": "Score-anchor rule" + _WH},
    # ops fixes are operational, not tuned IP, so their text stays readable
    {"id": "FIX-OPS-PURGE-STALE", "mechanism": "ops",
     "covers": {"SYS-1"},
     "text": "Stale pre-enum rows detected: delete the affected runs/jury/*.json "
             "and their judge_cache entries, then rerun jury.py --run per judge "
             "(endpoint needed; unchanged tasks stay cached) and --report."},
    {"id": "FIX-OPS-LABEL-REVIEW", "mechanism": "ops",
     "covers": {"J-GT-MISS", "SYS-2"},
     "text": "Judge-vs-scripted-truth misses and single-vote rows need a human "
             "tiebreak: fill labels/*.json (calibrate.py --sheets exists) and run "
             "calibrate.py --agreement to settle who is right."},
    # --- agent prompt edits (tuned payloads withheld) ---
    {"id": "FIX-A-CLOSE-RITUAL", "mechanism": "agent_prompt",
     "covers": {"AGENT-1"},
     "text": "Close-ritual rule" + _WH},
    {"id": "FIX-A-GATE-BEFORE-BOOKING", "mechanism": "agent_prompt",
     "covers": {"AGENT-2", "AGENT-3"},
     "text": "Gate-before-booking rule" + _WH},
    {"id": "FIX-A-PRESENT-OPTIONS", "mechanism": "agent_prompt",
     "covers": {"AGENT-4"},
     "text": "Present-options-before-booking rule" + _WH},
    {"id": "FIX-A-CONVERSATIONAL", "mechanism": "agent_prompt",
     "covers": {"AGENT-5"},
     "text": "One-question-at-a-time rule" + _WH},
    {"id": "FIX-A-OBJECTION-PLAYBOOK", "mechanism": "agent_prompt",
     "covers": {"AGENT-6"},
     "text": "Objection-handling playbook rule" + _WH},
    {"id": "FIX-A-RETURN-TO-GOAL", "mechanism": "agent_prompt",
     "covers": {"AGENT-7"},
     "text": "Return-to-goal-after-interruption rule" + _WH},
]


def search_fixes(issues):
    """Greedy weighted set cover: pick fixes by uncovered severity weight until
    nothing improves. Returns (chosen fixes with their covered issues, uncovered)."""
    open_issues = {i: iss for i, iss in enumerate(issues)}
    chosen = []
    pool = list(FIXES)
    while pool:
        def gain(fix):
            return sum(iss["severity"] for iss in open_issues.values()
                       if iss["con"] in fix["covers"])
        best = max(pool, key=gain)
        g = gain(best)
        if g == 0:
            break
        covered = [i for i, iss in open_issues.items()
                   if iss["con"] in best["covers"]]
        chosen.append({**best, "covers": sorted(best["covers"]),
                       "gain": g, "covered_issues": len(covered)})
        for i in covered:
            open_issues.pop(i)
        pool.remove(best)
    return chosen, list(open_issues.values())


# ---------- emission ----------

def _append_once(existing, text):
    """Idempotent append: applying the same proposal twice changes nothing."""
    if text in (existing or ""):
        return existing
    return ((existing + " ") if existing else "") + text


def apply_judge_fixes(chosen):
    """Write rubric/preamble extras into the config (the cache re-judges only
    the affected tasks - the key hashes the rubric text)."""
    cfg = C.get()
    changed = False
    for fix in chosen:
        if fix["mechanism"] == "rubric_extra":
            extras = cfg["judge"].setdefault("rubric_extras", {})
            new = _append_once(extras.get(fix["task"], ""), fix["text"])
            if new != extras.get(fix["task"], ""):
                extras[fix["task"]] = new
                changed = True
        elif fix["mechanism"] == "common_extra":
            new = _append_once(cfg["judge"].get("common_preamble_extra", ""),
                               fix["text"])
            if new != cfg["judge"].get("common_preamble_extra", ""):
                cfg["judge"]["common_preamble_extra"] = new
                changed = True
    if changed:
        cfg["config_version"] = int(cfg.get("config_version", 1)) + 1
        C.save(cfg)
    return changed


def patched_agent_prompt(chosen):
    """Original embedded prompt (Vapi dumps) + the selected agent rules appended
    as an explicit block. Saved with old->new hash so post-change calls (their
    meta.prompt_version) are attributable to exactly this edit."""
    lines = [f["text"] for f in chosen if f["mechanism"] == "agent_prompt"]
    if not lines:
        return None
    prompts = {}
    for path in sorted(E.SAMPLES.glob("*.json")):
        adapter = E.pick_adapter(path.name)
        if adapter is None:
            continue
        _, meta = adapter(E.load(path.name))
        if meta.get("agent_prompt"):
            prompts[meta["prompt_hash"]] = meta["agent_prompt"]
    if not prompts:
        return None
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for old_hash, prompt in prompts.items():
        # no timestamp inside the prompt: same fixes -> same text -> same hash,
        # so repeated --apply runs don't mint spurious "new versions"
        block = ("\n\n# Additional rules (eval optimizer)\n"
                 + "\n".join(f"{n}. {t}" for n, t in enumerate(lines, 1)) + "\n")
        new_prompt = prompt.rstrip() + block
        new_hash = E.prompt_fingerprint(new_prompt)
        f = OUT / f"agent_prompt_{old_hash}_to_{new_hash}.md"
        f.write_text(
            "# Proposed agent system prompt\n\n"
            f"- replaces prompt version `{old_hash}`; new version `{new_hash}`\n"
            "- apply it in the Vapi assistant settings (Retell: paste into the "
            "agent prompt - its agent_version will bump automatically)\n"
            "- new calls then carry the new meta.prompt_version, so "
            "`optimize.py --versions` can A/B them against the old calls\n\n"
            "```\n" + new_prompt + "\n```\n",
            encoding="utf-8")
        files.append(f)
    return files


def log_changes(chosen, config_changed, prompt_files):
    """Append what --apply actually changed to model-changes.md (newest first,
    after the first --- separator). Only NEW things are logged: an unchanged
    config adds nothing, a prompt hash pair already in the file adds nothing."""
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    text = (CHANGELOG.read_text(encoding="utf-8") if CHANGELOG.exists()
            else "# Model change log\n\n---\n")
    entries = []
    if config_changed:
        cfg = C.get()
        entry = [f"## {date} — optimize.py --apply — judge config "
                 f"v{cfg['config_version']} (`config/eval_config.json`)", ""]
        for f in chosen:
            if f["mechanism"] == "rubric_extra":
                where = f"rubric extra, `{f['task']}` task"
            elif f["mechanism"] == "common_extra":
                where = "common preamble extra, ALL tasks (full cache re-run)"
            else:
                continue
            entry.append(f"- **Change ({where}):** {f['text']}")
            entry.append(f"  **Why:** covers {', '.join(f['covers'])} "
                         f"({f['covered_issues']} issue(s), weight {f['gain']}).")
        entry.append("- **Verify:** rerun `jury.py --run` per judge + `--report`, "
                     "then `optimize.py` - the covered judge-issue counts must drop.")
        entries.append("\n".join(entry))
    for pf in prompt_files or []:
        if pf.stem in text:
            continue  # this old->new pair is already logged
        old, new = pf.stem.replace("agent_prompt_", "").split("_to_")
        rules = [f["text"] for f in chosen if f["mechanism"] == "agent_prompt"]
        entries.append("\n".join(
            [f"## {date} — optimize.py --apply — agent system prompt patch "
             f"PROPOSED (not yet live)", "",
             f"- **Change:** `runs/optimize/{pf.name}` - prompt version "
             f"`{old}` -> `{new}`, {len(rules)} appended rule(s): "
             + "; ".join(r.split(":")[0].split(",")[0][:40] for r in rules) + ".",
             "- **Status:** file generated; apply it on the platform dashboard "
             "(Vapi assistant settings / Retell agent prompt).",
             f"- **Verify:** new calls carry `meta.prompt_version = {new}`; "
             "`optimize.py --versions` groups them; compare jury medians "
             "new-vs-old, expect AGENT-* issues to drop."]))
    if not entries:
        return False
    head, sep, tail = text.partition("\n---\n")
    CHANGELOG.write_text(
        head + sep + "\n" + "\n\n".join(entries) + "\n" + tail,
        encoding="utf-8")
    return True


def versions():
    """Calls grouped by agent prompt version - the A/B axis after a prompt edit."""
    groups = {}
    for path in sorted(E.SAMPLES.glob("*.json")):
        adapter = E.pick_adapter(path.name)
        if adapter is None:
            continue
        _, meta = adapter(E.load(path.name))
        key = f"{meta['platform']}:{meta.get('prompt_version') or 'unknown'}"
        groups.setdefault(key, []).append(meta.get("call_id"))
    print("CALLS BY PROMPT VERSION (compare jury medians across groups after "
          "a prompt edit):")
    for key, calls in sorted(groups.items()):
        print(f"  {key:32s} {len(calls)} call(s): {', '.join(str(c) for c in calls)}")


# ---------- report ----------

def run(apply=False):
    issues, report_name = collect_issues()
    chosen, uncovered = search_fixes(issues)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    print(f"OPTIMIZER  (source: {report_name}, {len(issues)} issues)")
    by_target = {}
    for i in issues:
        by_target.setdefault(i["target"], []).append(i)
    for target in sorted(by_target):
        print(f"\n--- {target.upper()} issues ---")
        for i in by_target[target]:
            where = ":".join(x for x in (i["call"], i["task"], i["check"]) if x)
            who = f"  [{i['model']}]" if i["model"] else ""
            print(f"  ({i['severity']}) {i['con']:20s} {where}{who}")
            print(f"        {i['description']}")

    print(f"\n--- FIX SEARCH: {len(chosen)} fixes cover "
          f"{len(issues) - len(uncovered)}/{len(issues)} issues ---")
    for f in chosen:
        tgt = f" -> tasks.{f['task']}" if f.get("task") else ""
        print(f"  {f['id']}  ({f['mechanism']}{tgt}, weight {f['gain']}, "
              f"{f['covered_issues']} issue(s))")
    if uncovered:
        print("  uncovered (needs data/human):")
        for i in uncovered:
            print(f"    {i['con']}: {i['description']}")

    OUT.mkdir(parents=True, exist_ok=True)
    proposal = OUT / f"proposal_{stamp}.json"
    proposal.write_text(json.dumps(
        {"generated_at": datetime.now(timezone.utc).isoformat(),
         "source_report": report_name, "issues": issues, "fixes": chosen,
         "uncovered": uncovered, "applied": bool(apply)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nproposal saved -> {proposal}")

    for f in chosen:
        if f["mechanism"] == "ops":
            print(f"\nOPS ({f['id']}): {f['text']}")

    if apply:
        changed = apply_judge_fixes(chosen)
        if changed:
            print(f"\nconfig updated -> {C.CONFIG_PATH} "
                  f"(v{C.get()['config_version']}); rerun jury.py --run per judge "
                  "- only the edited tasks re-judge, the rest is cached.")
        else:
            print("\nconfig unchanged (fixes already applied earlier).")
        files = patched_agent_prompt(chosen)
        if files:
            for f in files:
                print(f"patched agent prompt -> {f}")
        if log_changes(chosen, changed, files):
            print(f"change log updated -> {CHANGELOG}")
    elif any(f["mechanism"] in ("rubric_extra", "common_extra", "agent_prompt")
             for f in chosen):
        print("\n(dry run - use --apply to write the config edits and the "
              "patched agent prompt)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true",
                    help="write config edits + patched agent prompt")
    ap.add_argument("--versions", action="store_true",
                    help="show calls grouped by agent prompt version")
    args = ap.parse_args()
    if args.versions:
        versions()
    else:
        run(apply=args.apply)


if __name__ == "__main__":
    main()
