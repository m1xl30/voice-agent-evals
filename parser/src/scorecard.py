"""
Step 1 (finished module): timing/behavior -> GRADED scorecard, no LLM.

Takes the metrics from eval_mvp (code, no LLM), applies "good/warn/bad" thresholds
from ai-agent-eval-metrics.md, and produces:
  * a human-readable scorecard with traffic lights GREEN/YELLOW/RED per metric;
  * a per-call JSON artifact (canonical Call + metrics + grades) in parser/runs/.

Run:  py -3 parser/src/scorecard.py            (both samples)
      py -3 parser/src/scorecard.py --json     (+ save JSON artifacts)
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_mvp as E

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RUNS = Path(__file__).resolve().parent.parent / "runs"

GOOD, WARN, BAD, NA = "🟢", "🟡", "🔴", "⚪"


def band(value, good_max, warn_max, *, reverse=False):
    """Low = good (default). value<=good_max->GREEN, <=warn_max->YELLOW, else RED.
    reverse=True: high = good."""
    if value is None:
        return NA
    if reverse:
        if value >= good_max:
            return GOOD
        if value >= warn_max:
            return WARN
        return BAD
    if value <= good_max:
        return GOOD
    if value <= warn_max:
        return WARN
    return BAD


def grade(m):
    """List of (metric, value, status, note) using thresholds from the metrics doc."""
    rows = []

    def add(name, value_str, status, note=""):
        rows.append({"metric": name, "value": value_str, "status": status, "note": note})

    # [1] response latency: 0.5-1 good, >1.5-2 bad
    add("Response latency p50", E.fmt(m["lat_p50"], " s"),
        band(m["lat_p50"], 1.2, 2.0), "0.5-1.5 s is normal")
    # latency spread (jitter): stable = good
    add("Latency spread", f"+/-{E.fmt(m['lat_jitter'], ' s')}",
        band(m["lat_jitter"], 0.5, 1.0), "large spread -> robotic")

    # [2] talk ratio: equal/less is good, 1.5x more -> dominates
    add("Talk time (agent/client)", E.fmt(m["talk_ratio"]),
        band(m["talk_ratio"], 1.2, 1.5), ">1.5 -> agent dominates")

    # [3] interruption handling: yield <0.3 good, >0.5 bad; ignored = worst
    barreled = sum(1 for *_, bad in m["barge_ins"] if bad)
    n_ignored = len(m["ignored"])
    status = BAD if n_ignored else (WARN if barreled else GOOD)
    add("Interruption handling", f"barge-ins {len(m['barge_ins'])}, barreled {barreled}, ignored {n_ignored}",
        status, "yield fast, don't ignore")

    # [3b] agent interrupting the client: almost never good, any noticeable bad
    n_ai = len(m["agent_interrupts"])
    cut = sum(1 for *_, c in m["agent_interrupts"] if c)
    add("Agent interrupts client", f"{n_ai} (client cut off: {cut})",
        band(n_ai, 0, 1), "agent talks over the client")

    # [4] speech rate: ~130-160 wpm is good
    wpm = m["wpm"]
    wstatus = NA if wpm is None else (
        GOOD if 120 <= wpm <= 170 else (WARN if 100 <= wpm <= 195 else BAD))
    add("Agent speech rate", E.fmt(wpm, " wpm"), wstatus, "normal ~130-160")

    # [5] monologue: <30-40 good, >60 bad
    add("Max agent monologue", E.fmt(m["max_monologue"], " s"),
        band(m["max_monologue"], 30.0, 60.0), ">60 s -> overload")

    # [6] filler words: fewer = better
    add("Filler words", f"{E.fmt(m['filler_per_min'], ' /min')} (total {m['fillers']})",
        band(m["filler_per_min"], 1.0, 3.0))

    # [7] question ratio: more is better in sales
    add("Agent question ratio", E.fmt(m["q_ratio"]),
        band(m["q_ratio"], 0.4, 0.25, reverse=True), "higher is better in sales")

    # [8] dead air: >2 rare, >3 bad
    critical = sum(1 for _, gap in m["dead_air"] if gap > E.DEAD_AIR_BAD_S)
    add("Dead air (pauses)", f"total {len(m['dead_air'])}, critical >3 s: {critical}",
        band(critical, 0, 2), "pauses >3 s caused by agent")

    # [9] TTS stalls + silence ratio inside agent turns
    if m["has_agent_words"]:
        add("TTS stalls (speech gaps)", f"{len(m['stalls'])} {m['stalls']}",
            band(len(m["stalls"]), 0, 3))
        add("Silence ratio in agent turns", E.fmt((m["silence_ratio"] or 0) * 100, " %"),
            band((m["silence_ratio"] or 0) * 100, 10.0, 20.0), "high -> choppy speech")
    else:
        add("TTS stalls / silence", "no per-word timestamps for agent", NA)

    return rows


def grade_meta(meta):
    """Graded rows built from platform meta (not from turn timing): the latency
    stage breakdown and the structured call outcome. NA when the platform didn't
    provide the signal - never guessed."""
    rows = []

    bd = {k: v for k, v in (meta.get("platform_lat_breakdown") or {}).items()
          if v is not None}
    if bd:
        slowest = max(bd, key=bd.get)
        val = " / ".join(f"{k} {v / 1000:.2f}s" for k, v in bd.items())
        rows.append({"metric": "Latency breakdown (platform)", "value": val,
                     "status": band(bd[slowest] / 1000.0, 1.0, 2.0),
                     "note": f"slowest stage: {slowest}"})
    else:
        rows.append({"metric": "Latency breakdown (platform)", "value": "not provided",
                     "status": NA, "note": "needs internal events"})

    success, ended = meta.get("success"), meta.get("ended")
    if success is None:
        status = NA
    elif str(success).lower() in ("true", "success", "1"):
        status = GOOD
    else:
        status = BAD
    if ended and any(w in str(ended).lower() for w in ("error", "fail")):
        status = BAD   # agent-caused drop overrides
    voicemail = meta.get("in_voicemail")
    if voicemail:
        status = WARN  # never reached a human - no real conversation happened
    vm = ", voicemail" if voicemail else ""
    rows.append({"metric": "Outcome (platform)",
                 "value": f"success={success}, ended={ended}{vm}",
                 "status": status, "note": "agent-caused end -> red"})
    return rows


def serialize_call(turns, meta):
    """Canonical Call as a saveable artifact (S0): meta + turns + transcript.

    Non-lossy: word timestamps are kept per turn (the LLM-serialization step and
    audio-level metrics need them; without them the artifact can't reproduce metrics)."""
    ts = E.merge_same_speaker(turns)
    return {
        "meta": meta,   # includes call_id / agent_version / capabilities / audio refs
        "transcript": "\n".join(f"{t['speaker']}: {t['text'].strip()}" for t in ts),
        # turn_id matches llm_serialize (T01..) so saved judge verdicts'
        # evidence_turns resolve against this artifact without recomputing
        "turns": [{"turn_id": f"T{i:02d}", "speaker": t["speaker"],
                   "start": round(t["start"], 2), "end": round(t["end"], 2),
                   "text": t["text"].strip(),
                   "words": [(round(s, 2), round(e, 2)) for s, e in t["words"]]}
                  for i, t in enumerate(ts, 1)],
    }


def overall(rows):
    n_bad = sum(1 for r in rows if r["status"] == BAD)
    n_warn = sum(1 for r in rows if r["status"] == WARN)
    if n_bad:
        return f"{BAD} issues ({n_bad} critical, {n_warn} warnings)"
    if n_warn:
        return f"{WARN} mostly ok ({n_warn} warnings)"
    return f"{GOOD} clean"


def scorecard(turns, meta, source=None):
    m = E.metrics(turns)
    rows = grade(m) + grade_meta(meta)
    call = serialize_call(turns, meta)
    return {
        "platform": meta["platform"],
        "source": source or meta["platform"],   # file label for the header (e.g. "Vapi1")
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verdict": overall(rows),
        "scorecard": rows,
        "outcome": {"ended": meta["ended"], "success": meta["success"],
                    "sentiment": meta["sentiment"]},
        "metrics_raw": {k: v for k, v in m.items()
                        if k not in ("backchannels", "barge_ins", "ignored",
                                     "agent_interrupts", "dead_air", "stalls")},
        "call": call,
    }


# verdict.Check.verdict -> traffic light (same scale as the code rows)
VERDICT_STATUS = {"pass": GOOD, "partial": WARN, "fail": BAD, "n/a": NA}


def judge_rows(verdicts):
    """Flatten judge Verdicts into scorecard rows on the shared 🟢/🟡/🔴 scale."""
    rows = []
    for task, v in verdicts.items():
        for c in v.checks:
            ev = ",".join(c.evidence_turns) if c.evidence_turns else "-"
            rows.append({"metric": f"[LLM] {task}: {c.name}",
                         "value": f"{c.verdict} (score {c.score}, ev {ev})",
                         "status": VERDICT_STATUS.get(c.verdict, NA),
                         "note": c.reason[:60]})
    return rows


def rules_rows(rr):
    """Deterministic funnel-rule results (rules.evaluate) as scorecard rows."""
    if not rr or not rr.get("available"):
        return [{"metric": "Funnel rules", "value": "no profile",
                 "status": NA, "note": (rr or {}).get("reason", "")}]
    rows = [{"metric": "Profile completeness", "value": rr["completeness"],
             "status": band(rr["completeness_ratio"], 0.6, 0.35, reverse=True),
             "note": f"source: {rr['funnel_source']}"}]
    gate = "passed" if rr["gate_passed"] else "missing: " + ",".join(rr["gate_missing"])
    rows.append({"metric": "Gate fields", "value": gate,
                 "status": GOOD if rr["gate_passed"] else WARN,
                 "note": "intent/rooms/location/budget/timeline"})
    if rr["funnel_skip"]:
        rows.append({"metric": "Funnel skip", "value": "booked before gate filled",
                     "status": BAD, "note": "booking without qualification"})
    return rows


def attach_judge(sc, result, rules_result=None):
    """Merge judge output (judge.judge_call result) into a scorecard artifact:
    adds judge/profile/rules sections, appends the rows, recomputes the verdict."""
    sc["judge"] = {t: v.as_dict() for t, v in result["verdicts"].items()}
    sc["profile"] = result.get("profile")
    if rules_result is not None:
        sc["rules"] = rules_result
    sc["scorecard"] = (sc["scorecard"] + judge_rows(result["verdicts"])
                       + (rules_rows(rules_result) if rules_result is not None else []))
    sc["verdict"] = overall(sc["scorecard"])
    return sc


def print_scorecard(sc):
    print(f" \nSCORECARD (timing/behavior, code without LLM)\n File: {sc['source']}")
    print(f"Call: {sc['call']['meta'].get('call_id') or '-'}")
    print(f"Verdict: {sc['verdict']}")
    print(f"{'':2} {'metric':32s} {'value':32s} note")
    for r in sc["scorecard"]:
        print(f"{r['status']:2} {r['metric']:32s} {r['value']:32s} {r['note']}")
    o = sc["outcome"]
    print(f"   Platform: success={o['success']}, ended={o['ended']}, sentiment={o['sentiment']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="save JSON artifacts to parser/runs/")
    args = ap.parse_args()

    for path in sorted(E.SAMPLES.glob("*.json")):
        adapter = E.pick_adapter(path.name)
        if adapter is None:
            print(f"(skip) {path.name}: filename has no 'retell'/'vapi'")
            continue
        turns, meta = adapter(E.load(path.name))
        label = path.stem[5:] if path.stem.lower().startswith("call_") else path.stem
        sc = scorecard(turns, meta, source=label)
        print_scorecard(sc)
        if args.json:
            RUNS.mkdir(exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            out = RUNS / f"{path.stem}_{stamp}.json"
            out.write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"   -> artifact: {out}")


if __name__ == "__main__":
    main()
