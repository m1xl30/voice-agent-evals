"""
Phase 2b: the FIRST REAL judge run. Wires the already-built pieces together against
a live OpenAI-compatible endpoint (Vast/RunPod vLLM, LM Studio, ...):

    scorecard (code metrics) -> judge_call (LLM verdicts + profile)
    -> rules.evaluate (funnel rules over the profile) -> attach_judge (merged card)

For each sample it prints the merged scorecard, saves a full artifact to parser/runs/,
and prints a GROUND-TRUTH CHECK against the scripted scenario (Anna / "New Address":
rooms=2, budget=8M, 1 objection handled, booking Sat 15:00) so the run can be judged
by eye - real LLM output is inspected, not asserted, at this stage.

Set the endpoint first (3 env vars), then run:

    $env:LLM_BASE_URL = "http://<ip>:<port>/v1"
    $env:LLM_API_KEY  = "<secret>"
    $env:LLM_MODEL    = "Qwen/Qwen2.5-7B-Instruct"
    py -3 parser\\src\\run_judge.py

If the endpoint rejects response_format json_schema (older vLLM builds), also set
    $env:LLM_SCHEMA_MODE = "guided_json"
Reruns are free: verdicts are cached by (call_id, task, rubric+payload, model).
"""
import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_mvp as E
import scorecard as S
import judge as J
import rules as R

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RUNS = Path(__file__).resolve().parent.parent / "runs"

# Scripted ground truth for the two sample calls (see parser/samples/).
GROUND_TRUTH = {"rooms": 2, "budget": 8_000_000,
                "objection_handled": True, "booking_made": True}


def preflight():
    """Fail fast with a readable message before spending a model call: env set and
    the endpoint answering GET /models."""
    missing = [v for v in ("LLM_BASE_URL", "LLM_MODEL") if not os.environ.get(v)]
    if missing:
        sys.exit(f"[preflight] set env first: {', '.join(missing)} "
                 "(see the module docstring).")
    base = os.environ["LLM_BASE_URL"].rstrip("/")
    key = os.environ.get("LLM_API_KEY", "not-needed")
    req = urllib.request.Request(base + "/models",
                                 headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            served = [m.get("id") for m in json.loads(r.read()).get("data", [])]
    except Exception as e:
        sys.exit(f"[preflight] endpoint not reachable at {base}/models: {e}")
    print(f"[preflight] endpoint up: {base}  served models: {served}")
    if os.environ["LLM_MODEL"] not in served and served:
        print(f"[preflight] WARNING: LLM_MODEL={os.environ['LLM_MODEL']!r} "
              f"is not in the served list above - the call will likely 404.")


def platform_success(meta):
    """Booking truth from the platform outcome when it gives one; None = unknown
    (then we fall back to the judge). Handles bool (Retell) and string (Vapi)."""
    s = meta.get("success")
    if isinstance(s, bool):
        return s
    if isinstance(s, str):
        t = s.strip().lower()
        if t in ("true", "pass", "passed", "success", "successful", "yes"):
            return True
        if t in ("false", "fail", "failed", "unsuccessful", "no"):
            return False
    return None


def booking_made(meta, verdicts):
    """(made, source) per rules.evaluate's contract: platform flag if present, else
    the cta_close verdict's client_agreed check."""
    ps = platform_success(meta)
    if ps is not None:
        return ps, "platform.success"
    v = verdicts.get("cta_close")
    if v:
        for c in v.checks:
            if c.name == "client_agreed":
                return c.verdict == "pass", "cta_close.client_agreed"
    return False, "unknown (no platform flag, no cta_close verdict)"


def objection_summary(verdicts):
    """(handled, detail) - was at least one real objection handled well?"""
    v = verdicts.get("objection")
    if not v:
        return None, "no objection task"
    real = [c for c in v.checks if c.verdict != "n/a"]
    if not real:
        return False, "no objections detected (or all n/a)"
    handled = sum(1 for c in real if c.verdict == "pass")
    return handled > 0, f"{handled}/{len(real)} handled (pass)"


def print_ground_truth(profile, verdicts, book, book_src):
    print("\nGROUND-TRUTH CHECK (scripted scenario Anna / \"New Address\")")
    rooms = R.field_value(profile, "rooms")
    budget = R.field_value(profile, "budget")
    obj_ok, obj_detail = objection_summary(verdicts)

    def row(label, expected, got, ok):
        mark = "OK " if ok else "?? "
        print(f"  {mark} {label:20s} expected {str(expected):14s} got {got}")

    row("rooms", GROUND_TRUTH["rooms"], rooms, str(rooms) == str(GROUND_TRUTH["rooms"]))
    row("budget", f"{GROUND_TRUTH['budget']:,}", budget, budget is not None)
    row("objection handled", "yes", obj_detail, bool(obj_ok))
    row("booking made", "yes", f"{book} (via {book_src})", bool(book))


def print_evidence(verdicts):
    """Compact dump so each verdict can be checked against the transcript turns."""
    print("\nVERDICTS (evidence for hand-check):")
    for task, v in verdicts.items():
        for c in v.checks:
            ev = ",".join(c.evidence_turns) if c.evidence_turns else "-"
            q = (c.quote or "").replace("\n", " ")
            print(f"  [{task}] {c.name}: {c.verdict} (s{c.score}) turns={ev}"
                  + (f'  "{q[:70]}"' if q else ""))


def run_one(path, *, save=True):
    adapter = E.pick_adapter(path.name)
    if adapter is None:
        print(f"(skip) {path.name}: filename has no 'retell'/'vapi'")
        return
    turns, meta = adapter(E.load(path.name))
    label = path.stem[5:] if path.stem.lower().startswith("call_") else path.stem

    print(f"\n{'='*72}\n{label}  ({meta['platform']}, {len(turns)} turns)  "
          f"call_id={meta.get('call_id')}")
    sc = S.scorecard(turns, meta, source=label)

    result = J.judge_call(turns, meta)          # default http transport + disk cache
    book, book_src = booking_made(meta, result["verdicts"])
    rr = R.evaluate(result["profile"], booking_made=book, source="llm")
    sc = S.attach_judge(sc, result, rr)

    S.print_scorecard(sc)
    print_ground_truth(result["profile"], result["verdicts"], book, book_src)
    print_evidence(result["verdicts"])

    if save:
        RUNS.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out = RUNS / f"{path.stem}_judged_{stamp}.json"
        out.write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  -> artifact: {out}")


def main():
    ap = argparse.ArgumentParser(description="First real LLM judge run on the samples.")
    ap.add_argument("--no-save", action="store_true", help="don't write run artifacts")
    ap.add_argument("--only", help="run only samples whose filename contains this")
    args = ap.parse_args()

    preflight()
    for path in sorted(E.SAMPLES.glob("*.json")):
        if args.only and args.only.lower() not in path.name.lower():
            continue
        run_one(path, save=not args.no_save)


if __name__ == "__main__":
    main()
