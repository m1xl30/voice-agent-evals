"""
Phase 4: calibrate the judge against HUMAN labels (pattern from
local-llm-eval-lab jury/calibrate.py: gold truth -> per-judge bias/MAE; here the
gold is a human filling the same checks the judge produces).

Loop:
  1. py -3 src\\calibrate.py --sheets
     For every call in samples/: writes labels/<call>__sheet.md (readable
     transcript) and labels/<call>.json (checklist template). Existing label
     files are NEVER overwritten - they hold human work.
  2. A human reads the sheet and fills each check in the .json with
     pass / partial / fail / n⁄a (leave "" for checks that don't apply).
  3. py -3 src\\calibrate.py --agreement
     Compares every filled label file against every saved jury run
     (runs/jury/*.json): per-judge agreement %, bias (strict/lenient) on the
     pass=3/partial=2/fail=1 scale, and each mismatch with the judge's quote -
     the review queue for rubric tuning. Artifact -> runs/calibration_*.json.

A task is trusted when judge-vs-human agreement is high (~90%+) on enough
calls; below that, tune the rubric and re-measure (reruns are cache-cheap).
"""
import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_mvp as E
import llm_serialize as LS
import tasks as T
import jury as JY

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

LABELS = Path(__file__).resolve().parent.parent / "labels"
VALID = ("pass", "partial", "fail", "n/a", "")


def call_context(path):
    """(label, transcript_text, expected {task: [check, ...]}) for one sample."""
    adapter = E.pick_adapter(path.name)
    if adapter is None:
        return None
    turns, meta = adapter(E.load(path.name))
    label = path.stem[5:] if path.stem.lower().startswith("call_") else path.stem
    m = E.metrics(turns)
    ann = LS.barge_in_annotations(turns, m)
    text, _ = LS.serialize_turns(turns, ann)
    ctx = {"script": None, "barge_ins": m["barge_ins"], "barge_in_ids": sorted(ann)}
    expected = {}
    for task in T.DEFAULT_TASKS:
        if task == "extract_profile":
            continue
        names = T.expected_checks(task, ctx)
        if names:
            expected[task] = names
    return label, text, expected


def make_sheets():
    LABELS.mkdir(exist_ok=True)
    for path in sorted(E.SAMPLES.glob("*.json")):
        got = call_context(path)
        if got is None:
            continue
        label, text, expected = got
        sheet = LABELS / f"{label}__sheet.md"
        sheet.write_text(
            f"# {label} - labeling sheet\n\n"
            "Read the transcript, then fill labels/" + label + ".json: for each\n"
            "check put pass / partial / fail / n⁄a (leave \"\" if not applicable,\n"
            "e.g. an objection topic that never came up).\n\n```\n" + text + "\n```\n",
            encoding="utf-8")
        jf = LABELS / f"{label}.json"
        if jf.exists():
            print(f"(kept)  {jf.name} - already exists, not overwritten")
        else:
            template = {
                "call": label, "labeled_by": "", "labeled_at": "",
                "checks": {f"{task}:{name}": "" for task, names in expected.items()
                           for name in names},
            }
            jf.write_text(json.dumps(template, ensure_ascii=False, indent=2),
                          encoding="utf-8")
            print(f"(new)   {jf.name} ({sum(len(v) for v in expected.values())} checks)")
        print(f"        sheet: {sheet.name}")


def load_labels():
    """{call: {task:check: verdict}} from filled label files (empty entries and
    unfilled files are skipped)."""
    out = {}
    for f in sorted(LABELS.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        filled = {k: v.strip().lower() for k, v in (d.get("checks") or {}).items()
                  if isinstance(v, str) and v.strip()}
        bad = [k for k, v in filled.items() if v not in VALID]
        if bad:
            sys.exit(f"[calibrate] {f.name}: invalid verdicts for {bad} "
                     f"(use pass/partial/fail/n⁄a)")
        if filled:
            out[d.get("call", f.stem)] = filled
    return out


def agreement():
    humans = load_labels()
    if not humans:
        sys.exit(f"[calibrate] no filled label files in {LABELS} - run --sheets "
                 "and fill the checklists first.")
    by_call = JY.load_runs()
    models = sorted({m for runs in by_call.values() for m in runs})
    stats = {m: {"n": 0, "agree": 0, "diffs": [], "per_task": {}} for m in models}
    mismatches = []

    for call, checks in humans.items():
        runs = by_call.get(call) or {}
        for key, truth in checks.items():
            task, name = key.split(":", 1)
            for m in models:
                v = (runs.get(m, {}).get("verdicts") or {}).get(task)
                got = None
                if v:
                    got = next((c["verdict"] for c in v["checks"]
                                if JY.norm_check(task, c["name"]) == name), None)
                if got is None:
                    continue  # judge never produced this check - not comparable
                st = stats[m]
                st["n"] += 1
                pt = st["per_task"].setdefault(task, {"n": 0, "agree": 0})
                pt["n"] += 1
                if got == truth:
                    st["agree"] += 1
                    pt["agree"] += 1
                else:
                    quote = next((c.get("quote", "") for c in v["checks"]
                                  if JY.norm_check(task, c["name"]) == name), "")
                    mismatches.append({"call": call, "check": key, "human": truth,
                                       "judge": m, "got": got, "quote": quote[:90]})
                if truth in JY.SCORE and got in JY.SCORE:
                    st["diffs"].append(JY.SCORE[got] - JY.SCORE[truth])

    print(f"CALIBRATION  ({len(humans)} labeled calls, {len(models)} judges)")
    print(f"{'judge':30s} {'agree':>9s} {'bias':>6s}  per-task agreement")
    result = {}
    for m in models:
        st = stats[m]
        if not st["n"]:
            print(f"{m.split('/')[-1]:30s} (no comparable checks)")
            continue
        acc = st["agree"] / st["n"]
        bias = round(statistics.mean(st["diffs"]), 2) if st["diffs"] else None
        tag = ("strict" if bias is not None and bias < -0.3 else
               "lenient" if bias is not None and bias > 0.3 else "ok")
        per = " ".join(f"{t}={pt['agree']}/{pt['n']}"
                       for t, pt in sorted(st["per_task"].items()))
        print(f"{m.split('/')[-1]:30s} {st['agree']:>4d}/{st['n']:<4d} "
              f"{('' if bias is None else f'{bias:+.2f}'):>6s}  {per}  ({tag})")
        result[m] = {"n": st["n"], "agree": st["agree"], "accuracy": round(acc, 3),
                     "bias": bias, "per_task": st["per_task"]}

    if mismatches:
        print(f"\nMISMATCHES ({len(mismatches)}) - the rubric-tuning review queue:")
        for x in mismatches:
            print(f"  {x['call']} {x['check']:42s} human={x['human']:7s} "
                  f"{x['judge'].split('/')[-1]}={x['got']:7s} \"{x['quote']}\"")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = JY.JURY_DIR.parent / f"calibration_{stamp}.json"
    out.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "labeled_calls": sorted(humans), "judges": models,
        "results": result, "mismatches": mismatches,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ncalibration artifact -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sheets", action="store_true",
                    help="generate labeling sheets for every sample call")
    ap.add_argument("--agreement", action="store_true",
                    help="judge-vs-human agreement from filled label files")
    args = ap.parse_args()
    if args.sheets:
        make_sheets()
    if args.agreement:
        agreement()
    if not (args.sheets or args.agreement):
        print(__doc__)


if __name__ == "__main__":
    main()
