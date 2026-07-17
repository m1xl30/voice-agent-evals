"""
Jury: the same judge tasks run by SEVERAL LLM families, compared per check.
Pattern from local-llm-eval-lab jury/jury.py: sequential judges (one model on the
GPU at a time), median across judges, spread, and a DISAGREE flag (spread >= 2).
Transport/caching/rubrics are all reused from judge.py - this file only orchestrates
and aggregates.

Usage:
  py -3 src\\jury.py --run     judge both samples with the model in env LLM_MODEL
                              (endpoint must serve it; cached tasks are free) and
                              save runs/jury/<call>__<model>.json
  py -3 src\\jury.py --report  aggregate all saved jury files into the comparison
                              matrix + per-judge ground-truth agreement

Swap models on the SAME GPU box between --run calls (kill vLLM, launch the next
model id, same --api-key/port); each run is cached, so reruns and --report are free.
"""
import argparse
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_mvp as E
import judge as J
import rules as R
import run_judge as RJ
import scorecard as S
import verdict as V

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

JURY_DIR = Path(__file__).resolve().parent.parent / "runs" / "jury"

SCORE = {"pass": 3, "partial": 2, "fail": 1}          # n/a excluded from medians
LETTER = {"pass": "P", "partial": "p", "fail": "F", "n/a": "."}


def safe_name(model):
    return "".join(c if c.isalnum() or c in "._-" else "-" for c in model)


# ---------- run one judge over both samples ----------

def run_current_model():
    model = os.environ.get("LLM_MODEL")
    if not model:
        sys.exit("[jury] set LLM_MODEL (and LLM_BASE_URL/LLM_API_KEY) first.")
    JURY_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(E.SAMPLES.glob("*.json")):
        adapter = E.pick_adapter(path.name)
        if adapter is None:
            continue
        turns, meta = adapter(E.load(path.name))
        label = path.stem[5:] if path.stem.lower().startswith("call_") else path.stem
        print(f"[jury] {model} <- {label} ({len(turns)} turns) ...")
        t0 = time.time()
        result = J.judge_call(turns, meta)
        elapsed = round(time.time() - t0, 1)
        book, book_src = RJ.booking_made(meta, result["verdicts"])
        rr = R.evaluate(result["profile"], booking_made=book, source="llm")
        failed = [t for t, v in result["verdicts"].items()
                  if all(c.verdict == "n/a" and "failed" in c.reason for c in v.checks)]
        if failed:
            print(f"[jury]   WARNING: tasks failed against the endpoint: {failed} "
                  f"(saved as n/a; rerun after fixing the endpoint to fill them)")
        out = {
            "model": model,
            "call": label,
            "call_id": meta.get("call_id"),
            "elapsed_s": elapsed,   # wall time incl. cache hits (cached tasks ~0s)
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "profile": result["profile"],
            "verdicts": {t: v.as_dict() for t, v in result["verdicts"].items()},
            "rules": rr,
            "booking": {"made": book, "source": book_src},
            "ground_truth": gt_row(result["profile"], result["verdicts"], book),
        }
        f = JURY_DIR / f"{label}__{safe_name(model)}.json"
        f.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[jury]   -> {f.name}")


def gt_row(profile, verdicts, booking):
    """Per-judge ground-truth agreement on the scripted scenario (see run_judge)."""
    rooms = R.field_value(profile, "rooms")
    budget = R.field_value(profile, "budget")
    obj_ok, obj_detail = RJ.objection_summary(verdicts)
    return {
        "rooms_ok": str(rooms) == str(RJ.GROUND_TRUTH["rooms"]),
        "budget_ok": budget is not None,
        "objection_ok": bool(obj_ok),
        "booking_ok": bool(booking),
        "detail": {"rooms": rooms, "budget": budget, "objection": obj_detail},
    }


# ---------- aggregate saved runs ----------

def load_runs():
    """{call_label: {model: saved_dict}} from runs/jury/*.json"""
    by_call = {}
    for f in sorted(JURY_DIR.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        by_call.setdefault(d["call"], {})[d["model"]] = d
    return by_call


def norm_check(task, name):
    """Align legacy free-form check names with the canonical (schema-enum) ones.
    Runs saved before the enum existed used objection_<n>_<topic> / return_08 etc."""
    if task == "objection":
        m = re.match(r"objection_\d+_([a-z_]+)$", name)
        if m:
            return "objection_" + m.group(1)
    if task == "goal_return":
        m = re.match(r"return_T?(\d+)$", name)
        if m:
            return f"return_T{int(m.group(1)):02d}"
    return name


def check_rows(models, runs_for_call):
    """Row per (task, check name): {key, verdicts per model, median, spread}."""
    keys, seen = [], set()
    for m in models:
        for task, v in (runs_for_call.get(m, {}).get("verdicts") or {}).items():
            for c in v["checks"]:
                k = (task, norm_check(task, c["name"]))
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
    rows = []
    for task, name in keys:
        verd = {}
        for m in models:
            v = (runs_for_call.get(m, {}).get("verdicts") or {}).get(task)
            got = next((c for c in v["checks"]
                        if norm_check(task, c["name"]) == name), None) if v else None
            verd[m] = got["verdict"] if got else None      # None = judge lacks this check
        scores = [SCORE[x] for x in verd.values() if x in SCORE]
        rows.append({
            "task": task, "check": name, "verdicts": verd,
            "median": statistics.median(scores) if scores else None,
            "spread": (max(scores) - min(scores)) if scores else None,
            "disagree": bool(scores) and (max(scores) - min(scores)) >= 2,
        })
    return rows


def report():
    by_call = load_runs()
    if not by_call:
        sys.exit(f"[jury] nothing saved yet in {JURY_DIR} - do --run first.")
    models = sorted({m for runs in by_call.values() for m in runs})
    short = {m: m.split("/")[-1][:22] for m in models}

    print(f"JURY REPORT  ({len(models)} judges)")
    for m in models:
        print(f"  judge: {m}")

    out = {"generated_at": datetime.now(timezone.utc).isoformat(),
           "judges": models, "calls": {}}
    for call, runs in by_call.items():
        rows = check_rows(models, runs)
        out["calls"][call] = rows
        head = " ".join(f"{short[m]:>22s}" for m in models)
        print(f"\n=== {call} ===\n{'task:check':38s} {head}  med spr")
        for r in rows:
            cells = " ".join(f"{(LETTER.get(r['verdicts'][m], '-') if r['verdicts'][m] else '-'):>22s}"
                             for m in models)
            flag = "  <-- DISAGREE" if r["disagree"] else ""
            med = "-" if r["median"] is None else r["median"]
            spr = "-" if r["spread"] is None else r["spread"]
            print(f"{(r['task'] + ':' + r['check'])[:38]:38s} {cells}  {med:>3} {spr:>3}{flag}")

        print(f"{'--- ground truth (4 checks) ---':38s}")
        for m in models:
            gt = runs.get(m, {}).get("ground_truth")
            if not gt:
                print(f"  {short[m]:22s} (no run)")
                continue
            n_ok = sum(gt[k] for k in ("rooms_ok", "budget_ok", "objection_ok", "booking_ok"))
            marks = " ".join(k.replace('_ok', '') + ("+" if gt[k] else "-")
                             for k in ("rooms_ok", "budget_ok", "objection_ok", "booking_ok"))
            print(f"  {short[m]:22s} {n_ok}/4  {marks}")

    n_dis = sum(1 for rows in out["calls"].values() for r in rows if r["disagree"])
    n_all = sum(len(rows) for rows in out["calls"].values())
    print(f"\nDISAGREEMENT: {n_dis}/{n_all} checks split the jury (spread >= 2)")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    f = JURY_DIR.parent / f"jury_report_{stamp}.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report saved -> {f}")


def scorecards():
    """Full per-(call, model) scorecard artifacts from the SAVED jury verdicts -
    code metrics + [LLM] rows + funnel rules, no endpoint needed. Files go to
    runs/scorecards/<call>__<model>_scorecard.json; cards also print to console."""
    out_dir = JURY_DIR.parent / "scorecards"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = {}
    for path in sorted(E.SAMPLES.glob("*.json")):
        adapter = E.pick_adapter(path.name)
        if adapter is None:
            continue
        label = path.stem[5:] if path.stem.lower().startswith("call_") else path.stem
        samples[label] = adapter(E.load(path.name))
    for f in sorted(JURY_DIR.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d["call"] not in samples:
            continue
        turns, meta = samples[d["call"]]
        sc = S.scorecard(turns, meta, source=f"{d['call']} judged by {d['model']}")
        verdicts = {t: V.parse_verdict(json.dumps(vd)) for t, vd in d["verdicts"].items()}
        sc = S.attach_judge(sc, {"verdicts": verdicts, "profile": d.get("profile")},
                            d.get("rules"))
        S.print_scorecard(sc)
        out = out_dir / f"{d['call']}__{safe_name(d['model'])}_scorecard.json"
        out.write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"   -> {out}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true", help="judge samples with env LLM_MODEL")
    ap.add_argument("--report", action="store_true", help="aggregate saved jury runs")
    ap.add_argument("--scorecards", action="store_true",
                    help="full scorecard artifacts from saved jury verdicts")
    args = ap.parse_args()
    if args.run:
        run_current_model()
    if args.report:
        report()
    if args.scorecards:
        scorecards()
    if not (args.run, args.report, args.scorecards).count(True):
        print(__doc__)


if __name__ == "__main__":
    main()
