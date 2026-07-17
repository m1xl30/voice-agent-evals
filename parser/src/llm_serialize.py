"""
Serialize a canonical call into an LLM-ready transcript: numbered, timestamped
turns that a verdict can cite by id (T01, T02, ...). No LLM here - pure formatting.

The turn ids are the evidence anchors: every judge verdict must reference them, so
a human can jump to the exact place in the call. Code-detected events (barge-ins)
can be annotated inline for hybrid tasks (e.g. "return to goal after interruption").

Run standalone to preview:  py -3 src/llm_serialize.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_mvp as E


def serialize_turns(turns, annotations=None):
    """turns: canonical turns (raw or merged). annotations: optional {turn_id: str}
    to tag a line inline (e.g. {"T07": "barge-in"}).

    Returns (text, index):
      text  - one line per turn: 'T07 [45.2-48.1] client: <text>  (barge-in)'
      index - {"T07": turn_dict} so a verdict's evidence_turns can be resolved back.
    """
    ts = E.merge_same_speaker(turns)
    annotations = annotations or {}
    lines, index = [], {}
    for i, t in enumerate(ts, 1):
        tid = f"T{i:02d}"
        index[tid] = t
        if t["start"] is not None and t["end"] is not None:
            span = f"[{t['start']:.1f}-{t['end']:.1f}]"
        else:
            span = "[--]"
        tag = f"  ({annotations[tid]})" if tid in annotations else ""
        lines.append(f"{tid} {span} {t['speaker']}: {t['text'].strip()}{tag}")
    return "\n".join(lines), index


def barge_in_annotations(turns, metrics):
    """Map code-detected barge-ins (from eval_mvp.metrics) to turn ids, so the
    hybrid 'goal_return' task sees where the client interrupted. Matches a barge-in
    by its start second to the client turn that starts there."""
    ts = E.merge_same_speaker(turns)
    ann = {}
    for start_s, *_ in metrics.get("barge_ins", []):
        for i, t in enumerate(ts, 1):
            if t["speaker"] == "client" and t["start"] is not None \
                    and abs(t["start"] - start_s) < 0.15:
                ann[f"T{i:02d}"] = "barge-in"
                break
    return ann


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    for path in sorted(E.SAMPLES.glob("*.json")):
        adapter = E.pick_adapter(path.name)
        if adapter is None:
            continue
        turns, meta = adapter(E.load(path.name))
        m = E.metrics(turns)
        text, index = serialize_turns(turns, barge_in_annotations(turns, m))
        print(f"\n===== {meta['platform']} ({len(index)} turns) =====")
        print(text[:1200])
