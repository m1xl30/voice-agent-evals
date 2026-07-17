"""
MVP eval: reads real Retell/Vapi call dumps, normalizes them into a single
canonical format, and computes metrics in code (no LLM).

Call samples live in ../samples/ (at the parser/ root).
Run:  py -3 parser/src/eval_mvp.py   (or from the src folder:  py -3 eval_mvp.py)
"""
import json
import re
import statistics
import sys
from pathlib import Path

# Windows console defaults to cp1252 -> force UTF-8, otherwise Cyrillic breaks
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
# samples live at the parser/ root (one level above src/); also support the old layout
SAMPLES = next((p for p in (HERE.parent / "samples", HERE / "samples") if p.exists()),
               HERE.parent / "samples")

# --- thresholds ---
MERGE_GAP_S = 0.4                # merge adjacent turns of the SAME speaker (ASR fragments)
INTERRUPT_MIN_OVERLAP_S = 0.25   # shorter -> no real voice overlap
FLOOR_EPS_S = 0.15               # tolerance: client holds the floor if they finish ~at agent's end
YIELD_BAD_S = 0.5                # yielded slower than this -> agent "barrels through"
IGNORE_MIN_WORDS = 3             # client spoke this many words over the agent, agent didn't yield = ignored
IGNORE_MIN_DUR_S = 0.8           # ... or talked over the agent longer than this
BACKCHANNEL_MAX_WORDS = 3        # backchannel: <= this many words, all from the set below
BACKCHANNEL_MAX_DUR_S = 1.2      # ... and not longer than this
DEAD_AIR_S = 2.0                 # pause longer than this -> dead air
DEAD_AIR_BAD_S = 3.0
STALL_S = 0.7                    # gap between words inside an agent turn -> TTS stall
MONOLOGUE_LONG_S = 30.0

# Language data (must match the call audio): short acknowledgements
BACKCHANNEL_WORDS = {
    "yep", "yes", "yeah", "yup", "ok", "okay", "mhm", "mm", "uhhuh", "uhuh",
    "right", "sure", "gotcha", "no", "k",
}
# Language data: filler words
FILLER_WORDS = {
    "um", "uh", "er", "erm", "hmm", "like", "basically", "actually", "literally",
}


def load(name):
    return json.loads((SAMPLES / name).read_text(encoding="utf-8-sig"))


def prompt_fingerprint(text):
    """Short stable hash of an agent system prompt - the version key for A/B
    comparison of prompt edits (optimize.py). None when no prompt is embedded."""
    if not text:
        return None
    import hashlib
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


# ---------- ADAPTERS: source -> canonical format ----------
# canonical turn = {speaker, start, end, text, nwords, words:[(start,end),...]}

def build_capabilities(turns, channels, has_internal_events, has_outcome,
                       has_kb=False, has_script=False):
    """Capabilities flags per eval-canonical-format.md section 3 (graceful degradation).
    has_kb/has_script stay False until a client provides a knowledge base / script -
    they gate the grounding and full script-compliance tasks."""
    return {
        "has_audio": channels != "none",
        "channels": channels,
        "has_word_timestamps": any(t["words"] for t in turns),
        "has_internal_events": has_internal_events,
        "has_transcript": any(t["text"] for t in turns),
        "has_kb": has_kb,
        "has_script": has_script,
        "has_outcome": has_outcome,
    }


def adapt_retell(d):
    turns = []
    for t in d.get("transcript_object", []):
        words = t.get("words") or []
        text = t.get("content", "") or ""
        turns.append({
            "speaker": "agent" if t.get("role") == "agent" else "client",
            "start": words[0]["start"] if words else None,
            "end": words[-1]["end"] if words else None,
            "text": text,
            "nwords": len(text.split()),
            "words": [(w["start"], w["end"]) for w in words] if words else [],
        })
    ca = d.get("call_analysis") or {}
    lat_all = d.get("latency") or {}
    lat = lat_all.get("e2e") or {}
    channels = ("stereo" if d.get("recording_multi_channel_url")
                else "mono" if d.get("recording_url") else "none")
    meta = {
        "platform": "Retell", "duration_s": d.get("duration_ms", 0) / 1000.0,
        "call_id": d.get("call_id"), "agent_id": d.get("agent_id"),
        # Retell doesn't embed the prompt text, but versions the agent config -
        # group runs by agent_version to A/B a prompt change
        "agent_version": d.get("agent_version"), "prompt_hash": None,
        "agent_prompt": None,
        "prompt_version": (f"v{d['agent_version']}"
                           if d.get("agent_version") is not None else None),
        "ended": d.get("disconnection_reason"), "success": ca.get("call_successful"),
        "in_voicemail": ca.get("in_voicemail"),
        "sentiment": ca.get("user_sentiment"),
        "platform_lat_p50": lat.get("p50"), "platform_lat_p90": lat.get("p90"),
        # per-stage p50 breakdown (ms): where the pause comes from
        "platform_lat_breakdown": {
            k: (lat_all.get(k) or {}).get("p50") for k in ("asr", "llm", "tts")
        } if lat_all else None,
        "platform_interruptions": None,   # Retell doesn't report its own count
        "audio": {"mixed_url": d.get("recording_url"),
                  "multi_channel_url": d.get("recording_multi_channel_url")},
        "capabilities": build_capabilities(
            turns, channels,
            has_internal_events=bool(lat_all),
            has_outcome=d.get("disconnection_reason") is not None
                        or ca.get("call_successful") is not None),
    }
    return turns, meta


def adapt_vapi(d):
    turns = []
    for m in d.get("messages", []):
        role = m.get("role")
        if role not in ("bot", "user"):
            continue
        start = m.get("secondsFromStart")
        dur = m.get("duration")
        end = (start + dur / 1000.0) if (start is not None and dur is not None) else None
        text = m.get("message", "") or ""
        wlc = (m.get("metadata") or {}).get("wordLevelConfidence") or []
        turns.append({
            "speaker": "agent" if role == "bot" else "client",
            "start": start, "end": end, "text": text, "nwords": len(text.split()),
            "words": [(w["start"], w["end"]) for w in wlc],
        })
    # Vapi embeds the agent's system prompt in the dump (messages[0], role
    # "system") - extract + hash it so runs group by prompt version and the
    # script_compliance task can judge against the REAL script (full mode)
    sys_prompt = next((m.get("message") for m in d.get("messages", [])
                       if m.get("role") == "system" and m.get("message")), None)
    an = d.get("analysis") or {}
    ends = [t["end"] for t in turns if t["end"] is not None]
    # latency breakdown lives in artifact.performanceMetrics.turnLatencies (ms per turn)
    pm = (d.get("artifact") or {}).get("performanceMetrics") or {}
    tls = pm.get("turnLatencies") or []

    def stage_p50(key):
        vals = [t[key] for t in tls if t.get(key) is not None]
        return pct(vals, 50)

    e2e = [t["turnLatency"] for t in tls if t.get("turnLatency") is not None]
    channels = ("stereo" if d.get("stereoRecordingUrl")
                else "mono" if d.get("recordingUrl") else "none")
    meta = {
        "platform": "Vapi", "duration_s": max(ends) if ends else 0.0,
        "call_id": d.get("id"), "agent_id": d.get("assistantId"),
        "agent_version": None, "prompt_hash": prompt_fingerprint(sys_prompt),
        "agent_prompt": sys_prompt,
        "prompt_version": prompt_fingerprint(sys_prompt),
        "ended": d.get("endedReason"), "success": an.get("successEvaluation"),
        # Vapi has no boolean flag; detect from the end reason, None = unknown
        "in_voicemail": ("voicemail" in str(d.get("endedReason")).lower()) or None
                        if d.get("endedReason") else None,
        "sentiment": None,
        "platform_lat_p50": pct(e2e, 50), "platform_lat_p90": pct(e2e, 90),
        "platform_lat_breakdown": {
            "asr": stage_p50("transcriberLatency"), "llm": stage_p50("modelLatency"),
            "tts": stage_p50("voiceLatency"), "endpointing": stage_p50("endpointingLatency"),
        } if tls else None,
        # platform's own overlap counts - cross-check for analyze_overlaps
        "platform_interruptions": {
            "by_client": pm.get("numAssistantInterrupted"),
            "by_agent": pm.get("numUserInterrupted"),
        } if pm else None,
        "audio": {"mixed_url": d.get("recordingUrl"),
                  "stereo_url": d.get("stereoRecordingUrl")},
        "capabilities": build_capabilities(
            turns, channels,
            has_internal_events=bool(tls),
            has_outcome=d.get("endedReason") is not None
                        or an.get("successEvaluation") is not None,
            has_script=bool(sys_prompt)),
    }
    return turns, meta


# ---------- PREP: merge ASR fragments ----------

def merge_same_speaker(turns):
    """ASR often splits one utterance into pieces ("What" + "apartments are available now?").
    Merge adjacent turns of the same speaker when the gap between them is < MERGE_GAP_S.
    This removes false barge-ins from fragments and fixes question/monologue counting."""
    ts = sorted([t for t in turns if t["start"] is not None and t["end"] is not None],
                key=lambda x: x["start"])
    out = []
    for t in ts:
        if out and out[-1]["speaker"] == t["speaker"] and t["start"] - out[-1]["end"] <= MERGE_GAP_S:
            p = out[-1]
            p["end"] = t["end"]
            p["text"] = (p["text"].rstrip() + " " + t["text"].lstrip()).strip()
            p["nwords"] += t["nwords"]
            p["words"] = p["words"] + t["words"]
        else:
            out.append(dict(t))
    return out


# ---------- METRICS (code, no LLM) ----------

def pct(vals, p):
    if not vals:
        return None
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def is_backchannel(text, dur=None):
    """Short acknowledgement: few words, all from the set, and (if known) short in duration."""
    if dur is not None and dur > BACKCHANNEL_MAX_DUR_S:
        return False
    toks = re.findall(r"\w+", text.lower())
    if not toks:
        return True
    return len(toks) <= BACKCHANNEL_MAX_WORDS and all(t in BACKCHANNEL_WORDS for t in toks)


def count_fillers(text):
    toks = re.findall(r"\w+", text.lower())
    return sum(1 for t in toks if t in FILLER_WORDS)


def analyze_overlaps(ts):
    """[1.1] Clean voice-overlap detector.

    For each client turn, find the agent turn that was sounding at that moment, and
    compute the REAL voice overlap = min(agent_end, client_end) - client_start
    (not agent_end - client_start, which inflated on short client fragments).

    Classes:
      * backchannel  - short "uh-huh/yes/yep" over the agent's speech (agent need not stop);
      * barge-in     - client took the floor (finished at/after the agent's end), agent yielded;
                       yield = how long the agent kept talking after the client started
                       (>YIELD_BAD -> barrels through);
      * ignored      - client talked over substantively, but the agent did NOT yield and finished.
    Short false-starts ("Or", "uhh") over the speech that the agent didn't yield to are dropped.
    """
    agents = [t for t in ts if t["speaker"] == "agent"]
    backchannels, barge_ins, ignored = [], [], []
    for c in ts:
        if c["speaker"] != "client":
            continue
        # the agent holding the floor when the client started: latest agent turn starting before c.start
        active = [a for a in agents if a["start"] <= c["start"] < a["end"]]
        if not active:
            continue
        a = max(active, key=lambda x: x["start"])
        overlap = min(a["end"], c["end"]) - c["start"]
        if overlap < INTERRUPT_MIN_OVERLAP_S:
            continue
        c_dur = c["end"] - c["start"]
        if is_backchannel(c["text"], c_dur):
            backchannels.append((round(c["start"], 1), c["text"][:45]))
            continue
        floor_taken = c["end"] >= a["end"] - FLOOR_EPS_S   # client held the floor to the agent's end
        if floor_taken:
            yield_s = a["end"] - c["start"]
            barge_ins.append((round(c["start"], 1), round(overlap, 2), round(yield_s, 2),
                              c["text"][:45], yield_s > YIELD_BAD_S))
        elif c["nwords"] >= IGNORE_MIN_WORDS or c_dur >= IGNORE_MIN_DUR_S:
            ignored.append((round(c["start"], 1), round(overlap, 2), c["text"][:45]))
        # otherwise: short false-start over the speech, agent not interrupted -> don't count
    return backchannels, barge_ins, ignored


def analyze_agent_interruptions(ts):
    """[2.1] Agent talking over a still-speaking client (dominating / not listening).

    Mirror of analyze_overlaps with roles swapped: for each agent turn, find the client
    turn sounding when the agent started and measure the real overlap. Agent backchannels
    ("mhm" over the client) are excluded. cut_off=True means the client fell silent by
    the time the agent finished (the agent talked them down)."""
    clients = [t for t in ts if t["speaker"] == "client"]
    interrupts = []
    for a in ts:
        if a["speaker"] != "agent":
            continue
        active = [c for c in clients if c["start"] <= a["start"] < c["end"]]
        if not active:
            continue
        c = max(active, key=lambda x: x["start"])
        overlap = min(c["end"], a["end"]) - a["start"]
        if overlap < INTERRUPT_MIN_OVERLAP_S:
            continue
        if is_backchannel(a["text"], a["end"] - a["start"]):
            continue
        cut_off = c["end"] <= a["end"] + FLOOR_EPS_S
        interrupts.append((round(a["start"], 1), round(overlap, 2), a["text"][:45], cut_off))
    return interrupts


def metrics(turns):
    ts = merge_same_speaker(turns)

    # [1] response latency + [dead air] over time-adjacent turns
    latencies, dead_air = [], []
    for prev, cur in zip(ts, ts[1:]):
        gap = cur["start"] - prev["end"]
        if prev["speaker"] == "client" and cur["speaker"] == "agent" and gap >= 0:
            latencies.append(gap)
        if gap > DEAD_AIR_S:
            dead_air.append((round(prev["end"], 1), round(gap, 2)))

    # [1.1] overlaps
    backchannels, barge_ins, ignored = analyze_overlaps(ts)
    # [2.1] the reverse direction: agent talking over the client
    agent_interrupts = analyze_agent_interruptions(ts)

    # [4] agent speech rate; talk ratio
    agent_talk = sum(t["end"] - t["start"] for t in ts if t["speaker"] == "agent")
    client_talk = sum(t["end"] - t["start"] for t in ts if t["speaker"] == "client")
    agent_turns = [t for t in ts if t["speaker"] == "agent"]
    agent_words = sum(t["nwords"] for t in agent_turns)

    # [5] monologue
    monologues = [t["end"] - t["start"] for t in agent_turns]
    max_monologue = max(monologues) if monologues else 0.0
    long_monologues = sum(1 for m in monologues if m > MONOLOGUE_LONG_S)

    # [6] agent filler words (per minute)
    fillers = sum(count_fillers(t["text"]) for t in agent_turns)
    filler_per_min = fillers / (agent_talk / 60.0) if agent_talk else None

    # [7] agent question ratio
    q_turns = sum(1 for t in agent_turns if "?" in t["text"])
    q_ratio = q_turns / len(agent_turns) if agent_turns else None

    # [9] TTS stalls: gaps between words inside an agent turn
    stalls = []
    intra_silence, intra_span = 0.0, 0.0
    for t in agent_turns:
        if not t["words"]:
            continue
        intra_span += t["words"][-1][1] - t["words"][0][0]
        intra_silence += (t["words"][-1][1] - t["words"][0][0]) - sum(e - s for s, e in t["words"])
        for (s1, e1), (s2, e2) in zip(t["words"], t["words"][1:]):
            if s2 - e1 > STALL_S:
                stalls.append(round(s2 - e1, 2))

    return {
        "n_turns": len(ts),
        # [1] latency + spread (jitter)
        "lat_p50": pct(latencies, 50), "lat_p90": pct(latencies, 90), "n_lat": len(latencies),
        "lat_jitter": statistics.pstdev(latencies) if len(latencies) >= 2 else None,
        "lat_max": max(latencies) if latencies else None,
        "agent_talk": agent_talk, "client_talk": client_talk,
        "talk_ratio": (agent_talk / client_talk) if client_talk else None,
        "backchannels": backchannels, "barge_ins": barge_ins, "ignored": ignored,
        "agent_interrupts": agent_interrupts,
        "wpm": (agent_words / (agent_talk / 60.0)) if agent_talk else None,
        "max_monologue": max_monologue, "long_monologues": long_monologues,
        "filler_per_min": filler_per_min, "fillers": fillers,
        "q_ratio": q_ratio,
        "dead_air": dead_air,
        "stalls": stalls,
        # [silence ratio inside agent turns] - is the speech choppy
        "silence_ratio": (intra_silence / intra_span) if intra_span else None,
        "has_agent_words": any(t["words"] for t in agent_turns),
    }


# ---------- REPORT ----------

def fmt(x, suff=""):
    return f"{x:.2f}{suff}" if isinstance(x, float) else (str(x) if x is not None else "-")


def report(turns, meta):
    m = metrics(turns)
    print(f"\n===== {meta['platform']} =====")
    print(f"Call: {meta.get('call_id') or '-'}   agent_version: {meta.get('agent_version') or '-'}")
    print(f"Duration: {fmt(meta['duration_s'],' s')}   Turns: {m['n_turns']}")

    print(f"[1] Response latency p50/p90:  {fmt(m['lat_p50'],' s')} / {fmt(m['lat_p90'],' s')}  "
          f"(samples: {m['n_lat']}, spread +/-{fmt(m['lat_jitter'],' s')}, max {fmt(m['lat_max'],' s')})")
    if meta["platform_lat_p50"] is not None:
        print(f"      platform's own:         {fmt(meta['platform_lat_p50']/1000,' s')} / "
              f"{fmt(meta['platform_lat_p90']/1000,' s')}")
    bd = meta.get("platform_lat_breakdown")
    if bd and any(v is not None for v in bd.values()):
        parts = " / ".join(f"{k} {fmt(v/1000,' s')}" for k, v in bd.items() if v is not None)
        print(f"      platform breakdown p50: {parts}")

    print(f"[2] Talk time:                agent {fmt(m['agent_talk'],' s')} / "
          f"client {fmt(m['client_talk'],' s')}  (ratio {fmt(m['talk_ratio'])})")

    print(f"[3] Overlaps: backchannels {len(m['backchannels'])}, "
          f"barge-ins {len(m['barge_ins'])}, ignored {len(m['ignored'])}")
    pi = meta.get("platform_interruptions")
    if pi and any(v is not None for v in pi.values()):
        print(f"      platform's own count: client-over-agent {pi['by_client']}x, "
              f"agent-over-client {pi['by_agent']}x (unfiltered, ours excludes backchannels)")
    for sec, ov, yld, txt, bad in m["barge_ins"]:
        flag = "  <- agent barrels through" if bad else ""
        print(f"      barge-in at {sec} s (overlap {ov} s, agent went silent after {yld} s): \"{txt}\"{flag}")
    for sec, ov, txt in m["ignored"]:
        print(f"      ignored: client talked over {ov} s, agent didn't yield at {sec} s: \"{txt}\"")
    for sec, txt in m["backchannels"]:
        print(f"      (backchannel at {sec} s: \"{txt}\")")
    print(f"[3b] Agent interrupts client:  {len(m['agent_interrupts'])}")
    for sec, ov, txt, cut in m["agent_interrupts"]:
        tag = "client cut off" if cut else "client kept talking"
        print(f"      at {sec} s (overlap {ov} s, {tag}): \"{txt}\"")

    print(f"[4] Agent speech rate:        {fmt(m['wpm'],' wpm')}")
    print(f"[5] Max agent monologue:      {fmt(m['max_monologue'],' s')}  "
          f"(over {MONOLOGUE_LONG_S:.0f} s: {m['long_monologues']})")
    print(f"[6] Agent filler words:       {fmt(m['filler_per_min'],' /min')}  "
          f"(total {m['fillers']})")
    print(f"[7] Agent question ratio:     {fmt(m['q_ratio'])}")
    print(f"[8] Dead air (pauses >{DEAD_AIR_S:.0f} s): {len(m['dead_air'])}")
    for sec, gap in m["dead_air"]:
        bad = "  <- critical" if gap > DEAD_AIR_BAD_S else ""
        print(f"      pause {gap} s at {sec} s{bad}")
    if m["has_agent_words"]:
        print(f"[9] TTS stalls (gaps >{STALL_S} s in agent speech): {len(m['stalls'])}  {m['stalls']}")
        print(f"[9b] Silence ratio inside agent turns: {fmt((m['silence_ratio'] or 0)*100,' %')}")
    else:
        print(f"[9] TTS stalls: no per-word timestamps for agent (platform didn't provide)")

    print(f"[10] Outcome (platform):      success={fmt(meta['success'])}, "
          f"ended={fmt(meta['ended'])}, sentiment={fmt(meta['sentiment'])}")


def pick_adapter(filename):
    """Switch by platform name in the filename (substring, case-insensitive):
    'retell' -> adapt_retell, 'vapi' -> adapt_vapi, otherwise None."""
    name = filename.lower()
    if "retell" in name:
        return adapt_retell
    if "vapi" in name:
        return adapt_vapi
    return None


def main():
    for path in sorted(SAMPLES.glob("*.json")):
        adapter = pick_adapter(path.name)
        if adapter is None:
            print(f"(skip) {path.name}: filename has no 'retell'/'vapi'")
            continue
        turns, meta = adapter(load(path.name))
        report(turns, meta)


if __name__ == "__main__":
    main()
