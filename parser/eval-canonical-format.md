# Canonical conversation format & adapters — v1 scope

> Any source (platform / own pipeline / audio / text) is normalized by an adapter to **one format**. All metric calculators read only this format. Missing inputs are flagged; dependent metrics return `n/a` instead of crashing.
> Platform field names are from memory — verify against current docs before implementing.

## 1. Canonical format

```jsonc
Call {
  "call_id": "string",
  "agent_version": "string",      // aggregation tag
  "prompt_hash": "string",        // instruction-version tag
  "started_at": "iso-datetime", "ended_at": "iso-datetime",
  "audio": {
    "available": true, "channels": "stereo | mono | none",
    "agent_channel_url": "string|null", "client_channel_url": "string|null",  // stereo
    "mixed_url": "string|null", "sample_rate": 8000                            // mono
  },
  "turns": [ Turn ], "events": [ Event ], "outcome": Outcome,
  "knowledge_base_ref": "string|null",  // §4
  "script_ref": "string|null",          // §5
  "source": { "platform": "vapi|retell|bland|raw|custom", "adapter_version": "string", "raw_ref": "string" },
  "capabilities": Capabilities          // §3
}

Turn {
  "turn_id": "string", "speaker": "agent | client",
  "start": 12.34, "end": 15.80,         // sec from call start; null if text-only
  "text": "string",
  "words": [ { "text": "string", "start": 12.34, "end": 12.55, "confidence": 0.97 } ],  // if per-word ts
  "asr_confidence": 0.94,
  "is_backchannel": false               // "uh-huh" — computed, so it isn't a barge-in
}

Event {   // point-in-time timeline events
  "type": "speech_start|speech_stop|asr_final|llm_first_token|tts_first_byte|tts_start|tts_stop|barge_in|dtmf|transfer|hangup",
  "ts": 12.34, "speaker": "agent|client|null", "meta": {}
}

Outcome {
  "goal_achieved": true,                // null if no data
  "disposition": "booked|qualified|transferred|sold|no|unknown",
  "ended_reason": "completed|client_hangup|agent_error|transfer|no_answer",
  "ended_by": "agent|client|system|null", "crm_fields": {}
}

Capabilities {   // filled by adapter; drives graceful degradation
  "has_audio": true, "channels": "stereo|mono|none", "has_word_timestamps": true,
  "has_internal_events": true,          // asr_final / llm_first_token / tts_first_byte
  "has_transcript": true, "has_kb": false, "has_script": true, "has_outcome": true
}
```

Timing events (`asr_final`, `llm_first_token`, `tts_first_byte`, `tts_stop`) come **only from logs/platform**, not audio — hence the separate `has_internal_events` flag.

## 2. Adapters (top-3 + universal fallback)

- **A. Retell** (richest, build first): `transcript_object` (+ per-word ts) → turns/words; `latency` (e2e/llm/tts/asr, p50–p99) → events; `disconnection_reason`/`call_analysis` → outcome. Covers §1–2, 3–6 almost fully.
- **B. Vapi**: `messages[]` → turns; `stereoRecordingUrl` → stereo; `artifact.performanceMetrics.turnLatencies` → events; `analysis`/`endedReason` → outcome. Per-word ts in `metadata.wordLevelConfidence`.
- **C. Bland**: `transcripts` (+ confidence) → turns; `recording_url` → audio; `disposition_tag`/`answered_by` → outcome. Poorer latency → compute timing from audio (VAD), often mono.
- **D. Raw/custom** (LiveKit, Pipecat, Twilio, in-house): audio in → own ASR (Whisper/Groq) → turns/words; mono → speaker separation; always → VAD (speech_start/stop, pauses, interruptions); their event log → map directly (`has_internal_events=true`).

## 3. Matrix: input → computable metrics

| Metric | Required capability |
|---|---|
| Latency p50/p90/p95, jitter | `has_internal_events` **or** audio (coarser) |
| Latency breakdown by stage | only `has_internal_events` |
| Yield on interruption, stalls, dead air | `has_audio` (+VAD) |
| Interruptions, monologue, talk ratio | `has_audio` + `channels` (stereo exact, mono approx) |
| Speech rate | `has_word_timestamps` **or** text + turn duration |
| Fillers, question ratio | `has_transcript` |
| Understanding, gist, re-asks (§3) | `has_transcript` → LLM |
| Hallucinations, grounding (§4) | `has_transcript` + `has_kb` |
| Script & policies (§5) | `has_transcript` (+`has_script`) |
| Outcome, agent drops (§6) | `has_outcome` |
| Speech quality (§7) | `has_audio` |

Each calculator checks its flags first; missing → `n/a` + reason.

## 4. MVP scope
Canonical format above · adapters Retell + Vapi + raw-audio (Bland fourth on demand) · calculators for §1–2 (code) and §3–5 (LLM judge) · flag matrix · `agent_version`/`prompt_hash` tags on every call. Outcome (§6) initially from the platform (`ended_reason`/`disposition`); CRM later.

## Open question — policy for missing timing data (pending decision)
When a source system gives no word timestamps / no internal events / mono-only audio,
timing metrics (latency breakdown, exact interruptions, TTS stalls) can't be computed and
must NOT go to the LLM. Undecided which default to take:
(a) leave `n/a` with a reason (current behavior); (b) build the raw-audio VAD fallback
(adapter D) to approximate from audio; (c) require stereo + word timestamps at integration
time. See also the degradation axes in `llm-only-metrics.md`.
