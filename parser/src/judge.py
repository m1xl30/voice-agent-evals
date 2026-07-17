"""
LLM judge runner. Provider-agnostic: talks to any OpenAI-compatible endpoint
(LM Studio locally / Vast or RunPod vLLM / OpenRouter) over stdlib urllib - no SDK,
and no server is needed to build or unit-test it (inject a fake transport).

Env (only when actually calling a model):
  LLM_BASE_URL   e.g. http://localhost:1234/v1  or  https://api.runpod.ai/v2/<id>/openai/v1
  LLM_API_KEY    endpoint key (or a dummy for LM Studio)
  LLM_MODEL      served model id, e.g. Qwen/Qwen2.5-7B-Instruct

Failure policy: one retry with the validation error appended, then an n/a verdict -
the run never crashes on a bad model reply (same graceful degradation as code metrics).
Results are cached by (call_id, task, rubric_hash, model) so reruns are free.
"""
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verdict as V

CACHE = Path(__file__).resolve().parent.parent / "runs" / "judge_cache"


# ---------- transport (the only part that needs a server) ----------

def build_body(messages, schema, model, mode="json_schema", max_tokens=2000):
    """Request body for an OpenAI-compatible endpoint, with the schema attached in
    the dialect the server understands:
      mode="json_schema" (default) - response_format json_schema (OpenAI, LM Studio,
        recent vLLM);
      mode="guided_json" - vLLM's native extra-body param (older vLLM builds that
        don't accept response_format json_schema).
    max_tokens caps the reply: a verdict/profile fits in well under 2000 tokens,
    and without a cap a rambling model (seen with quantized gemma-3) can generate
    inside a free string field until the context fills - minutes per request."""
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens,
            "messages": messages}
    if mode == "guided_json":
        body["guided_json"] = schema
    else:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "reply", "schema": schema, "strict": True},
        }
    return body


def http_transport(messages, schema):
    """Default transport: POST to an OpenAI-compatible /chat/completions, forcing
    the reply to match `schema`. Reads env lazily so importing this module never
    requires a configured endpoint. LLM_SCHEMA_MODE switches the schema dialect
    (json_schema | guided_json, see build_body)."""
    base = os.environ["LLM_BASE_URL"].rstrip("/")
    key = os.environ.get("LLM_API_KEY", "not-needed")
    model = os.environ["LLM_MODEL"]
    mode = os.environ.get("LLM_SCHEMA_MODE", "json_schema")
    max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "2000"))
    body = json.dumps(build_body(messages, schema, model, mode, max_tokens)).encode("utf-8")
    req = urllib.request.Request(
        base + "/chat/completions", data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    timeout = float(os.environ.get("LLM_TIMEOUT", "180"))  # cold starts can be slow
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"]


# ---------- cache ----------

def cache_key(call_id, task, rubric, model):
    h = hashlib.sha1(rubric.encode("utf-8")).hexdigest()[:8]
    safe = f"{call_id}_{task}_{h}_{model}"
    return "".join(c if c.isalnum() or c in "._-" else "-" for c in safe)


def _cache_get(key):
    f = CACHE / (key + ".json")
    return f.read_text(encoding="utf-8") if f.exists() else None


def _cache_put(key, raw):
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / (key + ".json")).write_text(raw, encoding="utf-8")


# ---------- runner ----------

def judge_json(task, system, user, schema, parse, na, *, transport=None, key=None):
    """Generic runner: ask for JSON matching `schema`, validate with `parse(raw)`.
    Never raises: one retry with the validation error appended, then `na(reason)`.

    transport(messages, schema) -> str is injectable; defaults to http_transport.
    `key` (from cache_key) enables the on-disk cache.
    """
    if key:
        cached = _cache_get(key)
        if cached is not None:
            try:
                return parse(cached)
            except ValueError:
                pass  # stale/corrupt cache entry -> re-ask
    send = transport or http_transport
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    last_err = None
    for _ in range(2):
        raw = None
        try:
            raw = send(messages, schema)
            v = parse(raw)
            if key:
                _cache_put(key, raw)
            return v
        except Exception as e:  # network, JSON, or schema failure
            last_err = e
            if raw is not None:
                # model replied but the reply didn't parse: echo it back as the
                # assistant turn, then correct - keeps strict user/assistant
                # alternation (gemma/mistral templates 400 on user,user)
                messages.append({"role": "assistant", "content": raw[:2000]})
                messages.append({
                    "role": "user",
                    "content": f"Your previous reply was invalid ({e}). "
                               f"Reply with ONLY JSON matching the schema."})
            # network/HTTP error: the server never replied - retry unchanged
    return na(f"{task} failed after retry: {last_err}")


def judge(task, system, user, *, valid_turn_ids=None, check_names=None,
          transport=None, key=None):
    """Run one check-style judge task and return a Verdict (see verdict.py).
    check_names locks the schema to canonical check names (tasks.expected_checks)
    so different judge models produce alignable rows."""
    return judge_json(
        task, system, user, V.verdict_schema(check_names),
        parse=lambda raw: V.parse_verdict(raw, valid_turn_ids),
        na=lambda reason: V.na_verdict(task, reason),
        transport=transport, key=key)


def extract_profile(system, user, *, valid_turn_ids=None, transport=None, key=None):
    """Run the profile extractor and return the normalized profile dict, or None
    when extraction failed (semantic tasks that depend on it then run reduced)."""
    return judge_json(
        "extract_profile", system, user, V.profile_schema(),
        parse=lambda raw: V.parse_profile(raw, valid_turn_ids),
        na=lambda reason: None,
        transport=transport, key=key)


def judge_call(turns, meta, *, task_names=None, transport=None, script=None,
               use_cache=True):
    """Orchestrate all judge tasks for one call.

    Returns {"profile": dict|None, "verdicts": {task: Verdict}}.
    Needs no server when a fake `transport` is injected (tests) - the real
    endpoint is only touched by the default http transport.
    """
    import config as C
    import eval_mvp as E
    import llm_serialize as LS
    import tasks as T

    m = E.metrics(turns)
    ann = LS.barge_in_annotations(turns, m)
    text, index = LS.serialize_turns(turns, ann)
    ids = set(index)
    if script is None and C.get()["judge"]["use_embedded_script"]:
        # Vapi dumps embed the agent's system prompt (meta.agent_prompt) -
        # judge script_compliance against the REAL script, not the generic list
        script = meta.get("agent_prompt")
    ctx = {"transcript": text, "script": script, "barge_ins": m["barge_ins"],
           "barge_in_ids": sorted(ann), "meta": meta}
    call_id = meta.get("call_id") or "nocall"
    model = os.environ.get("LLM_MODEL", "unset")

    def k(name, system, user):
        # hash covers rubric AND payload: a changed client script or transcript
        # must invalidate the cache, not serve a stale verdict
        return cache_key(call_id, name, system + "\n" + user, model) if use_cache else None

    names = list(task_names or T.DEFAULT_TASKS)
    profile = None
    if "extract_profile" in names:
        system, user = T.build("extract_profile", ctx)
        profile = extract_profile(system, user, valid_turn_ids=ids, transport=transport,
                                  key=k("extract_profile", system, user))
        ctx["profile"] = profile
        names.remove("extract_profile")

    verdicts = {}
    for name in names:
        built = T.build(name, ctx)
        if built is None:  # required input missing -> n/a, never guessed
            verdicts[name] = V.na_verdict(name, T.skip_reason(name, ctx))
            continue
        system, user = built
        verdicts[name] = judge(name, system, user, valid_turn_ids=ids,
                               check_names=T.expected_checks(name, ctx),
                               transport=transport, key=k(name, system, user))
    return {"profile": profile, "verdicts": verdicts}
