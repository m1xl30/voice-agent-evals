"""
Tests for the LLM judge core WITHOUT a server: a fake transport returns canned
JSON, so the whole loop (serialize -> schema -> parse -> retry -> cache) is
validated offline. Swap in a real endpoint later via env vars; this stays green.

Run:  py -3 -m unittest discover -s parser/tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import eval_mvp as E
import llm_serialize as LS
import verdict as V
import judge as J


def turn(speaker, start, end, text, words=None):
    return {"speaker": speaker, "start": start, "end": end, "text": text,
            "nwords": len(text.split()), "words": words or []}


def fake(reply):
    """A transport that ignores the request and returns a fixed reply
    (str = raw model text, Exception = simulate a failure)."""
    def _t(messages, schema):
        if isinstance(reply, Exception):
            raise reply
        return reply
    return _t


def sequence(*replies):
    """Transport that returns replies[0], replies[1], ... on successive calls -
    to test the retry path."""
    it = iter(replies)
    def _t(messages, schema):
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r
    return _t


GOOD = json.dumps({
    "task": "objection",
    "checks": [{
        "name": "objection_1_price", "verdict": "pass", "score": 4,
        "evidence_turns": ["T09", "T10"], "quote": "a bit pricey, I'm still thinking",
        "reason": "agent gave one argument and moved to booking",
    }],
})


# ---------------------------------------------------------- serialize

class TestSerialize(unittest.TestCase):
    def setUp(self):
        self.turns = [
            turn("agent", 0.0, 3.0, "Hello, is now a good time to talk?"),
            turn("client", 3.5, 4.2, "Yes."),
            turn("agent", 4.8, 7.0, "Buy or rent?"),
        ]

    def test_numbered_timestamped_lines(self):
        text, index = LS.serialize_turns(self.turns)
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith("T01 [0.0-3.0] agent:"))
        self.assertTrue(lines[1].startswith("T02 [3.5-4.2] client:"))
        self.assertEqual(len(index), 3)
        self.assertEqual(index["T01"]["text"], "Hello, is now a good time to talk?")
        self.assertEqual(index["T01"]["speaker"], "agent")

    def test_annotation_inline(self):
        text, _ = LS.serialize_turns(self.turns, {"T02": "barge-in"})
        self.assertIn("client: Yes.  (barge-in)", text)

    def test_index_ids_are_stable_anchors(self):
        _, index = LS.serialize_turns(self.turns)
        self.assertEqual(sorted(index), ["T01", "T02", "T03"])


# ---------------------------------------------------------- verdict schema/parse

class TestVerdict(unittest.TestCase):
    def test_schema_shape(self):
        s = V.verdict_schema()
        self.assertEqual(s["type"], "object")
        self.assertIn("checks", s["properties"])
        item = s["properties"]["checks"]["items"]["properties"]
        self.assertEqual(item["score"]["maximum"], 5)
        self.assertEqual(set(item["verdict"]["enum"]), set(V.VERDICTS))

    def test_parse_good(self):
        v = V.parse_verdict(GOOD)
        self.assertEqual(v.task, "objection")
        self.assertEqual(v.checks[0].verdict, "pass")
        self.assertEqual(v.checks[0].score, 4)
        self.assertEqual(v.checks[0].evidence_turns, ["T09", "T10"])

    def test_drops_hallucinated_turn_ids(self):
        v = V.parse_verdict(GOOD, valid_turn_ids={"T09"})  # T10 not valid
        self.assertEqual(v.checks[0].evidence_turns, ["T09"])

    def test_bad_score_raises(self):
        bad = json.dumps({"task": "t", "checks": [
            {"name": "x", "verdict": "pass", "score": 9, "reason": "r"}]})
        with self.assertRaises(ValueError):
            V.parse_verdict(bad)

    def test_bad_verdict_raises(self):
        bad = json.dumps({"task": "t", "checks": [
            {"name": "x", "verdict": "great", "score": 3, "reason": "r"}]})
        with self.assertRaises(ValueError):
            V.parse_verdict(bad)

    def test_missing_checks_raises(self):
        with self.assertRaises(ValueError):
            V.parse_verdict(json.dumps({"task": "t"}))


def strict_violations(schema, path="$"):
    """Strict-mode rules (OpenAI structured outputs / vLLM guided_json): every object
    lists ALL properties in required, additionalProperties false, no open {} schemas."""
    out = []
    if isinstance(schema, dict):
        if schema == {}:
            out.append(f"{path}: empty schema")
        if schema.get("type") == "object" and "properties" in schema:
            props, req = set(schema["properties"]), set(schema.get("required", []))
            if props - req:
                out.append(f"{path}: not required: {sorted(props - req)}")
            if schema.get("additionalProperties") is not False:
                out.append(f"{path}: additionalProperties not false")
        for k, v in schema.items():
            vs = v if isinstance(v, list) else [v]
            for i, x in enumerate(vs):
                if isinstance(x, dict):
                    out += strict_violations(x, f"{path}.{k}[{i}]")
    return out


class TestSchemasStrictCompatible(unittest.TestCase):
    """Regression for the second audit: both LLM schemas must compile under
    OpenAI-strict and vLLM guided_json grammar backends."""

    def test_verdict_schema_strict(self):
        self.assertEqual(strict_violations(V.verdict_schema()), [])

    def test_profile_schema_strict(self):
        self.assertEqual(strict_violations(V.profile_schema()), [])


class TestBuildBody(unittest.TestCase):
    def test_json_schema_mode(self):
        body = J.build_body([{"role": "user", "content": "x"}], {"type": "object"},
                            "m", "json_schema")
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        self.assertNotIn("guided_json", body)
        self.assertEqual(body["temperature"], 0)

    def test_guided_json_mode_for_older_vllm(self):
        body = J.build_body([{"role": "user", "content": "x"}], {"type": "object"},
                            "m", "guided_json")
        self.assertEqual(body["guided_json"], {"type": "object"})
        self.assertNotIn("response_format", body)


# ---------------------------------------------------------- judge loop (no network)

class TestJudge(unittest.TestCase):
    def test_happy_path(self):
        v = J.judge("objection", "sys", "user", transport=fake(GOOD))
        self.assertEqual(v.checks[0].verdict, "pass")

    def test_retry_then_success(self):
        # first reply is malformed JSON, second is valid -> judge recovers
        v = J.judge("objection", "sys", "user",
                    transport=sequence("not json", GOOD))
        self.assertEqual(v.task, "objection")
        self.assertEqual(v.checks[0].score, 4)

    def test_two_failures_yield_na_not_crash(self):
        v = J.judge("objection", "sys", "user",
                    transport=sequence("nope", "still nope"))
        self.assertEqual(v.checks[0].verdict, "n/a")
        self.assertIn("failed after retry", v.checks[0].reason)

    def test_network_error_yields_na(self):
        v = J.judge("objection", "sys", "user",
                    transport=fake(ConnectionError("no endpoint")))
        self.assertEqual(v.checks[0].verdict, "n/a")

    def test_evidence_filtered_by_valid_ids(self):
        v = J.judge("objection", "sys", "user", transport=fake(GOOD),
                    valid_turn_ids={"T09"})
        self.assertEqual(v.checks[0].evidence_turns, ["T09"])

    def test_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            J.CACHE = Path(d)
            k = J.cache_key("call_1", "objection", "rubric-v1", "test-model")
            calls = {"n": 0}
            def counting(messages, schema):
                calls["n"] += 1
                return GOOD
            J.judge("objection", "s", "u", transport=counting, key=k)   # writes cache
            J.judge("objection", "s", "u", transport=counting, key=k)   # served from cache
            self.assertEqual(calls["n"], 1)

    def test_cache_key_is_filesystem_safe(self):
        k = J.cache_key("call_5ff", "objection", "r", "Qwen/Qwen2.5-7B-Instruct")
        self.assertNotIn("/", k)


# ---------------------------------------------------- end-to-end on a real sample (offline)

class TestEndToEndOffline(unittest.TestCase):
    """serialize a real dump -> feed a canned verdict citing real turn ids -> parse.
    No model call; proves the pieces connect."""

    def test_real_sample_serialize_and_judge(self):
        vapi = E.SAMPLES / "call_vapi1.json"
        if not vapi.exists():
            self.skipTest("sample missing")
        turns, _ = E.adapt_vapi(E.load(vapi.name))
        text, index = LS.serialize_turns(turns)
        self.assertGreater(len(index), 0)
        first = sorted(index)[0]
        reply = json.dumps({"task": "cta", "checks": [
            {"name": "cta_made", "verdict": "pass", "score": 5,
             "evidence_turns": [first, "T999"], "quote": "Saturday 15:00",
             "reason": "agent proposed a concrete viewing time"}]})
        v = J.judge("cta", "sys", text, transport=fake(reply),
                    valid_turn_ids=set(index))
        self.assertEqual(v.checks[0].verdict, "pass")
        self.assertEqual(v.checks[0].evidence_turns, [first])  # T999 dropped


if __name__ == "__main__":
    unittest.main()
