"""
Phase-2 tests, fully offline: task rubric building, profile parsing, deterministic
rules, the judge_call orchestrator with a fake transport, and merging verdicts
into the scorecard. No LLM endpoint required.
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import eval_mvp as E
import judge as J
import rules as R
import scorecard as S
import tasks as T
import verdict as V


def turn(speaker, start, end, text, words=None):
    return {"speaker": speaker, "start": start, "end": end, "text": text,
            "nwords": len(text.split()), "words": words or []}


def make_profile(**overrides):
    """Full 13-field profile, everything empty unless overridden with values."""
    p = {f: {"value": None, "asked": False, "evidence_turns": []}
         for f in V.PROFILE_FIELDS}
    for k, v in overrides.items():
        p[k] = {"value": v, "asked": True, "evidence_turns": ["T01"]}
    return p


CTX = {
    "transcript": "T01 [0.0-3.0] agent: Hello, is now a good time to talk?\n"
                  "T02 [3.5-5.0] client: Yes, sure.",
    "script": None,
    "barge_ins": [],
    "meta": {},
}


# ---------------------------------------------------------------- tasks.build

class TestTasksBuild(unittest.TestCase):
    def test_cta_build(self):
        system, user = T.build("cta_close", CTX)
        self.assertIn("cta_made", system)
        self.assertIn("TRANSCRIPT:", user)
        self.assertIn("T01", user)

    def test_goal_return_skipped_without_barge_ins(self):
        self.assertIsNone(T.build("goal_return", CTX))
        self.assertIn("n/a", T.skip_reason("goal_return", CTX))

    def test_goal_return_built_when_barge_ins_exist(self):
        ctx = dict(CTX, barge_ins=[(46.0, 0.6, 0.6, "And how many options?", True)])
        built = T.build("goal_return", ctx)
        self.assertIsNotNone(built)
        self.assertIn("barge-in", built[0])

    def test_script_compliance_reduced_without_script(self):
        system, user = T.build("script_compliance", CTX)
        self.assertIn("generic cold-call best practice", system)
        self.assertNotIn("AGENT SCRIPT", user)

    def test_script_compliance_full_with_script(self):
        ctx = dict(CTX, script="You are Anna, New Address agency. Ask for the budget.")
        system, user = T.build("script_compliance", ctx)
        self.assertNotIn("generic cold-call best practice", system)
        self.assertIn("AGENT SCRIPT / INSTRUCTIONS:", user)
        self.assertIn("Anna", user)

    def test_profile_context_injected_for_needs(self):
        ctx = dict(CTX, profile=make_profile(rooms=2, budget=12000000))
        _, user = T.build("needs_discovery", ctx)
        self.assertIn("EXTRACTED PROFILE", user)
        self.assertIn("rooms", user)

    def test_all_default_tasks_have_rubrics(self):
        ctx = dict(CTX, barge_ins=[(1.0, 0.5, 0.5, "x", False)], script="s")
        for name in T.DEFAULT_TASKS:
            self.assertIsNotNone(T.build(name, ctx), name)


# ---------------------------------------------------------------- profile parse

class TestProfileParse(unittest.TestCase):
    def test_good_profile(self):
        raw = json.dumps(make_profile(rooms=2, budget=12000000))
        p = V.parse_profile(raw)
        self.assertEqual(p["rooms"]["value"], 2)
        self.assertTrue(p["rooms"]["asked"])
        self.assertIsNone(p["heating"]["value"])

    def test_missing_fields_normalized(self):
        p = V.parse_profile(json.dumps({"rooms": {"value": 2, "asked": True}}))
        self.assertEqual(p["rooms"]["value"], 2)
        self.assertEqual(p["budget"], {"value": None, "asked": False,
                                       "evidence_turns": []})

    def test_hallucinated_evidence_dropped(self):
        raw = json.dumps({"rooms": {"value": 2, "asked": True,
                                    "evidence_turns": ["T01", "T99"]}})
        p = V.parse_profile(raw, valid_turn_ids={"T01"})
        self.assertEqual(p["rooms"]["evidence_turns"], ["T01"])

    def test_non_object_raises(self):
        with self.assertRaises(ValueError):
            V.parse_profile(json.dumps([1, 2, 3]))


# ---------------------------------------------------------------- rules

class TestRules(unittest.TestCase):
    def test_completeness(self):
        self.assertEqual(R.completeness(make_profile(rooms=2, budget=1)), (2, 13))
        self.assertEqual(R.completeness(make_profile()), (0, 13))

    def test_gate(self):
        full = make_profile(intent="buy", rooms=2, location="downtown",
                            budget=12000000, timeline="a month")
        self.assertEqual(R.gate_missing(full), [])
        self.assertIn("budget", R.gate_missing(make_profile(intent="buy")))

    def test_funnel_skip(self):
        incomplete = make_profile(intent="buy")
        self.assertTrue(R.funnel_skip(incomplete, booking_made=True))
        self.assertFalse(R.funnel_skip(incomplete, booking_made=False))
        full = make_profile(intent="buy", rooms=2, location="c", budget=1,
                            timeline="m")
        self.assertFalse(R.funnel_skip(full, booking_made=True))

    def test_evaluate(self):
        rr = R.evaluate(make_profile(intent="buy", rooms=2), booking_made=True)
        self.assertTrue(rr["available"])
        self.assertEqual(rr["completeness"], "2/13")
        self.assertFalse(rr["gate_passed"])
        self.assertTrue(rr["funnel_skip"])
        self.assertEqual(rr["funnel_source"], "llm")

    def test_evaluate_no_profile(self):
        rr = R.evaluate(None)
        self.assertFalse(rr["available"])


# ---------------------------------------------------------------- orchestrator

def smart_transport(messages, schema):
    """Fake endpoint: answers the profile schema with a profile, the verdict
    schema with a pass verdict."""
    if "checks" in schema["properties"]:
        return json.dumps({"task": "any", "checks": [
            {"name": "cta_made", "verdict": "pass", "score": 5,
             "evidence_turns": ["T01"], "quote": "Saturday 15:00",
             "reason": "concrete next step proposed"}]})
    return json.dumps(make_profile(rooms=2, budget=12000000))


class TestJudgeCall(unittest.TestCase):
    def setUp(self):
        self.turns = [
            turn("agent", 0.0, 3.0, "Hello, is now a good time to talk?"),
            turn("client", 3.5, 5.0, "Yes, sure."),
        ]

    def test_orchestration_profile_plus_verdicts(self):
        out = J.judge_call(self.turns, {"call_id": "c1"},
                           task_names=["extract_profile", "cta_close"],
                           transport=smart_transport, use_cache=False)
        self.assertEqual(out["profile"]["rooms"]["value"], 2)
        self.assertEqual(out["verdicts"]["cta_close"].checks[0].verdict, "pass")

    def test_goal_return_becomes_na_without_events(self):
        out = J.judge_call(self.turns, {"call_id": "c1"},
                           task_names=["goal_return"],
                           transport=smart_transport, use_cache=False)
        v = out["verdicts"]["goal_return"]
        self.assertEqual(v.checks[0].verdict, "n/a")

    def test_cache_key_covers_payload_not_only_rubric(self):
        # changed client script / transcript must not serve a stale cached verdict
        a = J.cache_key("c1", "script_compliance", "sys\nscript A", "m")
        b = J.cache_key("c1", "script_compliance", "sys\nscript B", "m")
        self.assertNotEqual(a, b)

    def test_failed_extractor_gives_none_profile(self):
        def broken(messages, schema):
            return "not json"
        out = J.judge_call(self.turns, {"call_id": "c1"},
                           task_names=["extract_profile"],
                           transport=broken, use_cache=False)
        self.assertIsNone(out["profile"])


# ---------------------------------------------------------------- scorecard merge

class TestAttachJudge(unittest.TestCase):
    def test_merge_rows_sections_and_verdict(self):
        turns = [turn("agent", 0.0, 2.0, "Hello there?"),
                 turn("client", 2.5, 4.0, "Yes, I'm listening")]
        meta = {"platform": "Test", "call_id": "c1", "duration_s": 4.0,
                "ended": "completed", "success": True, "sentiment": None}
        sc = S.scorecard(turns, meta, source="unit")
        result = {"profile": make_profile(rooms=2),
                  "verdicts": {"cta_close": V.Verdict("cta_close", [
                      V.Check("cta_made", "fail", 1, "no next step proposed",
                              ["T01"], "")])}}
        rr = R.evaluate(result["profile"], booking_made=False)
        sc = S.attach_judge(sc, result, rr)

        self.assertIn("cta_close", sc["judge"])
        self.assertEqual(sc["profile"]["rooms"]["value"], 2)
        self.assertEqual(sc["rules"]["completeness"], "1/13")
        by = {r["metric"]: r for r in sc["scorecard"]}
        self.assertEqual(by["[LLM] cta_close: cta_made"]["status"], S.BAD)
        self.assertEqual(by["Gate fields"]["status"], S.WARN)
        self.assertTrue(sc["verdict"].startswith(S.BAD))  # fail pulled verdict red

    def test_no_profile_rules_row(self):
        rows = S.rules_rows(R.evaluate(None))
        self.assertEqual(rows[0]["status"], S.NA)


if __name__ == "__main__":
    unittest.main()
