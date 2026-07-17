"""
Unit tests for scorecard: threshold bands, grading, verdict, serialization.
Run:  py -3 -m unittest discover -s parser/tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import eval_mvp as E
import scorecard as S


def turn(speaker, start, end, text, words=None):
    return {"speaker": speaker, "start": start, "end": end, "text": text,
            "nwords": len(text.split()), "words": words or []}


class TestBand(unittest.TestCase):
    def test_none_is_na(self):
        self.assertEqual(S.band(None, 1, 2), S.NA)

    def test_low_is_good(self):
        self.assertEqual(S.band(0.5, 1.2, 2.0), S.GOOD)
        self.assertEqual(S.band(1.5, 1.2, 2.0), S.WARN)
        self.assertEqual(S.band(3.0, 1.2, 2.0), S.BAD)

    def test_boundaries_inclusive(self):
        self.assertEqual(S.band(1.2, 1.2, 2.0), S.GOOD)
        self.assertEqual(S.band(2.0, 1.2, 2.0), S.WARN)

    def test_reverse_high_is_good(self):
        self.assertEqual(S.band(0.5, 0.4, 0.25, reverse=True), S.GOOD)
        self.assertEqual(S.band(0.3, 0.4, 0.25, reverse=True), S.WARN)
        self.assertEqual(S.band(0.1, 0.4, 0.25, reverse=True), S.BAD)


class TestOverall(unittest.TestCase):
    @staticmethod
    def rows(*statuses):
        return [{"status": s} for s in statuses]

    def test_any_bad_is_red(self):
        self.assertTrue(S.overall(self.rows(S.GOOD, S.BAD, S.WARN)).startswith(S.BAD))

    def test_only_warn_is_yellow(self):
        self.assertTrue(S.overall(self.rows(S.GOOD, S.WARN)).startswith(S.WARN))

    def test_all_good_is_clean(self):
        self.assertTrue(S.overall(self.rows(S.GOOD, S.GOOD, S.NA)).startswith(S.GOOD))


class TestGradeProblemCall(unittest.TestCase):
    """Grades over the same scripted 'bad' call as in test_eval_mvp: we know
    which traffic lights MUST fire."""

    def setUp(self):
        a1_words = [(0.0, 2.0), (2.2, 4.0), (5.5, 7.0), (7.2, 10.0)]
        m = E.metrics([
            turn("agent", 0.0, 10.0,
                 "Um, basically, we've got some great options in the city center and beyond",
                 words=a1_words),
            turn("client", 3.0, 3.5, "Yeah"),
            turn("client", 8.0, 10.4, "And how much is an apartment downtown"),
            turn("agent", 13.5, 20.0, "The price depends on the district and the floor area"),
            turn("client", 15.0, 16.5, "Wait I really need to understand the price"),
            turn("client", 21.0, 22.0, "Okay"),
        ])
        self.by_name = {r["metric"]: r for r in S.grade(m)}

    def status(self, name):
        return self.by_name[name]["status"]

    def test_ignored_interruption_forces_red(self):
        self.assertEqual(self.status("Interruption handling"), S.BAD)

    def test_slow_latency_red(self):
        self.assertEqual(self.status("Response latency p50"), S.BAD)  # 3.1 s

    def test_talk_domination_red(self):
        self.assertEqual(self.status("Talk time (agent/client)"), S.BAD)

    def test_zero_questions_red(self):
        self.assertEqual(self.status("Agent question ratio"), S.BAD)

    def test_fillers_red(self):
        self.assertEqual(self.status("Filler words"), S.BAD)  # ~7.3/min

    def test_jitter_na_with_single_sample(self):
        self.assertEqual(self.status("Latency spread"), S.NA)

    def test_verdict_is_red(self):
        self.assertTrue(S.overall(list(self.by_name.values())).startswith(S.BAD))


class TestGradeCleanCall(unittest.TestCase):
    """Balanced dialog engineered to be GREEN on every threshold:
    latency 0.8-1.0 s, talk ratio ~1.0, wpm ~130, all turns are questions."""

    def setUp(self):
        m = E.metrics([
            turn("agent", 0.0, 3.0, "Hello, Anna from New Address agency, got time?"),
            turn("client", 3.8, 6.8, "Yes, sure. I submitted an apartment inquiry recently."),
            turn("agent", 7.6, 10.0, "Buy or rent, which one?"),
            turn("client", 10.9, 14.0, "Buying. We're looking at a two-bed downtown for the family."),
            turn("agent", 15.0, 17.5, "What's your budget?"),
            turn("client", 18.3, 21.0, "Up to twelve million, maybe a bit more."),
            turn("agent", 21.8, 24.5, "Great, shall I book you for Saturday?"),
            turn("client", 25.1, 26.6, "Yes, let's, great."),
        ])
        self.rows = S.grade(m)
        self.by_name = {r["metric"]: r for r in self.rows}

    def test_latency_green(self):
        self.assertEqual(self.by_name["Response latency p50"]["status"], S.GOOD)

    def test_interruptions_green(self):
        self.assertEqual(self.by_name["Interruption handling"]["status"], S.GOOD)

    def test_questions_green(self):
        self.assertEqual(self.by_name["Agent question ratio"]["status"], S.GOOD)

    def test_no_red_rows(self):
        self.assertEqual([r for r in self.rows if r["status"] == S.BAD], [])


class TestGradeMeta(unittest.TestCase):
    def test_breakdown_graded_green(self):
        rows = S.grade_meta({"platform_lat_breakdown": {"asr": 210, "llm": 710, "tts": 200},
                             "success": True, "ended": "completed"})
        by = {r["metric"]: r for r in rows}
        row = by["Latency breakdown (platform)"]
        self.assertEqual(row["status"], S.GOOD)
        self.assertIn("slowest stage: llm", row["note"])

    def test_breakdown_slow_stage_flagged(self):
        rows = S.grade_meta({"platform_lat_breakdown": {"llm": 2500, "tts": 200},
                             "success": True, "ended": "completed"})
        by = {r["metric"]: r for r in rows}
        self.assertEqual(by["Latency breakdown (platform)"]["status"], S.BAD)

    def test_breakdown_missing_is_na(self):
        rows = S.grade_meta({"success": True, "ended": "completed"})
        by = {r["metric"]: r for r in rows}
        self.assertEqual(by["Latency breakdown (platform)"]["status"], S.NA)

    def test_outcome_success_green(self):
        by = {r["metric"]: r for r in S.grade_meta({"success": "true",
                                                    "ended": "customer-ended-call"})}
        self.assertEqual(by["Outcome (platform)"]["status"], S.GOOD)

    def test_outcome_failure_red(self):
        by = {r["metric"]: r for r in S.grade_meta({"success": False, "ended": "completed"})}
        self.assertEqual(by["Outcome (platform)"]["status"], S.BAD)

    def test_agent_error_end_overrides_to_red(self):
        by = {r["metric"]: r for r in S.grade_meta({"success": True,
                                                    "ended": "assistant-error"})}
        self.assertEqual(by["Outcome (platform)"]["status"], S.BAD)

    def test_outcome_unknown_na(self):
        by = {r["metric"]: r for r in S.grade_meta({"success": None, "ended": None})}
        self.assertEqual(by["Outcome (platform)"]["status"], S.NA)

    def test_voicemail_downgrades_to_warn(self):
        # platform may report success=true even when only a voicemail was reached
        by = {r["metric"]: r for r in S.grade_meta({"success": True,
                                                    "ended": "voicemail",
                                                    "in_voicemail": True})}
        row = by["Outcome (platform)"]
        self.assertEqual(row["status"], S.WARN)
        self.assertIn("voicemail", row["value"])

    def test_no_voicemail_flag_keeps_status(self):
        by = {r["metric"]: r for r in S.grade_meta({"success": True,
                                                    "ended": "completed",
                                                    "in_voicemail": False})}
        self.assertEqual(by["Outcome (platform)"]["status"], S.GOOD)


class TestAgentInterruptRow(unittest.TestCase):
    def test_agent_interrupting_fires_row(self):
        m = E.metrics([
            turn("client", 10.0, 20.0, "It's important that I explain the whole situation in order"),
            turn("agent", 12.0, 22.0, "Let me tell you about our options right away"),
            turn("agent", 23.0, 30.0, "And a bit more about the other districts too"),
        ])
        by = {r["metric"]: r for r in S.grade(m)}
        self.assertEqual(by["Agent interrupts client"]["status"], S.WARN)  # exactly 1

    def test_clean_call_zero_green(self):
        m = E.metrics([turn("agent", 0.0, 2.0, "Hello there?"),
                       turn("client", 2.5, 4.0, "Yes, I'm listening")])
        by = {r["metric"]: r for r in S.grade(m)}
        self.assertEqual(by["Agent interrupts client"]["status"], S.GOOD)


class TestSerializeCall(unittest.TestCase):
    def test_non_lossy_and_meta_passthrough(self):
        turns = [
            turn("agent", 0.0, 1.0, "Hi", words=[(0.0, 0.5), (0.6, 1.0)]),
            turn("client", 1.5, 2.0, "Yes"),
        ]
        meta = {"platform": "Test", "call_id": "abc123",
                "capabilities": {"has_transcript": True}}
        call = S.serialize_call(turns, meta)
        self.assertEqual(call["meta"]["call_id"], "abc123")           # ids kept
        self.assertIn("capabilities", call["meta"])                   # flags kept
        self.assertEqual(call["turns"][0]["words"], [(0.0, 0.5), (0.6, 1.0)])  # non-lossy
        self.assertEqual(call["transcript"], "agent: Hi\nclient: Yes")
        # turn ids match llm_serialize (T01..) -> saved verdicts' evidence resolves
        self.assertEqual([t["turn_id"] for t in call["turns"]], ["T01", "T02"])

    def test_scorecard_structure(self):
        turns = [turn("agent", 0.0, 1.0, "Hi there?"),
                 turn("client", 1.5, 2.0, "Yes")]
        meta = {"platform": "Test", "call_id": "abc123", "duration_s": 2.0,
                "ended": "completed", "success": True, "sentiment": None}
        sc = S.scorecard(turns, meta, source="unit")
        for key in ("platform", "source", "generated_at", "verdict",
                    "scorecard", "outcome", "metrics_raw", "call"):
            self.assertIn(key, sc)
        # event lists stay out of metrics_raw (they live in the scorecard rows)
        for key in ("backchannels", "barge_ins", "ignored", "dead_air", "stalls"):
            self.assertNotIn(key, sc["metrics_raw"])


if __name__ == "__main__":
    unittest.main()
