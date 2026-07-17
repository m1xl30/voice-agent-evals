"""
Unit tests for eval_mvp: metric calculators on SYNTHETIC dialogs where the
ground truth is known by construction (same principle as eval-test-plan.md:
the scenario IS the ground truth).

Run:  py -3 -m unittest discover -s parser/tests -v
      (or from parser/:  py -3 -m unittest discover -s tests -v)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import eval_mvp as E


def turn(speaker, start, end, text, words=None):
    return {"speaker": speaker, "start": start, "end": end, "text": text,
            "nwords": len(text.split()), "words": words or []}


# ---------------------------------------------------------------- helpers

class TestPct(unittest.TestCase):
    def test_empty(self):
        self.assertIsNone(E.pct([], 50))

    def test_single(self):
        self.assertEqual(E.pct([5.0], 90), 5.0)

    def test_median_interpolation(self):
        self.assertAlmostEqual(E.pct([1, 2, 3, 4], 50), 2.5)

    def test_p90(self):
        self.assertAlmostEqual(E.pct([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 90), 9.1)

    def test_unsorted_input(self):
        self.assertAlmostEqual(E.pct([4, 1, 3, 2], 50), 2.5)


class TestIsBackchannel(unittest.TestCase):
    def test_single_ack_word(self):
        self.assertTrue(E.is_backchannel("Yeah", 0.5))

    def test_multiple_ack_words(self):
        self.assertTrue(E.is_backchannel("Yeah, yeah. Okay.", 1.0))

    def test_real_words(self):
        self.assertFalse(E.is_backchannel("And how many options", 1.0))

    def test_too_long_duration(self):
        # even pure ack words are not a backchannel if they take too long
        self.assertFalse(E.is_backchannel("yeah", E.BACKCHANNEL_MAX_DUR_S + 0.1))

    def test_empty_text(self):
        self.assertTrue(E.is_backchannel("", 0.3))

    def test_more_ack_words(self):
        # the word list is bilingual (see eval_mvp.BACKCHANNEL_WORDS)
        self.assertTrue(E.is_backchannel("Yep. Mhm.", 0.8))


class TestCountFillers(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(E.count_fillers("Um uh basically look"), 3)

    def test_clean(self):
        self.assertEqual(E.count_fillers("What budget are you considering?"), 0)


# ---------------------------------------------------------------- merging

class TestMergeSameSpeaker(unittest.TestCase):
    def test_merges_asr_fragments(self):
        ts = E.merge_same_speaker([
            turn("client", 10.0, 10.5, "What"),
            turn("client", 10.8, 12.0, "apartments are available now?"),
        ])  # gap 0.3 <= MERGE_GAP_S
        self.assertEqual(len(ts), 1)
        self.assertEqual(ts[0]["text"], "What apartments are available now?")
        self.assertEqual(ts[0]["nwords"], 5)
        self.assertEqual(ts[0]["end"], 12.0)

    def test_keeps_separate_when_gap_large(self):
        ts = E.merge_same_speaker([
            turn("client", 10.0, 10.5, "What"),
            turn("client", 11.0, 12.0, "else?"),
        ])  # gap 0.5 > MERGE_GAP_S
        self.assertEqual(len(ts), 2)

    def test_never_merges_different_speakers(self):
        ts = E.merge_same_speaker([
            turn("agent", 10.0, 10.5, "Hello"),
            turn("client", 10.6, 12.0, "Hi"),
        ])
        self.assertEqual(len(ts), 2)

    def test_sorts_by_start(self):
        ts = E.merge_same_speaker([
            turn("client", 20.0, 21.0, "second"),
            turn("agent", 0.0, 1.0, "first"),
        ])
        self.assertEqual(ts[0]["speaker"], "agent")

    def test_drops_turns_without_timestamps(self):
        ts = E.merge_same_speaker([
            turn("agent", None, None, "text only"),
            turn("client", 1.0, 2.0, "timed"),
        ])
        self.assertEqual(len(ts), 1)

    def test_merges_word_timestamps(self):
        a = turn("agent", 0.0, 1.0, "one", words=[(0.0, 1.0)])
        b = turn("agent", 1.2, 2.0, "two", words=[(1.2, 2.0)])
        ts = E.merge_same_speaker([a, b])
        self.assertEqual(ts[0]["words"], [(0.0, 1.0), (1.2, 2.0)])


# ---------------------------------------------------------------- overlaps

class TestAnalyzeOverlaps(unittest.TestCase):
    """Ground truth by construction: agent holds the floor 10..20 s."""

    AGENT = ("agent", 10.0, 20.0, "We have several great options in the city center right now")

    def overlaps(self, *clients):
        ts = [turn(*self.AGENT)] + [turn(*c) for c in clients]
        ts = sorted(ts, key=lambda t: t["start"])
        return E.analyze_overlaps(ts)

    def test_backchannel(self):
        back, barge, ignored = self.overlaps(("client", 12.0, 12.6, "Yeah"))
        self.assertEqual((len(back), len(barge), len(ignored)), (1, 0, 0))

    def test_barge_in_agent_yields_fast(self):
        # client takes the floor at 19.0, agent stops at 20.0 -> yield 1.0 s... use
        # a shorter agent turn to test a FAST yield (< YIELD_BAD_S)
        ts = [turn("agent", 10.0, 15.3, "Look at the options we have right now"),
              turn("client", 15.0, 21.0, "And how many options do you even have total")]
        back, barge, ignored = E.analyze_overlaps(ts)
        self.assertEqual(len(barge), 1)
        _, overlap, yield_s, _, bad = barge[0]
        self.assertAlmostEqual(overlap, 0.3)
        self.assertAlmostEqual(yield_s, 0.3)
        self.assertFalse(bad)  # yielded fast -> not "barreling through"

    def test_barge_in_agent_barrels_through(self):
        back, barge, ignored = self.overlaps(
            ("client", 15.0, 21.0, "And how much is an apartment downtown"))
        self.assertEqual(len(barge), 1)
        _, overlap, yield_s, _, bad = barge[0]
        self.assertAlmostEqual(overlap, 5.0)
        self.assertAlmostEqual(yield_s, 5.0)
        self.assertTrue(bad)  # kept talking 5 s > YIELD_BAD_S

    def test_ignored_interruption(self):
        # client speaks substantively over the agent but agent finishes anyway
        back, barge, ignored = self.overlaps(
            ("client", 12.0, 14.0, "Wait I really need to understand the price"))
        self.assertEqual((len(back), len(barge), len(ignored)), (0, 0, 1))

    def test_short_false_start_dropped(self):
        # 1 non-ack word, short: not backchannel, not substantive -> dropped
        back, barge, ignored = self.overlaps(("client", 12.0, 12.5, "Or"))
        self.assertEqual((len(back), len(barge), len(ignored)), (0, 0, 0))

    def test_tiny_overlap_not_counted(self):
        # overlap 0.1 < INTERRUPT_MIN_OVERLAP_S -> normal turn-taking, not a barge-in
        back, barge, ignored = self.overlaps(
            ("client", 19.9, 25.0, "Okay let's book a viewing for Saturday"))
        self.assertEqual((len(back), len(barge), len(ignored)), (0, 0, 0))

    def test_no_agent_on_floor(self):
        ts = [turn("client", 30.0, 35.0, "Hello can you even hear me at all")]
        self.assertEqual(E.analyze_overlaps(ts), ([], [], []))


class TestAgentInterruptions(unittest.TestCase):
    """Mirror detector: agent talking over a still-speaking client.
    Ground truth by construction: client holds the floor 10..20 s."""

    CLIENT = ("client", 10.0, 20.0, "It's important that I explain my whole situation in order first")

    def interrupts(self, *agents):
        ts = sorted([turn(*self.CLIENT)] + [turn(*a) for a in agents],
                    key=lambda t: t["start"])
        return E.analyze_agent_interruptions(ts)

    def test_agent_talks_client_down(self):
        # agent starts at 15, client stops at 20, agent goes on till 24 -> cut off
        out = self.interrupts(("agent", 15.0, 24.0, "I understand, but let me tell you about the options"))
        self.assertEqual(len(out), 1)
        _, overlap, _, cut_off = out[0]
        self.assertAlmostEqual(overlap, 5.0)
        self.assertTrue(cut_off)

    def test_client_keeps_talking(self):
        # agent interjects 12..14 inside the client's turn -> client kept the floor
        out = self.interrupts(("agent", 12.0, 14.0, "Let me answer that right away"))
        self.assertEqual(len(out), 1)
        self.assertFalse(out[0][3])

    def test_agent_backchannel_not_counted(self):
        out = self.interrupts(("agent", 12.0, 12.6, "Mhm"))
        self.assertEqual(out, [])

    def test_tiny_overlap_not_counted(self):
        # overlap 0.1 < INTERRUPT_MIN_OVERLAP_S -> normal turn-taking
        out = self.interrupts(("agent", 19.9, 25.0, "Great, then I suggest Saturday"))
        self.assertEqual(out, [])

    def test_no_client_on_floor(self):
        ts = [turn("agent", 30.0, 35.0, "Let's continue with budget and area")]
        self.assertEqual(E.analyze_agent_interruptions(ts), [])


# ------------------------------------------------------- metrics end-to-end

class TestMetricsCleanCall(unittest.TestCase):
    """Scripted 'good' call: 4 Q-A exchanges, no overlaps, no dead air.
    Every expected number below is derivable by hand from the timestamps."""

    def setUp(self):
        self.m = E.metrics([
            turn("agent", 0.0, 4.0, "Hello, Anna from New Address agency, got time?"),
            turn("client", 4.8, 5.6, "Yes, sure."),
            turn("agent", 6.4, 10.0, "Buy or rent, which one?"),
            turn("client", 10.9, 12.0, "Buying, a two-bed downtown."),
            turn("agent", 13.0, 16.0, "What's your budget?"),
            turn("client", 16.8, 18.0, "Up to twelve million."),
            turn("agent", 18.8, 22.0, "Great, shall I book you for Saturday?"),
            turn("client", 22.6, 23.4, "Yes, let's."),
        ])

    def test_latency(self):
        # client->agent gaps: 6.4-5.6=0.8, 13.0-12.0=1.0, 18.8-18.0=0.8
        self.assertEqual(self.m["n_lat"], 3)
        self.assertAlmostEqual(self.m["lat_p50"], 0.8, places=5)
        self.assertAlmostEqual(self.m["lat_max"], 1.0, places=5)

    def test_no_dead_air_no_overlaps(self):
        self.assertEqual(self.m["dead_air"], [])
        self.assertEqual(self.m["barge_ins"], [])
        self.assertEqual(self.m["ignored"], [])
        self.assertEqual(self.m["backchannels"], [])

    def test_talk_time(self):
        self.assertAlmostEqual(self.m["agent_talk"], 13.8, places=5)
        self.assertAlmostEqual(self.m["client_talk"], 3.9, places=5)

    def test_wpm(self):
        # 23 agent words / 13.8 s = 100 wpm exactly
        self.assertAlmostEqual(self.m["wpm"], 100.0, places=5)

    def test_question_ratio_all_questions(self):
        self.assertAlmostEqual(self.m["q_ratio"], 1.0)

    def test_monologue(self):
        self.assertAlmostEqual(self.m["max_monologue"], 4.0)
        self.assertEqual(self.m["long_monologues"], 0)

    def test_no_fillers(self):
        self.assertEqual(self.m["fillers"], 0)

    def test_no_word_timestamps_flag(self):
        self.assertFalse(self.m["has_agent_words"])
        self.assertIsNone(self.m["silence_ratio"])


class TestMetricsProblemCall(unittest.TestCase):
    """Scripted 'bad' call: barge-in ignored + barreled through, dead air,
    fillers, zero questions, a TTS stall inside the first agent turn."""

    def setUp(self):
        a1_words = [(0.0, 2.0), (2.2, 4.0), (5.5, 7.0), (7.2, 10.0)]  # gap 1.5 = stall
        self.m = E.metrics([
            turn("agent", 0.0, 10.0,
                 "Um, basically, we've got some great options in the city center and beyond",
                 words=a1_words),
            turn("client", 3.0, 3.5, "Yeah"),
            turn("client", 8.0, 10.4, "And how much is an apartment downtown"),
            turn("agent", 13.5, 20.0, "The price depends on the district and the floor area"),
            turn("client", 15.0, 16.5, "Wait I really need to understand the price"),
            turn("client", 21.0, 22.0, "Okay"),
        ])

    def test_overlap_classification(self):
        self.assertEqual(len(self.m["backchannels"]), 1)   # "Yeah"
        self.assertEqual(len(self.m["barge_ins"]), 1)      # price question at 8.0
        self.assertEqual(len(self.m["ignored"]), 1)        # "Wait..." at 15.0
        _, overlap, yield_s, _, bad = self.m["barge_ins"][0]
        self.assertTrue(bad)                               # yielded after 2.0 s

    def test_dead_air(self):
        # gaps: 3.5->8.0 (4.5 s, agent silent after backchannel), 10.4->13.5 (3.1 s),
        # 16.5->21.0 (4.5 s)
        self.assertEqual(len(self.m["dead_air"]), 3)
        gaps = [g for _, g in self.m["dead_air"]]
        self.assertAlmostEqual(gaps[0], 4.5, places=2)
        self.assertAlmostEqual(gaps[1], 3.1, places=2)
        self.assertAlmostEqual(gaps[2], 4.5, places=2)

    def test_latency_includes_the_slow_answer(self):
        self.assertEqual(self.m["n_lat"], 1)
        self.assertAlmostEqual(self.m["lat_p50"], 3.1, places=2)

    def test_stalls_and_silence_ratio(self):
        self.assertEqual(len(self.m["stalls"]), 1)
        self.assertAlmostEqual(self.m["stalls"][0], 1.5, places=2)
        self.assertAlmostEqual(self.m["silence_ratio"], 0.19, places=3)
        self.assertTrue(self.m["has_agent_words"])

    def test_fillers(self):
        self.assertEqual(self.m["fillers"], 2)             # "um", "basically"

    def test_zero_questions(self):
        self.assertAlmostEqual(self.m["q_ratio"], 0.0)


class TestMetricsDegradation(unittest.TestCase):
    def test_empty_input_does_not_crash(self):
        m = E.metrics([])
        self.assertEqual(m["n_turns"], 0)
        self.assertIsNone(m["lat_p50"])
        self.assertIsNone(m["wpm"])
        self.assertIsNone(m["q_ratio"])
        self.assertEqual(m["dead_air"], [])

    def test_text_only_turns_do_not_crash(self):
        m = E.metrics([turn("agent", None, None, "text only, no timestamps")])
        self.assertEqual(m["n_turns"], 0)


# ---------------------------------------------------------------- adapters

class TestPickAdapter(unittest.TestCase):
    def test_retell(self):
        self.assertIs(E.pick_adapter("call_retell.json"), E.adapt_retell)

    def test_vapi_case_insensitive(self):
        self.assertIs(E.pick_adapter("CALL_VAPI1.json"), E.adapt_vapi)

    def test_unknown(self):
        self.assertIsNone(E.pick_adapter("call_bland.json"))


if __name__ == "__main__":
    unittest.main()
