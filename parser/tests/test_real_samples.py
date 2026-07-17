"""
Regression tests on the dumps in parser/samples/ (level 1 of the test plan: is
the data there; level 2: does the result match the scripted scenario).

The shipped samples are SYNTHETIC fixtures in the real Retell/Vapi wire formats:
a scripted real-estate cold call with hand-placed events (barge-ins, an agent
interruption, a backchannel, TTS stalls, dead air) so every code detector has
something to find and the expected result is known by construction.

Numeric snapshots lock the current detector behavior so refactors
(Phase 0 typed models etc.) can't silently change the metrics.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import eval_mvp as E

RETELL = E.SAMPLES / "call_retell.json"
VAPI = E.SAMPLES / "call_vapi1.json"


@unittest.skipUnless(RETELL.exists(), "call_retell.json not present")
class TestRetellSample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.turns, cls.meta = E.adapt_retell(E.load(RETELL.name))
        cls.m = E.metrics(cls.turns)

    # --- level 1: the data we need is actually in the dump ---

    def test_identity_fields(self):
        self.assertTrue(self.meta["call_id"].startswith("call_"))
        self.assertEqual(self.meta["agent_version"], 1)

    def test_platform_latency_present(self):
        self.assertIsNotNone(self.meta["platform_lat_p50"])
        bd = self.meta["platform_lat_breakdown"]
        for stage in ("asr", "llm", "tts"):
            self.assertIsNotNone(bd[stage], f"missing {stage} p50")

    def test_capabilities(self):
        cap = self.meta["capabilities"]
        self.assertTrue(cap["has_word_timestamps"])
        self.assertTrue(cap["has_internal_events"])
        self.assertTrue(cap["has_transcript"])
        self.assertTrue(cap["has_outcome"])
        self.assertEqual(cap["channels"], "stereo")
        # spec section 3: kb/script flags present, off until a client provides them
        self.assertFalse(cap["has_kb"])
        self.assertFalse(cap["has_script"])

    def test_audio_refs(self):
        self.assertTrue(self.meta["audio"]["mixed_url"])
        self.assertTrue(self.meta["audio"]["multi_channel_url"])

    def test_speakers_and_order(self):
        self.assertTrue(all(t["speaker"] in ("agent", "client") for t in self.turns))
        self.assertGreater(len(self.turns), 0)

    # --- level 2 + regression snapshot of current behavior ---

    def test_snapshot_metrics(self):
        self.assertEqual(self.m["n_turns"], 30)
        self.assertEqual(self.m["n_lat"], 13)
        self.assertAlmostEqual(self.m["lat_p50"], 0.85, delta=0.01)
        self.assertEqual(len(self.m["barge_ins"]), 2)
        self.assertEqual(len(self.m["ignored"]), 0)
        self.assertEqual(len(self.m["backchannels"]), 1)
        self.assertEqual(len(self.m["agent_interrupts"]), 1)
        self.assertEqual(len(self.m["stalls"]), 4)
        self.assertEqual(len(self.m["dead_air"]), 2)
        self.assertAlmostEqual(self.m["wpm"], 146.7, delta=0.1)

    def test_barge_in_yield_classification(self):
        """The fixture scripts one barge-in the agent barrels through and one it
        yields to fast - the barreled flag must separate them."""
        barreled = [bad for _, _, _, _, bad in self.m["barge_ins"]]
        self.assertEqual(sorted(barreled), [False, True])

    def test_our_latency_close_to_platforms(self):
        # sanity: our transcript-based e2e p50 within 0.3 s of Retell's own
        ours = self.m["lat_p50"]
        theirs = self.meta["platform_lat_p50"] / 1000.0
        self.assertLess(abs(ours - theirs), 0.3)

    def test_outcome(self):
        self.assertEqual(self.meta["ended"], "user_hangup")
        self.assertTrue(self.meta["success"])
        self.assertFalse(self.meta["in_voicemail"])  # a human answered this call


@unittest.skipUnless(VAPI.exists(), "call_vapi1.json not present")
class TestVapiSample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.turns, cls.meta = E.adapt_vapi(E.load(VAPI.name))
        cls.m = E.metrics(cls.turns)

    # --- level 1 ---

    def test_identity_fields(self):
        self.assertTrue(self.meta["call_id"])
        self.assertTrue(self.meta["agent_id"])

    def test_platform_latency_now_wired(self):
        """Fix 1 regression: latency comes from artifact.performanceMetrics."""
        self.assertIsNotNone(self.meta["platform_lat_p50"])
        self.assertAlmostEqual(self.meta["platform_lat_p50"], 895.0, delta=1.0)
        bd = self.meta["platform_lat_breakdown"]
        for stage in ("asr", "llm", "tts", "endpointing"):
            self.assertIsNotNone(bd[stage], f"missing {stage} p50")

    def test_platform_interruption_counts(self):
        pi = self.meta["platform_interruptions"]
        self.assertEqual(pi["by_client"], 7)   # numAssistantInterrupted
        self.assertEqual(pi["by_agent"], 2)    # numUserInterrupted

    def test_capabilities(self):
        cap = self.meta["capabilities"]
        self.assertEqual(cap["channels"], "stereo")
        self.assertTrue(cap["has_internal_events"])
        self.assertTrue(cap["has_outcome"])

    def test_audio_refs(self):
        self.assertTrue(self.meta["audio"]["stereo_url"])

    # --- level 2: scripted scenario ground truth (eval-test-plan.md) ---

    def test_scripted_interruption_detected(self):
        """Step 3 of the scenario: client interrupts with 'And how many options
        do you even have?' - must be among detected barge-ins."""
        texts = [txt for _, _, _, txt, _ in self.m["barge_ins"]]
        self.assertTrue(any("how many" in t.lower() and "option" in t.lower()
                            for t in texts), f"barge-in texts: {texts}")

    def test_scripted_outcome(self):
        # scenario ends with the client agreeing and hanging up
        self.assertEqual(self.meta["ended"], "customer-ended-call")
        self.assertEqual(str(self.meta["success"]).lower(), "true")

    # --- regression snapshot ---

    def test_snapshot_metrics(self):
        self.assertEqual(self.m["n_turns"], 22)
        self.assertEqual(self.m["n_lat"], 9)
        self.assertEqual(len(self.m["barge_ins"]), 1)
        self.assertEqual(len(self.m["ignored"]), 0)
        self.assertEqual(len(self.m["agent_interrupts"]), 1)
        self.assertAlmostEqual(self.m["wpm"], 147.1, delta=0.1)


if __name__ == "__main__":
    unittest.main()
