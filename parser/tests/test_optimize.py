"""
Offline tests for the adjustable-config layer (config.py wired into rules/tasks),
prompt-version tracking in the adapters, and the optimizer loop (detectors ->
greedy fix search -> idempotent apply). No endpoint, no network.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

import config as C
import eval_mvp as E
import optimize as O
import rules as R
import tasks as T


def make_row(task, check, verdicts, median=None, spread=None):
    scores = [O.SCORE[v] for v in verdicts.values() if v in O.SCORE]
    if median is None and scores:
        import statistics
        median = statistics.median(scores)
    if spread is None and scores:
        spread = max(scores) - min(scores)
    return {"task": task, "check": check, "verdicts": verdicts,
            "median": median, "spread": spread,
            "disagree": bool(scores) and (max(scores) - min(scores)) >= 2}


JUDGES = ("modelA", "modelB", "modelC")


def report_with(rows_by_call):
    return {"judges": list(JUDGES), "calls": rows_by_call}


class TestConfig(unittest.TestCase):
    def test_defaults_without_file(self):
        cfg = C.get(path=Path(tempfile.gettempdir()) / "no_such_config.json")
        self.assertEqual(cfg["funnel"]["gate_fields"],
                         C.DEFAULTS["funnel"]["gate_fields"])

    def test_file_overrides_deep_merge(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            p.write_text(json.dumps(
                {"funnel": {"gate_fields": ["intent", "budget"]}}),
                encoding="utf-8")
            cfg = C.get(path=p)
            self.assertEqual(cfg["funnel"]["gate_fields"], ["intent", "budget"])
            # untouched keys keep defaults
            self.assertEqual(cfg["funnel"]["required_fields"],
                             C.DEFAULTS["funnel"]["required_fields"])
            self.assertTrue(cfg["judge"]["use_embedded_script"])

    def test_rules_use_explicit_fields_param(self):
        profile = {"intent": {"value": "buy"}, "budget": {"value": 5}}
        # with a narrowed gate the profile passes; with the default it doesn't
        self.assertEqual(R.gate_missing(profile, fields=("intent", "budget")), [])
        self.assertTrue(R.gate_missing(profile))
        self.assertTrue(R.funnel_skip(profile, True))
        self.assertFalse(R.funnel_skip(profile, True, fields=("intent", "budget")))

    def test_completeness_denominator_follows_fields(self):
        profile = {"intent": {"value": "buy"}}
        self.assertEqual(R.completeness(profile, fields=("intent", "budget")),
                         (1, 2))


class TestRubricExtras(unittest.TestCase):
    def tearDown(self):
        C.reload()

    def test_extras_appended_to_system(self):
        C._cache = json.loads(json.dumps(C.DEFAULTS))
        C._cache["judge"]["rubric_extras"] = {"objection": "EXTRA-RUBRIC-MARK"}
        C._cache["judge"]["common_preamble_extra"] = "EXTRA-COMMON-MARK"
        system, _ = T.build("objection", {"transcript": "T01 agent: hi"})
        self.assertIn("EXTRA-RUBRIC-MARK", system)
        self.assertIn("EXTRA-COMMON-MARK", system)
        # another task gets the common extra but not the objection extra
        system2, _ = T.build("cta_close", {"transcript": "T01 agent: hi"})
        self.assertIn("EXTRA-COMMON-MARK", system2)
        self.assertNotIn("EXTRA-RUBRIC-MARK", system2)

    def test_no_extras_no_change(self):
        C._cache = json.loads(json.dumps(C.DEFAULTS))
        system, _ = T.build("objection", {"transcript": "T01 agent: hi"})
        self.assertNotIn("EXTRA", system)


class TestPromptTracking(unittest.TestCase):
    def test_fingerprint_stable_and_short(self):
        h = E.prompt_fingerprint("You are Anna")
        self.assertEqual(h, E.prompt_fingerprint("You are Anna"))
        self.assertEqual(len(h), 12)
        self.assertIsNone(E.prompt_fingerprint(None))
        self.assertIsNone(E.prompt_fingerprint(""))

    def test_vapi_meta_carries_prompt_version(self):
        d = {"id": "c1", "assistantId": "a1",
             "messages": [{"role": "system", "message": "PROMPT TEXT"},
                          {"role": "bot", "message": "hi",
                           "secondsFromStart": 0.0, "duration": 1000}]}
        _, meta = E.adapt_vapi(d)
        self.assertEqual(meta["agent_prompt"], "PROMPT TEXT")
        self.assertEqual(meta["prompt_hash"],
                         E.prompt_fingerprint("PROMPT TEXT"))
        self.assertEqual(meta["prompt_version"], meta["prompt_hash"])
        self.assertTrue(meta["capabilities"]["has_script"])

    def test_retell_meta_uses_agent_version(self):
        d = {"call_id": "call_x", "agent_id": "a", "agent_version": 7,
             "transcript_object": []}
        _, meta = E.adapt_retell(d)
        self.assertIsNone(meta["agent_prompt"])
        self.assertIsNone(meta["prompt_hash"])
        self.assertEqual(meta["prompt_version"], "v7")


class TestDetectors(unittest.TestCase):
    def test_agent_issue_from_low_median(self):
        rep = report_with({"c1": [make_row(
            "cta_close", "cta_made",
            {"modelA": "partial", "modelB": "partial", "modelC": "partial"})]})
        issues = O.detect_agent_issues(rep)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["con"], "AGENT-1")
        self.assertTrue(issues[0]["unanimous"])

    def test_pass_rows_are_not_issues(self):
        rep = report_with({"c1": [make_row(
            "cta_close", "cta_made",
            {"modelA": "pass", "modelB": "pass", "modelC": "pass"})]})
        self.assertEqual(O.detect_agent_issues(rep), [])

    def test_name_drift_flags_non_canonical(self):
        rep = report_with({"c1": [
            make_row("goal_return", "pass", {"modelA": "partial",
                                             "modelB": None, "modelC": None}),
            make_row("goal_return", "return_T10", {"modelA": "pass",
                                                   "modelB": None, "modelC": None}),
            make_row("objection", "objection_budget",
                     {"modelA": None, "modelB": "pass", "modelC": None}),
            make_row("objection", "objection_price",
                     {"modelA": "pass", "modelB": "pass", "modelC": "pass"}),
        ]})
        drifted = {i["check"] for i in O.detect_name_drift(rep)}
        self.assertEqual(drifted, {"pass", "objection_budget"})

    def test_na_overuse_needs_other_real_votes(self):
        rep = report_with({"c1": [
            make_row("cta_close", "cta_made",
                     {"modelA": "n/a", "modelB": "pass", "modelC": "pass"}),
            make_row("cta_close", "client_agreed",
                     {"modelA": "n/a", "modelB": "partial", "modelC": "pass"}),
            # all-n/a row: legitimately not judgeable, counts for nobody
            make_row("funnel_progression", "stage_objections",
                     {"modelA": "n/a", "modelB": "n/a", "modelC": "n/a"}),
        ]})
        issues = O.detect_na_overuse(rep, min_rows=2)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["model"], "modelA")

    def test_fabricated_topic_single_voter(self):
        rep = report_with({"c1": [
            make_row("objection", "objection_no_time",
                     {"modelA": None, "modelB": None, "modelC": "pass"}),
            make_row("objection", "objection_price",
                     {"modelA": "partial", "modelB": "n/a", "modelC": "pass"}),
        ]})
        issues = O.detect_fabricated_topics(rep)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["check"], "objection_no_time")
        self.assertEqual(issues[0]["model"], "modelC")

    def test_contradiction_within_one_judge(self):
        runs = {"c1": {"modelA": {"verdicts": {
            "objection": {"checks": [
                {"name": "objection_price", "verdict": "partial"},
                {"name": "no_objections", "verdict": "n/a"}]},
            "funnel_progression": {"checks": [
                {"name": "stage_objections", "verdict": "n/a"}]},
        }}}}
        issues = O.detect_contradictions(runs)
        self.assertEqual({i["con"] for i in issues},
                         {"J-CONTRADICTION-OBJ", "J-CONTRADICTION-FUNNEL"})

    def test_rule_issues_funnel_skip(self):
        runs = {"c1": {"modelA": {"rules": {
            "available": True, "funnel_skip": True, "gate_missing": ["timeline"],
            "completeness": "7/13", "completeness_ratio": 7 / 13}}}}
        cons = {i["con"] for i in O.detect_rule_issues(runs)}
        self.assertEqual(cons, {"AGENT-3", "AGENT-2"})

    def test_single_vote_flagged(self):
        rep = report_with({"c1": [make_row(
            "goal_return", "return_T49",
            {"modelA": None, "modelB": None, "modelC": "fail"})]})
        issues = O.detect_single_vote(rep)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["con"], "SYS-2")


class TestFixSearch(unittest.TestCase):
    def test_greedy_cover_picks_minimal_set(self):
        issues = [
            {"con": "AGENT-1", "severity": 2},
            {"con": "AGENT-3", "severity": 3},
            {"con": "J-FABRICATED-TOPIC", "severity": 2},
        ]
        chosen, uncovered = O.search_fixes(issues)
        ids = {f["id"] for f in chosen}
        self.assertIn("FIX-A-CLOSE-RITUAL", ids)
        self.assertIn("FIX-A-GATE-BEFORE-BOOKING", ids)
        self.assertIn("FIX-J-OBJECTION-DISCIPLINE", ids)
        self.assertEqual(uncovered, [])
        # no fix chosen that covers nothing
        self.assertTrue(all(f["gain"] > 0 for f in chosen))

    def test_uncoverable_issue_reported(self):
        issues = [{"con": "NO-SUCH-CON", "severity": 3}]
        chosen, uncovered = O.search_fixes(issues)
        self.assertEqual(chosen, [])
        self.assertEqual(len(uncovered), 1)

    def test_every_documented_con_id_is_coverable_or_known(self):
        """Guard: fix library covers every detector-emitted con family except
        the deliberately human-gated ones."""
        emitted = {"AGENT-1", "AGENT-2", "AGENT-3", "AGENT-4", "AGENT-5",
                   "AGENT-6", "AGENT-7", "SYS-1", "SYS-2", "J-NA-OVERUSE",
                   "J-FABRICATED-TOPIC", "J-CONTRADICTION-OBJ",
                   "J-CONTRADICTION-FUNNEL", "J-GT-MISS"}
        covered = set()
        for f in O.FIXES:
            covered |= set(f["covers"])
        self.assertEqual(emitted - covered, set(),
                         "detector emits a con no fix covers")


class TestApply(unittest.TestCase):
    def tearDown(self):
        C.reload()

    def test_apply_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            old_path = C.CONFIG_PATH
            C.CONFIG_PATH = Path(td) / "eval_config.json"
            try:
                C.reload()
                chosen, _ = O.search_fixes(
                    [{"con": "J-FABRICATED-TOPIC", "severity": 2},
                     {"con": "J-NA-OVERUSE", "severity": 2}])
                self.assertTrue(O.apply_judge_fixes(chosen))
                cfg1 = json.loads(C.CONFIG_PATH.read_text(encoding="utf-8"))
                # payload text is withheld in the public repo; assert the marker
                self.assertIn("payload withheld",
                              cfg1["judge"]["rubric_extras"]["objection"])
                self.assertEqual(cfg1["config_version"], 2)
                # second apply: nothing changes, version does not bump
                self.assertFalse(O.apply_judge_fixes(chosen))
                cfg2 = json.loads(C.CONFIG_PATH.read_text(encoding="utf-8"))
                self.assertEqual(cfg2, cfg1)
            finally:
                C.CONFIG_PATH = old_path
                C.reload()

    def test_applied_extra_reaches_the_rubric_and_changes_cache_key(self):
        import judge as J
        with tempfile.TemporaryDirectory() as td:
            old_path = C.CONFIG_PATH
            C.CONFIG_PATH = Path(td) / "eval_config.json"
            try:
                C.reload()
                ctx = {"transcript": "T01 agent: hi"}
                sys_before, user = T.build("objection", ctx)
                chosen, _ = O.search_fixes(
                    [{"con": "J-FABRICATED-TOPIC", "severity": 2}])
                O.apply_judge_fixes(chosen)
                sys_after, _ = T.build("objection", ctx)
                self.assertNotEqual(sys_before, sys_after)
                self.assertIn("payload withheld", sys_after)
                k1 = J.cache_key("c", "objection", sys_before + "\n" + user, "m")
                k2 = J.cache_key("c", "objection", sys_after + "\n" + user, "m")
                self.assertNotEqual(k1, k2)  # edited rubric re-judges, by design
            finally:
                C.CONFIG_PATH = old_path
                C.reload()


class TestChangelog(unittest.TestCase):
    def test_logs_once_and_never_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            old_log = O.CHANGELOG
            O.CHANGELOG = Path(td) / "model-changes.md"
            try:
                chosen, _ = O.search_fixes(
                    [{"con": "J-FABRICATED-TOPIC", "severity": 2},
                     {"con": "AGENT-1", "severity": 2}])
                fake_prompt = Path(td) / "agent_prompt_aaa_to_bbb.md"
                fake_prompt.write_text("x", encoding="utf-8")
                self.assertTrue(O.log_changes(chosen, True, [fake_prompt]))
                text1 = O.CHANGELOG.read_text(encoding="utf-8")
                self.assertIn("payload withheld", text1)
                self.assertIn("agent_prompt_aaa_to_bbb", text1)
                # same prompt pair + unchanged config -> nothing appended
                self.assertFalse(O.log_changes(chosen, False, [fake_prompt]))
                self.assertEqual(O.CHANGELOG.read_text(encoding="utf-8"), text1)
            finally:
                O.CHANGELOG = old_log


class TestOnRealArtifacts(unittest.TestCase):
    """The optimizer must run end-to-end on whatever is actually saved in runs/."""
    def test_collect_and_search_on_saved_runs(self):
        if not list(O.RUNS.glob("jury_report_*.json")):
            self.skipTest("no saved jury reports")
        issues, _ = O.collect_issues()
        self.assertGreater(len(issues), 0)
        # the known cons of the current artifacts must be among the findings
        cons = {i["con"] for i in issues}
        self.assertIn("AGENT-1", cons)   # unanimous partial CTA on both calls
        self.assertIn("SYS-1", cons)     # stale pre-enum rows (goal_return:pass)
        chosen, uncovered = O.search_fixes(issues)
        self.assertGreater(len(chosen), 0)
        covered_cons = set()
        for f in chosen:
            covered_cons |= set(f["covers"])
        self.assertIn("AGENT-1", covered_cons)


if __name__ == "__main__":
    unittest.main()
