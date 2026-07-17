"""Config loader: defaults with no file, deep-merge, list replacement, roundtrip.
Run: py -3 -m unittest discover -s gpupanel/tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import config as C  # noqa: E402


class TestDefaults(unittest.TestCase):
    def test_no_file_returns_defaults(self):
        cfg = C.get(path=Path(tempfile.gettempdir()) / "does-not-exist-panel.json")
        self.assertEqual(cfg["panel"]["port"], 8642)
        self.assertEqual(cfg["panel"]["host"], "127.0.0.1")

    def test_registry_seeded_from_jury_history(self):
        cfg = C.get(path=Path("nope.json"))
        names = [m["name"] for m in cfg["models"]]
        self.assertIn("qwen2.5-7b", names)
        self.assertIn("glm-4-9b", names)
        self.assertIn("phi-4-awq", names)
        qwen = C.find_model(cfg, "qwen2.5-7b")
        self.assertEqual(qwen["repo"], "Qwen/Qwen2.5-7B-Instruct")
        glm = C.find_model(cfg, "glm-4-9b")
        self.assertIn("--trust-remote-code", glm["flags"])
        retired = C.find_model(cfg, "llama-3.1-8b")
        self.assertFalse(retired["enabled"])

    def test_kill_template_is_case_insensitive(self):
        # VLLM::EngineCore must match: plain 'vllm' pattern would miss it
        cfg = C.get(path=Path("nope.json"))
        self.assertIn("[vV][lL][lL][mM]", cfg["commands"]["vllm_kill"])


class TestMergeAndSave(unittest.TestCase):
    def test_file_overrides_scalar_keeps_siblings(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "panel.json"
            p.write_text(json.dumps({"panel": {"port": 9999}}), encoding="utf-8")
            cfg = C.get(path=p)
            self.assertEqual(cfg["panel"]["port"], 9999)
            self.assertEqual(cfg["panel"]["host"], "127.0.0.1")  # default survives

    def test_lists_replace_not_merge(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "panel.json"
            p.write_text(json.dumps({"models": [{"name": "only", "repo": "a/b"}]}),
                         encoding="utf-8")
            cfg = C.get(path=p)
            self.assertEqual(len(cfg["models"]), 1)
            self.assertEqual(cfg["models"][0]["name"], "only")

    def test_save_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "panel.json"
            cfg = C.get(path=Path("nope.json"))
            cfg["active_server"] = "box-1"
            C.save(cfg, p)
            self.assertEqual(C.get(path=p)["active_server"], "box-1")

    def test_bom_tolerated(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "panel.json"
            p.write_bytes(b"\xef\xbb\xbf" + json.dumps({"active_server": "x"}).encode())
            self.assertEqual(C.get(path=p)["active_server"], "x")


class TestLookups(unittest.TestCase):
    def _cfg(self):
        cfg = C.get(path=Path("nope.json"))
        cfg["servers"] = [{"name": "a", "ssh_host": "1.2.3.4"},
                          {"name": "b", "ssh_host": "5.6.7.8"}]
        return cfg

    def test_active_server(self):
        cfg = self._cfg()
        cfg["active_server"] = "b"
        self.assertEqual(C.active_server(cfg)["ssh_host"], "5.6.7.8")

    def test_active_server_none_when_unset_or_stale(self):
        cfg = self._cfg()
        self.assertIsNone(C.active_server(cfg))
        cfg["active_server"] = "deleted-box"
        self.assertIsNone(C.active_server(cfg))

    def test_find_model_missing(self):
        self.assertIsNone(C.find_model(C.get(path=Path("nope.json")), "nope"))


if __name__ == "__main__":
    unittest.main()
