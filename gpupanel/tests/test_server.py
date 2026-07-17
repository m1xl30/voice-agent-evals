"""API routes via route() directly — no sockets. Config writes are redirected
to a temp file by patching config.CONFIG_PATH (save_partial resolves it at call
time), so a test run never touches the real panel config.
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
import server as S  # noqa: E402

SERVER = {"name": "vast-1", "ssh_host": "ssh5.vast.ai", "ssh_port": 12345,
          "ssh_user": "root", "ssh_key": "", "api_base": "http://1.2.3.4:40123/v1",
          "api_token": "tok-abc", "vllm_port": 8000,
          "hf_home": "/root/.cache/huggingface"}


def fake(out="", rc=0, err=""):
    def _r(server, cmd, timeout=30):
        _r.calls.append((server.get("name"), cmd))
        return {"rc": rc, "out": out, "err": err}
    _r.calls = []
    return _r


def cfg_with_server():
    cfg = C.get(path=Path("nope.json"))
    cfg["servers"] = [dict(SERVER)]
    cfg["active_server"] = "vast-1"
    return cfg


class TestRoutes(unittest.TestCase):
    def test_state_returns_config(self):
        code, r = S.route(cfg_with_server(), "GET", "/api/state", {}, None, fake())
        self.assertEqual(code, 200)
        self.assertEqual(r["config"]["active_server"], "vast-1")

    def test_unknown_route_404(self):
        code, r = S.route(cfg_with_server(), "GET", "/api/nope", {}, None, fake())
        self.assertEqual(code, 404)
        self.assertFalse(r["ok"])

    def test_ops_need_active_server(self):
        cfg = C.get(path=Path("nope.json"))  # no servers
        for method, path in (("GET", "/api/disk"), ("POST", "/api/vllm/kill"),
                             ("GET", "/api/vllm/status"), ("GET", "/api/health")):
            code, r = S.route(cfg, method, path, {}, {}, fake())
            self.assertFalse(r["ok"], path)
            self.assertIn("no active server", r["error"])

    def test_test_route_targets_named_server(self):
        cfg = cfg_with_server()
        cfg["servers"].append(dict(SERVER, name="vast-2", ssh_host="other"))
        run = fake("GPU X, 1 MiB, 2 MiB\n107374182400\n")
        code, r = S.route(cfg, "POST", "/api/test", {}, {"server": "vast-2"}, run)
        self.assertTrue(r["ok"])
        self.assertEqual(run.calls[0][0], "vast-2")

    def test_test_route_unknown_server(self):
        code, r = S.route(C.get(path=Path("nope.json")), "POST", "/api/test", {},
                          {"server": "ghost"}, fake())
        self.assertFalse(r["ok"])

    def test_download_and_status(self):
        cfg = cfg_with_server()
        run = fake("started\n")
        code, r = S.route(cfg, "POST", "/api/download", {},
                          {"repo": "Qwen/Qwen2.5-7B-Instruct"}, run)
        self.assertTrue(r["ok"])
        run2 = fake("RUNNING\n1073741824\nFetching…\n")
        code, r = S.route(cfg, "GET", "/api/download_status",
                          {"repo": ["Qwen/Qwen2.5-7B-Instruct"]}, None, run2)
        self.assertTrue(r["running"])
        self.assertIn("models--Qwen--Qwen2.5-7B-Instruct", run2.calls[0][1])

    def test_vllm_start_unknown_model(self):
        code, r = S.route(cfg_with_server(), "POST", "/api/vllm/start", {},
                          {"model": "ghost"}, fake())
        self.assertFalse(r["ok"])
        self.assertIn("not found", r["error"])

    def test_vllm_start_known_model(self):
        run = fake("started\n")
        code, r = S.route(cfg_with_server(), "POST", "/api/vllm/start", {},
                          {"model": "qwen2.5-7b"}, run)
        self.assertTrue(r["ok"])
        self.assertIn("Qwen/Qwen2.5-7B-Instruct", run.calls[0][1])

    def test_env_route(self):
        code, r = S.route(cfg_with_server(), "GET", "/api/env",
                          {"model": ["qwen2.5-7b"], "shell": ["cmd"]}, None, fake())
        self.assertTrue(r["ok"])
        self.assertIn("set LLM_BASE_URL=http://1.2.3.4:40123/v1", r["env"])

    def test_env_route_needs_model(self):
        code, r = S.route(cfg_with_server(), "GET", "/api/env",
                          {"model": ["ghost"]}, None, fake())
        self.assertFalse(r["ok"])


class TestConfigSave(unittest.TestCase):
    def setUp(self):
        self._orig = C.CONFIG_PATH
        self._td = tempfile.TemporaryDirectory()
        C.CONFIG_PATH = Path(self._td.name) / "panel_config.json"
        C.reload()

    def tearDown(self):
        C.CONFIG_PATH = self._orig
        C.reload()
        self._td.cleanup()

    def test_partial_save_keeps_file_minimal(self):
        code, r = S.route(C.get(), "POST", "/api/config", {},
                          {"servers": [dict(SERVER)], "active_server": "vast-1"}, fake())
        self.assertTrue(r["ok"])
        raw = json.loads(C.CONFIG_PATH.read_text(encoding="utf-8"))
        # only what the user changed is in the file — command templates keep
        # tracking DEFAULTS on future code updates
        self.assertIn("servers", raw)
        self.assertNotIn("commands", raw)
        self.assertEqual(r["config"]["active_server"], "vast-1")

    def test_second_save_merges_over_first(self):
        S.route(C.get(), "POST", "/api/config", {},
                {"servers": [dict(SERVER)], "active_server": "vast-1"}, fake())
        S.route(C.get(), "POST", "/api/config", {},
                {"panel": {"hf_token": "hf_x"}}, fake())
        raw = json.loads(C.CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(raw["active_server"], "vast-1")  # survived second save
        self.assertEqual(raw["panel"]["hf_token"], "hf_x")
        self.assertNotIn("host", raw["panel"])  # untouched defaults stay out


if __name__ == "__main__":
    unittest.main()
