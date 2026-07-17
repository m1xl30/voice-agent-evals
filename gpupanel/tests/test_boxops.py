"""Box operations offline: pure builders (ssh argv, templates, env block) and
output parsing through a fake runner — no network, no box.
Run: py -3 -m unittest discover -s gpupanel/tests -v
"""
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import boxops as B  # noqa: E402
import config as C  # noqa: E402
import sshx  # noqa: E402

SERVER = {"name": "vast-1", "ssh_host": "ssh5.vast.ai", "ssh_port": 12345,
          "ssh_user": "root", "ssh_key": "", "api_base": "http://1.2.3.4:40123/v1",
          "api_token": "tok-abc", "vllm_port": 8000,
          "hf_home": "/root/.cache/huggingface"}


def fake(out="", rc=0, err=""):
    """Fake sshx.run: records commands, returns a canned result."""
    def _r(server, cmd, timeout=30):
        _r.calls.append(cmd)
        return {"rc": rc, "out": out, "err": err}
    _r.calls = []
    return _r


def cfg():
    return C.get(path=Path("nope.json"))


class TestSshArgv(unittest.TestCase):
    def test_full_profile(self):
        argv = sshx.ssh_argv(SERVER, "echo hi")
        self.assertEqual(argv[0], "ssh")
        self.assertIn("-p", argv)
        self.assertEqual(argv[argv.index("-p") + 1], "12345")
        self.assertEqual(argv[-2], "root@ssh5.vast.ai")
        self.assertEqual(argv[-1], "echo hi")
        self.assertIn("BatchMode=yes", argv)  # never hang on a password prompt

    def test_minimal_profile_defaults(self):
        argv = sshx.ssh_argv({"ssh_host": "1.2.3.4"}, "x")
        self.assertNotIn("-p", argv)
        self.assertNotIn("-i", argv)
        self.assertEqual(argv[-2], "root@1.2.3.4")

    def test_no_host_is_soft_error(self):
        res = sshx.run({}, "echo hi")
        self.assertEqual(res["rc"], -1)
        self.assertIn("no server", res["err"])


class TestPureHelpers(unittest.TestCase):
    def test_repo_dir_roundtrip(self):
        self.assertEqual(B.repo_dir("Qwen/Qwen2.5-7B-Instruct"), "Qwen--Qwen2.5-7B-Instruct")
        self.assertEqual(B.dir_repo("models--Qwen--Qwen2.5-7B-Instruct"),
                         "Qwen/Qwen2.5-7B-Instruct")
        # only the FIRST -- splits org from name
        self.assertEqual(B.dir_repo("models--org--name--with--dashes"),
                         "org/name--with--dashes")

    def test_fill_hf_prefix(self):
        c = cfg()
        cmd = B.fill(c, "download", SERVER, repo="a/b", dir="a--b",
                     log=c["paths"]["download_log"])
        self.assertNotIn("HF_TOKEN", cmd)  # no token configured -> no prefix
        c["panel"]["hf_token"] = "hf_xyz"
        cmd = B.fill(c, "download", SERVER, repo="a/b", dir="a--b",
                     log=c["paths"]["download_log"])
        self.assertIn("HF_TOKEN=hf_xyz ", cmd)

    def test_fill_vllm_start_has_token_port_flags(self):
        cmd = B.fill(cfg(), "vllm_start", SERVER, repo="Qwen/Q", flags="--max-model-len 16384")
        self.assertIn("--api-key tok-abc", cmd)
        self.assertIn("--port 8000", cmd)
        self.assertIn("--max-model-len 16384", cmd)

    def test_env_block_matches_judge_env_names(self):
        model = {"repo": "Qwen/Qwen2.5-7B-Instruct"}
        ps = B.env_block(SERVER, model, "powershell")
        self.assertIn('$env:LLM_BASE_URL = "http://1.2.3.4:40123/v1"', ps)
        self.assertIn('$env:LLM_API_KEY = "tok-abc"', ps)
        self.assertIn('$env:LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"', ps)
        self.assertIn("set LLM_BASE_URL=http://1.2.3.4:40123/v1",
                      B.env_block(SERVER, model, "cmd"))
        self.assertIn("export LLM_MODEL='Qwen/Qwen2.5-7B-Instruct'",
                      B.env_block(SERVER, model, "bash"))

    def test_env_block_strips_trailing_slash(self):
        s = dict(SERVER, api_base="http://1.2.3.4:40123/v1/")
        self.assertIn('"http://1.2.3.4:40123/v1"', B.env_block(s, {"repo": "a/b"}))


class TestProbeAndDisk(unittest.TestCase):
    def test_probe_parses_gpu_and_free(self):
        out = "NVIDIA GeForce RTX 4090, 213 MiB, 24564 MiB\n107374182400\n"
        r = B.probe(cfg(), SERVER, fake(out))
        self.assertTrue(r["ok"])
        self.assertEqual(len(r["gpus"]), 1)
        self.assertEqual(r["disk_free_gb"], 100.0)

    def test_probe_failure_surfaces_stderr(self):
        r = B.probe(cfg(), SERVER, fake(rc=255, err="Connection refused"))
        self.assertFalse(r["ok"])
        self.assertIn("Connection refused", r["error"])

    def test_disk_lists_models(self):
        out = ("53687091200\n"
               "16106127360\t/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct\n")
        r = B.disk(cfg(), SERVER, fake(out))
        self.assertTrue(r["ok"])
        self.assertEqual(r["free_gb"], 50.0)
        self.assertEqual(r["models"][0]["repo"], "Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(r["models"][0]["gb"], 15.0)

    def test_disk_empty_hub_is_ok(self):
        # du matches nothing -> rc 1 from the glob, but free space still printed
        r = B.disk(cfg(), SERVER, fake("53687091200\n", rc=1))
        self.assertTrue(r["ok"])
        self.assertEqual(r["models"], [])


class TestDownload(unittest.TestCase):
    def test_rejects_bad_repo(self):
        for bad in ("", "  ", "noslash"):
            r = B.download_start(cfg(), SERVER, bad, fake())
            self.assertFalse(r["ok"], bad)

    def test_start_builds_detached_command(self):
        run = fake("started\n")
        r = B.download_start(cfg(), SERVER, "Qwen/Qwen2.5-7B-Instruct", run)
        self.assertTrue(r["ok"])
        self.assertIn("nohup huggingface-cli download Qwen/Qwen2.5-7B-Instruct",
                      run.calls[0])

    def test_status_running(self):
        out = "RUNNING\n5368709120\nFetching 12 files: 40%\n"
        r = B.download_status(cfg(), SERVER, "Qwen/Q", fake(out))
        self.assertTrue(r["running"])
        self.assertFalse(r["done"])
        self.assertEqual(r["gb"], 5.0)

    def test_status_done_when_idle_with_bytes(self):
        r = B.download_status(cfg(), SERVER, "Qwen/Q", fake("IDLE\n5368709120\n"))
        self.assertFalse(r["running"])
        self.assertTrue(r["done"])

    def test_delete_targets_hub_dir(self):
        run = fake("deleted\n")
        r = B.delete_model(cfg(), SERVER, "Qwen/Qwen2.5-7B-Instruct", run)
        self.assertTrue(r["ok"])
        self.assertIn("models--Qwen--Qwen2.5-7B-Instruct", run.calls[0])


class TestVllm(unittest.TestCase):
    def test_start_requires_repo(self):
        r = B.vllm_start(cfg(), SERVER, {"name": "phi-4-awq", "repo": ""}, fake())
        self.assertFalse(r["ok"])
        self.assertIn("no repo id", r["error"])

    def test_start_requires_api_token(self):
        # vLLM without --api-key == proxy Bearer -> every judge call 401s
        s = dict(SERVER, api_token="")
        r = B.vllm_start(cfg(), s, {"name": "q", "repo": "a/b"}, fake())
        self.assertFalse(r["ok"])
        self.assertIn("api_token", r["error"])

    def test_start_ok(self):
        run = fake("started\n")
        r = B.vllm_start(cfg(), SERVER, {"name": "q", "repo": "a/b",
                                         "flags": "--trust-remote-code"}, run)
        self.assertTrue(r["ok"])
        self.assertIn("vllm serve a/b", run.calls[0])
        self.assertIn("--trust-remote-code", run.calls[0])

    def test_status_splits_procs_and_mem(self):
        out = ("root 123 vllm serve Qwen/Q --port 8000\n"
               "22000 MiB, 24564 MiB\n")
        r = B.vllm_status(cfg(), SERVER, fake(out))
        self.assertTrue(r["running"])
        self.assertEqual(len(r["processes"]), 1)
        self.assertEqual(len(r["gpu_mem"]), 1)

    def test_status_not_running(self):
        r = B.vllm_status(cfg(), SERVER, fake("2 MiB, 24564 MiB\n"))
        self.assertFalse(r["running"])

    def test_kill_tolerates_no_match(self):
        # pkill rc=1 = nothing matched = already dead
        r = B.vllm_kill(cfg(), SERVER, fake("2 MiB\n", rc=1))
        self.assertTrue(r["ok"])

    def test_health_requires_api_base(self):
        r = B.health({"api_base": ""})
        self.assertFalse(r["ok"])
        self.assertIn("api_base", r["error"])


if __name__ == "__main__":
    unittest.main()
