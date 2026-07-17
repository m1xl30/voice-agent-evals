"""Remote box operations. Each op = fill a command template from config,
run it over SSH (runner injectable — tests pass a fake), parse the output
into a UI-ready dict. health() is the exception: plain HTTPS/HTTP from this
machine to the vLLM endpoint, same path the judge itself uses.

Nothing here raises for remote failures — every function returns
{"ok": bool, ...} with an "error" message on failure, so the UI can render it.
"""
import json
import urllib.error
import urllib.request

import sshx

GB = 1024 ** 3


# ---------- pure helpers ----------

def repo_dir(repo):
    """HF repo id -> hub directory stem: Qwen/Qwen2.5-7B -> Qwen--Qwen2.5-7B."""
    return repo.strip().strip("/").replace("/", "--")


def dir_repo(d):
    """Hub directory stem back to repo id (first -- separates org from name)."""
    stem = d[len("models--"):] if d.startswith("models--") else d
    org, sep, name = stem.partition("--")
    return f"{org}/{name}" if sep else stem


def hub_path(server):
    hf_home = (server.get("hf_home") or "~/.cache/huggingface").rstrip("/")
    return f"{hf_home}/hub"


def fill(cfg, key, server, **kw):
    """Fill the command template `key` with server- and call-specific values."""
    hf_token = cfg["panel"].get("hf_token", "")
    values = {
        "hub": hub_path(server),
        "port": server.get("vllm_port", 8000),
        "token": server.get("api_token", ""),
        "hf_prefix": f"HF_TOKEN={hf_token} " if hf_token else "",
        "log": cfg["paths"]["vllm_log"],
        **kw,
    }
    return cfg["commands"][key].format(**values)


def env_block(server, model, shell="powershell"):
    """The exact env vars run_judge.py / jury.py read (LLM_BASE_URL includes /v1)."""
    pairs = [
        ("LLM_BASE_URL", (server.get("api_base") or "").rstrip("/")),
        ("LLM_API_KEY", server.get("api_token", "")),
        ("LLM_MODEL", model.get("repo", "")),
    ]
    if shell == "cmd":
        return "\n".join(f"set {k}={v}" for k, v in pairs)
    if shell == "bash":
        return "\n".join(f"export {k}='{v}'" for k, v in pairs)
    return "\n".join(f'$env:{k} = "{v}"' for k, v in pairs)


def _lines(res):
    return [ln.strip() for ln in res["out"].splitlines() if ln.strip()]


def _fail(res, what):
    err = (res["err"] or res["out"] or "no output").strip()
    return {"ok": False, "error": f"{what}: {err}"}


# ---------- remote ops ----------

def probe(cfg, server, runner=sshx.run):
    """Reachability + GPU + free disk in one round trip."""
    res = runner(server, fill(cfg, "probe", server))
    if res["rc"] != 0:
        return _fail(res, "probe failed")
    lines = _lines(res)
    gpus = [ln for ln in lines if "," in ln]
    free = next((ln for ln in reversed(lines) if ln.isdigit()), None)
    return {"ok": True, "gpus": gpus,
            "disk_free_gb": round(int(free) / GB, 1) if free else None}


def disk(cfg, server, runner=sshx.run):
    """Free space + every model in the hub cache with its size."""
    res = runner(server, fill(cfg, "disk", server))
    if res["rc"] != 0 and not res["out"].strip():
        return _fail(res, "disk check failed")
    lines = _lines(res)
    free_gb, models = None, []
    for ln in lines:
        if ln.isdigit() and free_gb is None:
            free_gb = round(int(ln) / GB, 1)
        elif "\t" in ln:
            size, _, path = ln.partition("\t")
            stem = path.rstrip("/").rsplit("/", 1)[-1]
            if size.strip().isdigit() and stem.startswith("models--"):
                models.append({"repo": dir_repo(stem), "dir": stem,
                               "gb": round(int(size) / GB, 1)})
    return {"ok": True, "free_gb": free_gb, "models": models}


def download_start(cfg, server, repo, runner=sshx.run):
    """Kick off a detached download on the box; progress via download_status()."""
    repo = (repo or "").strip()
    if not repo or "/" not in repo:
        return {"ok": False, "error": f"not a valid HF repo id: '{repo}'"}
    cmd = fill(cfg, "download", server, repo=repo, dir=repo_dir(repo),
               log=cfg["paths"]["download_log"])
    res = runner(server, cmd)
    if res["rc"] != 0:
        return _fail(res, "download launch failed")
    return {"ok": True, "repo": repo}


def download_status(cfg, server, repo, runner=sshx.run):
    """Line 1 RUNNING/IDLE, then bytes-on-disk, then the log tail."""
    cmd = fill(cfg, "download_status", server, repo=repo, dir=repo_dir(repo),
               log=cfg["paths"]["download_log"])
    res = runner(server, cmd)
    if not res["out"].strip():
        return _fail(res, "download status failed")
    lines = _lines(res)
    running = bool(lines) and lines[0] == "RUNNING"
    size = next((int(ln) for ln in lines[1:] if ln.isdigit()), 0)
    tail = [ln for ln in lines[1:] if not ln.isdigit()]
    return {"ok": True, "running": running, "gb": round(size / GB, 2),
            "done": (not running) and size > 0, "log": tail}


def delete_model(cfg, server, repo, runner=sshx.run):
    res = runner(server, fill(cfg, "delete", server, repo=repo, dir=repo_dir(repo)))
    if res["rc"] != 0:
        return _fail(res, "delete failed")
    return {"ok": True, "repo": repo}


def vllm_start(cfg, server, model, runner=sshx.run):
    """Launch vLLM with the model's registry flags; --api-key = the profile token
    (Vast proxy and vLLM must check the SAME Bearer)."""
    repo = (model.get("repo") or "").strip()
    if not repo:
        return {"ok": False, "error": f"model '{model.get('name')}' has no repo id set "
                                      "— fill it in the registry first"}
    if not server.get("api_token"):
        return {"ok": False, "error": "server profile has no api_token — vLLM would "
                                      "start without --api-key matching the proxy"}
    cmd = fill(cfg, "vllm_start", server, repo=repo, flags=model.get("flags", ""))
    res = runner(server, cmd)
    if res["rc"] != 0:
        return _fail(res, "vllm launch failed")
    return {"ok": True, "repo": repo}


def vllm_status(cfg, server, runner=sshx.run):
    res = runner(server, fill(cfg, "vllm_status", server))
    if res["rc"] != 0 and not res["out"].strip():
        return _fail(res, "status failed")
    lines = _lines(res)
    mem = [ln for ln in lines if "MiB" in ln and "," in ln]
    procs = [ln for ln in lines if ln not in mem]
    return {"ok": True, "running": bool(procs), "processes": procs, "gpu_mem": mem}


def vllm_kill(cfg, server, runner=sshx.run):
    # pkill exits 1 when nothing matched — that is "already dead", not an error
    res = runner(server, fill(cfg, "vllm_kill", server), timeout=40)
    if res["rc"] not in (0, 1) and not res["out"].strip():
        return _fail(res, "kill failed")
    return {"ok": True, "gpu_mem_after": _lines(res)}


def vllm_log(cfg, server, n=100, runner=sshx.run):
    res = runner(server, fill(cfg, "vllm_log", server, n=int(n)))
    return {"ok": True, "log": res["out"] or res["err"]}


def health(server, timeout=10):
    """GET {api_base}/models with the Bearer — exactly what run_judge.py preflights."""
    base = (server.get("api_base") or "").rstrip("/")
    if not base:
        return {"ok": False, "error": "server profile has no api_base URL"}
    req = urllib.request.Request(base + "/models", headers={
        "Authorization": f"Bearer {server.get('api_token', '')}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return {"ok": True, "models": [m.get("id") for m in data.get("data", [])]}
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": f"HTTP {e.code}: {e.reason}"}
    except Exception as e:
        return {"ok": False, "error": str(e)}
