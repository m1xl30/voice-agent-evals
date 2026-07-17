"""Panel config loader — same pattern as parser/src/config.py: a DEFAULTS tree,
a JSON file deep-merged over it, and the panel runs identically with no file at all.

The config file (config/panel_config.json) holds rented-server profiles (IPs, ports,
tokens — they change every rental), the model registry, and the remote command
templates. It is NOT committed to git (tokens live in it); DEFAULTS carry everything
shareable, so a fresh clone works out of the box.

Command template placeholders (all filled by boxops.py):
  {repo}      HF repo id (e.g. Qwen/Qwen2.5-7B-Instruct)
  {dir}       hub directory form of the repo (Org--Name)
  {hub}       remote HF hub dir ({hf_home}/hub)
  {flags}     the model's vLLM flags from the registry
  {port}      vLLM internal port (server profile vllm_port)
  {token}     server API token (OPEN_BUTTON_TOKEN on Vast)
  {hf_prefix} "HF_TOKEN=<token> " when panel.hf_token is set, else ""
  {log}       remote log file path
  {n}         tail line count
"""
import copy
import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "panel_config.json"

# A server profile (created via the UI, stored in the config file):
#   name       display name, unique
#   ssh_host   ssh hostname/IP (e.g. ssh5.vast.ai or a raw IP)
#   ssh_port   ssh port (Vast maps a per-instance port)
#   ssh_user   default root
#   ssh_key    path to the private key ("" = let ssh pick its default)
#   api_base   FULL base URL used from THIS machine, including /v1
#              (e.g. http://185.x.x.x:40123/v1) — matches LLM_BASE_URL exactly
#   api_token  Bearer checked by BOTH the Vast proxy and vLLM --api-key
#   vllm_port  internal port vLLM listens on inside the box (launch command)
#   hf_home    remote HF home (weights live under {hf_home}/hub)
#   notes      free text

DEFAULTS = {
    "panel": {
        "host": "127.0.0.1",   # local-only by design: the config holds tokens
        "port": 8642,
        "hf_token": "",        # optional, for gated HF repos
    },
    "active_server": "",
    "servers": [],
    "models": [
        {
            "name": "qwen2.5-7b",
            "repo": "Qwen/Qwen2.5-7B-Instruct",
            "flags": "--max-model-len 16384 --max-num-seqs 8",
            "enabled": True,
            "notes": "Jury member. 136s/13 reqs. score field is noise until "
                     "calibrated (QWEN-1); treat verdict as primary.",
        },
        {
            "name": "glm-4-9b",
            "repo": "THUDM/glm-4-9b-chat",
            "flags": "--trust-remote-code --max-model-len 16384 --max-num-seqs 8",
            "enabled": True,
            "notes": "Jury member. 117s. REQUIRES --trust-remote-code.",
        },
        {
            "name": "phi-4-awq",
            "repo": "",
            "flags": "--max-model-len 16384 --max-num-seqs 8",
            "enabled": True,
            "notes": "Jury member; only judge to fully match scripted ground truth "
                     "(4/4+4/4) but 2x slower (235s). SET repo to the exact AWQ "
                     "quant used on the box before downloading.",
        },
        {
            "name": "llama-3.1-8b",
            "repo": "NousResearch/Meta-Llama-3.1-8B-Instruct",
            "flags": "--max-model-len 16384 --max-num-seqs 8",
            "enabled": False,
            "notes": "RETIRED from jury: outlier in most splits (LLAMA-1..4), "
                     "invents objections, slowest (370s).",
        },
        {
            "name": "gemma-2-9b",
            "repo": "",
            "flags": "",
            "enabled": False,
            "notes": "REJECTED: chat template forbids the system role.",
        },
        {
            "name": "gemma-3-12b-int4-awq",
            "repo": "",
            "flags": "",
            "enabled": False,
            "notes": "REJECTED: int4-awq quant degenerates into whitespace loops "
                     "under guided decoding (98% whitespace); temperature doesn't help.",
        },
    ],
    "commands": {
        # One combined probe: GPU line(s) first, free disk bytes last.
        "probe": "nvidia-smi --query-gpu=name,memory.used,memory.total "
                 "--format=csv,noheader && df -B1 --output=avail / | tail -1",
        # Free bytes first, then one 'du' line per model on disk.
        "disk": "df -B1 --output=avail / | tail -1; "
                "du -sb {hub}/models--* 2>/dev/null | sort -rn",
        # Detached download: survives the ssh session; progress read from {log}.
        "download": "rm -f {log}; {hf_prefix}nohup huggingface-cli download {repo} "
                    ">{log} 2>&1 & echo started",
        # Line 1: RUNNING/IDLE; line 2: bytes on disk so far; then log tail.
        "download_status": "pgrep -f 'huggingface-cli download' >/dev/null "
                           "&& echo RUNNING || echo IDLE; "
                           "du -sb {hub}/models--{dir} 2>/dev/null | cut -f1; "
                           "tail -n 8 {log} 2>/dev/null",
        "delete": "rm -rf {hub}/models--{dir} && echo deleted",
        "vllm_start": "rm -f {log}; nohup vllm serve {repo} --host 0.0.0.0 "
                      "--port {port} --api-key {token} {flags} >{log} 2>&1 & echo started",
        "vllm_status": "ps aux | grep -i vllm | grep -v grep | head -5; "
                       "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader",
        # Case-insensitive via char class: plain pkill -f misses VLLM::EngineCore
        # (procps pkill has no -i); the engine holds ~22 GB until killed.
        "vllm_kill": "pkill -9 -f '[vV][lL][lL][mM]'; sleep 2; "
                     "nvidia-smi --query-gpu=memory.used --format=csv,noheader",
        "vllm_log": "tail -n {n} {log}",
    },
    "paths": {
        "download_log": "/tmp/panel_download.log",
        "vllm_log": "/tmp/vllm.log",
    },
}

_cache = None


def _merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load(path):
    if path.exists():
        return _merge(DEFAULTS, json.loads(path.read_text(encoding="utf-8-sig")))
    return copy.deepcopy(DEFAULTS)


def get(path=None):
    """Config dict. get(path=...) bypasses the cache (tests)."""
    global _cache
    if path is not None:
        return _load(Path(path))
    if _cache is None:
        _cache = _load(CONFIG_PATH)
    return _cache


def reload():
    global _cache
    _cache = None
    return get()


def save(cfg, path=None):
    p = Path(path) if path else CONFIG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    reload()
    return p


def active_server(cfg):
    """The selected server profile, or None."""
    name = cfg.get("active_server", "")
    for s in cfg.get("servers", []):
        if s.get("name") == name:
            return s
    return None


def find_model(cfg, name):
    for m in cfg.get("models", []):
        if m.get("name") == name:
            return m
    return None
