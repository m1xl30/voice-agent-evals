# GPU panel — local admin for rented GPU boxes

A local web panel that manages the rented-GPU side of the eval pipeline:
download judge models from Hugging Face onto the box, swap them (disk fits one),
run vLLM with the right per-model flags, and hand the ready endpoint to
`run_judge.py` / `jury.py` as a copy-paste env block.

Stdlib only — no installs. Uses the OpenSSH client that ships with Windows.

## Run

```
py -3 gpupanel\src\server.py            # http://127.0.0.1:8642
py -3 gpupanel\src\server.py --port N   # different port
```

Binds `127.0.0.1` on purpose: the config file holds API tokens, so the panel
is not reachable from the network.

## New rental = one form

Servers change every rental — that's the point of profiles. Add (or duplicate)
a server and fill:

| Field | Meaning |
|---|---|
| ssh host / port / user / key | how `ssh` reaches the box (Vast shows these per instance) |
| api base URL | the URL **this machine** uses for the endpoint, **including `/v1`** — becomes `LLM_BASE_URL` verbatim |
| api token | the Bearer both the Vast proxy and vLLM check — set to the instance's `OPEN_BUTTON_TOKEN` |
| vLLM internal port | port vLLM listens on inside the box (goes into the launch command) |
| remote HF home | weights live under `<hf_home>/hub` |

`test connection` verifies SSH + GPU + free disk in one round trip.

## What the buttons do

- **Model registry** — HF repo id + vLLM flags + notes per model, seeded with the
  jury trio (Qwen2.5-7B, GLM-4-9B needs `--trust-remote-code`, Phi-4-AWQ — set its
  exact repo before first download) and the retired/rejected ones with reasons.
- **Box** — free disk, models on disk with sizes, download any model (detached
  `nohup` on the box — survives the panel closing), delete weights.
- **vLLM** — start (flags from the registry, `--api-key` from the profile),
  status (`ps` + GPU memory), health (`GET /v1/models` with the Bearer — the same
  preflight `run_judge.py` does), log tail, kill (case-insensitive pattern:
  the engine hides as `VLLM::EngineCore`).
- **⇄ swap box to model** — the whole ritual as one button: kill vLLM → delete
  every other model's weights → download the target → start vLLM → wait until
  the endpoint answers (up to 15 min), with a step-by-step progress log.
- **Env block** — the exact vars the judge reads (`LLM_BASE_URL` with `/v1`,
  `LLM_API_KEY`, `LLM_MODEL`) as PowerShell / cmd / bash, one copy button.

## Config

`gpupanel/config/panel_config.json` — created on first save, **gitignored**
(tokens). Only what you changed is written; everything else keeps tracking the
defaults in `src/config.py`. That includes every remote command template
(`commands.*` — download, launch, kill, probes), so if a box image uses e.g.
`hf download` instead of `huggingface-cli download`, it's a config edit, not a
code edit. Optional `panel.hf_token` is prepended as `HF_TOKEN=…` for gated repos.

## Tests

```
py -3 -m unittest discover -s gpupanel/tests    # 46 tests, offline
```

SSH is faked (same pattern as the parser's fake judge transports); no test
touches the network or the real config file.
