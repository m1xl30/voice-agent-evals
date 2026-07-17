# GPU Panel — quick usage

One page: how to go from "just rented a box" to "jury is running" in ~5 clicks.
Full reference: [README.md](README.md).

## Start the panel

```
py -3 gpupanel\src\server.py
```

Open **http://127.0.0.1:8642**. Local-only (it stores your tokens); config appears
at `gpupanel/config/panel_config.json` after the first save and is gitignored.

## Typical session (new Vast rental)

1. **Servers → + Add Server** (or **Duplicate** the old one — only IP/port/token
   change between rentals). Fill:
   - *SSH host / port / user* — from the Vast instance card
   - *API base URL* — how this machine reaches the endpoint, **with `/v1`**,
     e.g. `http://<instance-ip>:<mapped-port>/v1`
   - *API token* — the instance's `OPEN_BUTTON_TOKEN`
   - *vLLM internal port* — what vLLM listens on inside the box (usually 8000)
2. **Save Servers**, click **Use** on the profile, then **Test Connection** —
   expect the GPU name and free disk.
3. **vLLM section**: pick a model → **⇄ Swap Box to Model**. It kills vLLM,
   deletes other weights (disk fits one model), downloads from HF, relaunches,
   and waits until the endpoint answers. Watch the step log; big models take
   minutes to download and minutes more to load into VRAM.
4. **Env block**: pick the model + your shell → **Generate** → **Copy** → paste
   into the terminal, then run the judge:

   ```
   py -3 parser\src\jury.py --run        # or: py -3 parser\src\run_judge.py
   ```

5. Next jury member: **⇄ Swap Box to Model** again, re-copy the env block
   (only `LLM_MODEL` changes), rerun.

## Individual buttons (when you don't want the full swap)

| Where | Button | What it does |
|---|---|---|
| Box | **Refresh Disk** | free GB + models on disk with sizes |
| Box | **Download** | pull a registry model or any pasted `Org/Name` repo; runs detached on the box, progress polls every 5 s |
| Box | **Delete Weights** | `rm -rf` one model's hub dir (confirms first) |
| vLLM | **Start** | launch with the model's registry flags + `--api-key` from the profile |
| vLLM | **Status** | process list + GPU memory |
| vLLM | **Health** | `GET /v1/models` with the Bearer — green means the judge can connect |
| vLLM | **Log Tail** | last lines of the vLLM log |
| vLLM | **Kill** | case-insensitive pkill (catches `VLLM::EngineCore`), shows VRAM after |

## Model registry notes

- **phi-4-awq has no repo id on purpose** — set the exact AWQ quant you used
  before the first download.
- Rejected models (Llama, gemma-2, gemma-3) sit disabled with the reason in
  *Notes* so nobody retries them by accident. Untick *enabled* to hide a model
  from the dropdowns without deleting its history.
- Adding a judge candidate = one registry row (repo + flags), no code.

## If something misbehaves

- **Test Connection fails** — check SSH host/port first; Vast rotates them per
  instance. `BatchMode=yes` means a wrong key fails fast instead of hanging.
- **Health = HTTP 401** — token mismatch: the profile token, the Vast proxy
  token, and vLLM `--api-key` must all be the same string.
- **Box image has different tools** (e.g. `hf download` instead of
  `huggingface-cli download`) — edit the command template in
  `panel_config.json` under `"commands"`; templates you don't override keep
  tracking the defaults in `src/config.py`.

## Tests

```
py -3 -m unittest discover -s gpupanel/tests    # 46 offline tests, SSH faked
```
