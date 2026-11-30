# SafeChain bridge for Codex

Codex only speaks the OpenAI **Responses API**. SafeChain only offers chat models through its
Python SDK (`amodel(id)`), and its gateway returns 404 for Responses calls. This bridge is a small
local server that sits between them:

```
Codex CLI / VS Code extension  --Responses API-->  bridge (127.0.0.1:8787)  --SafeChain SDK-->  SafeChain
```

It translates in both directions:

- Codex's history (messages, tool calls, tool outputs) becomes LangChain chat messages.
- Codex's tools become chat function tools. `apply_patch` (a freeform grammar tool) becomes a
  function with one `input` string, and MCP tools are flattened to `<server>__<tool>`.
- The model's reply, including its tool calls, goes back to Codex as a Responses event stream.
- Codex's reasoning effort is forwarded as `reasoning_effort`.
- IDaaS login stays inside the SafeChain SDK, exactly as in your other SafeChain projects.

Everything runs on the **work laptop**, because SafeChain is only reachable from the Amex
network. The commands below use PowerShell line breaks (`` ` ``); on macOS (zsh) use `\` instead.

## What does not work through SafeChain

- **Hosted tools.** Web search, tool search and image generation are dropped. Set
  `web_search = "disabled"` in the Codex config.
- **Token streaming.** Each reply arrives in one piece. While SafeChain is thinking, the bridge
  sends keep-alive events every 10 seconds so Codex does not time out.
- **Reasoning summaries.** Chat APIs do not return them, so Codex shows no "thinking" text.

## 1. Install (work laptop)

Use a Python 3.11 or 3.12 environment that already has `safechain` from Artifactory. The
synthetic_user_code Poetry environment works. Then, from this folder:

```powershell
cd <path to codex>\safechain-bridge
poetry run pip install -e ".[dotenv]"      # or: pip install -e ".[dotenv]" in your venv
```

The bridge only needs `aiohttp` and `langchain-core`, which SafeChain already brings in. It works
with SafeChain 1.5.x (langchain-core 0.3) and 2.x (langchain-core 1.x).

## 2. Self-test against SafeChain

Reuse the same `.env` (with the `CIBIS_*` credentials) and SafeChain YAML you use today.

```powershell
poetry run python -m safechain_bridge selftest `
  --env-file <path>\.env `
  --safechain-config <path>\safechain.yaml `
  --model-key 1
```

You should see:

```
[PASS] build model: class=[...], model_name=...
[PASS] plain chat: 'ok'
[PASS] tool calling (Codex needs this): tool_calls=[('get_build_number', {'project': 'codex'})]
[PASS] reasoning effort 'medium': accepted
```

- **Tool calling FAILS:** Codex cannot work through this SafeChain model, because it needs tools
  to read files and run commands. Try another model key, or ask the SafeChain team whether tool
  calling can be enabled.
- **Reasoning effort FAILS:** start the bridge with `--no-reasoning-effort`.

Use the key of the model you want (for example your gpt-5.5 entry under `models:`).

## 3. Start the bridge

```powershell
poetry run python -m safechain_bridge serve `
  --env-file <path>\.env `
  --safechain-config <path>\safechain.yaml `
  --model-map "gpt-5.5=1"
```

`--model-map` maps the model name Codex asks for to a SafeChain `models:` key. Several are
allowed, for example `"gpt-5.5=1,gpt-5-mini=3"`. Keep the window open: it logs every request
(model, number of messages and tools, time taken), but never prompts or credentials. Stop it with
Ctrl+C.

The bridge listens on 127.0.0.1 only. To lock it further, set `SAFECHAIN_BRIDGE_TOKEN` before
starting it, and set `env_key = "SAFECHAIN_BRIDGE_TOKEN"` in the Codex config.

## 4. Point Codex at it

Copy [`codex-config.example.toml`](codex-config.example.toml) into `~/.codex/config.toml`
(Windows: `%USERPROFILE%\.codex\config.toml`), or merge it with what is already there. Then:

```bash
codex exec "say hello"                 # CLI check
codex                                  # interactive
```

The **Codex VS Code extension** reads the same `config.toml`. Restart VS Code after editing it,
and pick the model name you mapped (for example `gpt-5.5`).

The **Codex Mac app** reads the same file too, so on a Mac work laptop it uses SafeChain as long
as the bridge is running. Restart the app after editing the config.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `SafeChain config file not found` | Check `--safechain-config` / `SAFECHAIN_CONFIG_PATH`. |
| `No models defined` | `--safechain-config` must point at the SafeChain YAML (with `idaas:` and `models:`), not an app config. |
| `does not support tool calling` | That SafeChain model class has no `bind_tools`. Try another model key. |
| Codex says `stream disconnected` / idle timeout | Raise `stream_idle_timeout_ms` in the Codex config. |
| 400 from SafeChain mentioning `reasoning_effort` | Restart the bridge with `--no-reasoning-effort`. |

## Development

```bash
pip install -e ".[test]"
pytest
```

The tests use a stand-in SafeChain SDK (`tests/fake_safechain`), so they run anywhere. The same
stand-in was used to run the real Codex CLI (0.172.0) against the bridge end to end: it ran a
shell command and applied an `apply_patch` edit through it.
