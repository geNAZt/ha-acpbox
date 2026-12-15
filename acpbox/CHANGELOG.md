# Changelog

## Unreleased

- Switch the MCP client tool proxy from per-session dynamic `mcpServers` entries to per-worker static `mcp_config.json` configs (`/mcp/worker/{worker_id}`) with a configurable `mcp_timeout_secs` option (default `1800`s / 30 minutes; `-1` disables Antigravity's MCP timeout).
- Replace the fixed worker pool with a dynamic worker pool (`workers` warm workers on boot, scaling up on demand to `max_workers`, default `8`) with isolated per-worker `HOME` directories, automatic auth/keyring copying from the real home (so you only authenticate once), and idle worker reaping.
- Enforce per-session tool-name allowlist validation on MCP `tools/call` and emit `notifications/tools/list_changed` when switching or releasing active sessions.
- Remove the legacy per-session `/mcp/{session_id}` endpoints and the `--mcp-stdio-proxy` stdio bridge; only the static `/mcp/worker/{worker_id}` endpoint remains.
- Bind and start the gateway HTTP server before spawning `agy acp` workers so static MCP endpoints are reachable during agent startup.

## 0.2.0

- Expose Google Antigravity models (`models.availableModels` / `configOptions` from `agy acp`) on `GET /v1/models` instead of only ACP execution modes (`default`, `plan`, `auto-edit`, `build`).
- Support per-request model switching on `POST /v1/chat/completions` and `POST /v1/responses` via ACP `session/set_model` / `session/set_config_option`, while preserving backwards-compatible `session/set_mode` fallback when an execution mode ID is passed.

## 0.1.2

- Fix Home Assistant Supervisor schema validation (`expected a URL`) by omitting unset optional fields (such as `google_gemini_base_url`) from default `options` in `config.yaml` instead of defaulting them to empty strings.

## 0.1.0

- Initial release of the ACPBox (Google Antigravity) Home Assistant App.
- Packages `acpbox` (from PyPI) and Google Antigravity CLI (`agy`) on Debian Bookworm (`amd64` and `aarch64`).
- Supports `oauth` (interactive `agy acp --login` via Ingress Web UI with D-Bus + GNOME Keyring), `gemini_api_key`, and `adc` authentication modes.
- Exposes OpenAI-compatible HTTP API on port `8080` and management console via Home Assistant Ingress.
