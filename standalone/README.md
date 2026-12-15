# ACPBox (Google Antigravity) — Standalone (podman on Fedora)

Runs the same image stack as the Home Assistant app, but as a plain
container with a persistent `/data` volume. No Home Assistant / Supervisor
required.

## Quick start

On your Fedora machine:

```bash
# 1. Build (repository root)
podman build -f standalone/Dockerfile -t localhost/acpbox:latest .

# 2. Run (from the repository root)
podman-compose -f standalone/compose.yaml up -d
# or: podman compose -f standalone/compose.yaml up -d
```

The container starts three things:

1. **D-Bus session daemon** (`/data/run/dbus.sock`) for the headless GNOME Keyring
2. **GNOME Keyring unlock** (needed for OAuth credential storage)
3. **ACPBox gateway** on `0.0.0.0:8080` (OpenAI-compatible API)
4. **ttyd web console** on `7681` (optional; set `ACPBOX_TTYD=off` to disable)

## Log in with Google OAuth

1. Open `http://<host>:7681/` — this is the web console.
2. Select **`1`) Sign in to Google Antigravity (agy acp --login)`**.
3. Copy the URL shown, sign in with your Google account, paste the code back.
4. Press **`2`** to verify `GET /v1/models` returns the Antigravity models.

Credentials are stored in `/data/home/.gemini/antigravity-cli` and survive
container restarts (bind the `acpbox-data` volume).

## Verify the API

```bash
curl http://<host>:8080/v1/models
```

Use base URL `http://<host>:8080/v1` and any non-empty API key (e.g. `acpbox`).

## Configuration

The container generates `/data/acpbox-config.yaml` from `/data/options.json`
on startup. Edit `/data/options.json` (or copy `standalone/options.json.example`
to `/data/options.json` and edit) — supported keys mirror the Home Assistant app:

| Key | Default | Meaning |
| --- | --- | --- |
| `auth_mode` | `"oauth"` | `oauth` \| `gemini_api_key` \| `adc` |
| `workers` | `1` | Minimum warm `agy acp` workers started on boot |
| `max_workers` | `8` | Maximum isolated `agy acp` workers spawned on demand for concurrent sessions |
| `mcp_timeout_secs` | `1800` | MCP tool timeout in seconds (`timeoutSeconds` in per-worker `mcp_config.json`; `-1` disables timeout) |
| `workspace` | `/data/workspace` | Working directory for the agent |
| `sandbox` | `true` | Pass `--sandbox` to `agy acp` |
| `dangerously_skip_permissions` | `false` | Pass `--dangerously-skip-permissions` |
| `disable_telemetry` | `false` | Pass `--disable-telemetry` |
| `acp_stderr` | `"inherit"` | `inherit` \| `pipe` \| `devnull` |
| `agent` | — | Agent name passed as `--agent <name>` |
| `gemini_api_key` | — | Required for `gemini_api_key` mode |
| `google_gemini_base_url` | — | Optional custom Gemini base URL |
| `google_cloud_project` / `google_cloud_location` | — | Optional for `adc` mode |
| `adc_credentials_file` | `/config/application_default_credentials.json` | ADC file, mount it into the container |
| `extra_agy_args` | `[]` | Extra CLI args appended to `agy acp` |
| `extra_env` | `[]` | `KEY=VALUE` entries injected into the `agy acp` subprocess env |

Valid keys only; unknown keys are ignored. Changes require a restart.

To change the default options at first boot, edit `standalone/entrypoint.sh`
(the heredoc that writes the default `options.json`) — or just write
`/data/options.json` yourself after first start.

## Alternatives via environment

```bash
ACPBOX_DATA_DIR=/data ACPBOX_TTYD=off podman run -d --name acpbox \
  -p 8080:8080 -v acpbox-data:/data localhost/acpbox:latest
```

You can also mount an existing `options.json` read-only:

```bash
podman run -d --name acpbox \
  -p 8080:8080 \
  -v acpbox-data:/data \
  -v ./my-options.json:/data/options.json:ro \
  localhost/acpbox:latest
```

> Note: when mounting `options.json` read-only, ensure it is JSON — the
> generator reads it on every container start.

## OAuth-only reminder

The `oauth` mode (default) is the recommended way to use this with your
Google account (Free / Pro / Ultra / Business). OAuth credentials are stored
in the GNOME Keyring inside the container's D-Bus session, which persists
under the `acpbox-data` volume.
