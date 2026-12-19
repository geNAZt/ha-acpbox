# ACPBox (Google Antigravity)

This Home Assistant App runs [ACPBox](https://github.com/EvilFreelancer/acpbox) configured with the [Google Antigravity CLI](https://antigravity.google) (`agy acp`), exposing an **OpenAI-compatible HTTP API** (`/v1/models`, `/v1/chat/completions`, `/v1/responses`) on port `8080`.

## Authentication Setup

Choose one of the three supported authentication modes in the **Configuration** tab (`auth_mode`).

### 1. Google Account OAuth (`auth_mode: oauth`, default)

1. Save configuration and **Start** the app.
2. Click **Open Web UI** (Home Assistant Ingress).
3. In the terminal menu, press **`1`** to run `agy acp --login`.
4. Copy the authorization URL shown in the terminal, open it in your browser, sign in with your Google account, and paste the authorization code back into the terminal.
5. Credentials are stored inside `/data/home` (with a persistent D-Bus + unlocked GNOME Keyring daemon) so your session survives app restarts.
6. Return to the menu and press **`2`** (or restart the app if ACPBox had not authenticated yet) to verify `/v1/models` returns available modes/models.

### 2. Gemini API Key (`auth_mode: gemini_api_key`)

1. Create an API key in [Google AI Studio](https://aistudio.google.com/app/api-keys).
2. In the app **Configuration** tab:
   - Set `auth_mode` to `gemini_api_key`
   - Paste your key into `gemini_api_key`
   - Optionally set `google_gemini_base_url` if targeting a custom Gemini-compatible endpoint
3. Save and restart the app.

The startup script automatically updates `/data/home/.gemini/antigravity-cli/settings.json` with `"modelProvider": "gemini"` (and removes it if you later switch back to `oauth` or `adc`).

### 3. Google Cloud Application Default Credentials (`auth_mode: adc`)

1. Generate `application_default_credentials.json` on a machine with `gcloud`:
   ```bash
   gcloud auth application-default login --project YOUR_GCP_PROJECT
   ```
2. Copy `application_default_credentials.json` into this app's config directory on Home Assistant (`/addon_configs/<repo>_acpbox/application_default_credentials.json`, mounted inside the container at `/config/application_default_credentials.json`).
3. Set `auth_mode` to `adc`, and optionally set `google_cloud_project`, `google_cloud_location`, and `adc_credentials_file`.
4. Save and restart the app.

## Connecting Home Assistant

Configure your OpenAI-compatible integration in Home Assistant (such as **Extended OpenAI Conversation** or any OpenAI-compatible conversation agent that lets you override the base URL):

- **Base URL:** `http://<app-hostname>:8080/v1`
  - You can find the exact **Hostname** on the app's **Info** tab in Home Assistant (typically `<repo_slug>-acpbox`, or use `http://<home-assistant-ip>:8080/v1`).
- **API Key:** Enter any non-empty string (e.g. `acpbox`), because ACPBox does not enforce an API key by default while most Home Assistant OpenAI integrations require a non-empty key field.
- **Model:** Pick one of the Google Antigravity model IDs returned by `GET /v1/models` (for example `gemini-4-neon-medium`, `gemini-4-carbon-medium`, `gemini-4-hydrogen-low`, etc.). The app switches the selected Antigravity model per request via ACP `session/set_model` / `session/set_config_option` (and still accepts ACP mode IDs such as `default` or `plan` as a fallback).

## Configuration Notes

- **`workers` & `max_workers`**: `workers` (default `1`) is the minimum number of persistent `agy acp` workers started on boot. When concurrent tool-using sessions arrive while all existing workers are busy, the gateway dynamically scales up isolated workers up to `max_workers` (default `8`) and automatically reaps extra idle workers after the session TTL.
- **`mcp_timeout_secs`**: Timeout in seconds written as `timeoutSeconds` in each worker's generated `mcp_config.json` for proxied client tools (default `1800` = 30 minutes; set `-1` to disable Antigravity's MCP timeout; `0` falls back to `1800`).
- **`sandbox` & `dangerously_skip_permissions`**: `sandbox` (`true` by default) passes `--sandbox` to `agy acp`. Keep `dangerously_skip_permissions` set to `false` unless you specifically need non-interactive tool auto-approval in a controlled workspace.
- **`auto_update` & `auto_update_interval_secs`**: When `auto_update` is `true` (default), AGY is updated automatically whenever no session is active; `auto_update_interval_secs` sets the check interval in seconds (default `3600`; set to `0` to disable auto updates).
- **Persistence**: All Antigravity CLI state (`~/.gemini/antigravity-cli`), keyring data, and the default `/data/workspace` directory are stored under `/data`, which Home Assistant preserves across app updates and restarts. Authenticate once in `/data/home` (via the console); each worker runs with an isolated `HOME` under `/data/home/.acpbox-workers/worker-<id>` and automatically copies auth credentials, keyrings, and CLI settings from `/data/home` so concurrent workers never collide on `mcp_config.json` or runtime databases.
