# ACPBox for Home Assistant

Home Assistant App (Add-on) repository that runs [ACPBox](https://github.com/EvilFreelancer/acpbox) configured with the [Google Antigravity CLI](https://antigravity.google) (`agy acp`), exposing an **OpenAI-compatible HTTP API** (`/v1/models`, `/v1/chat/completions`, `/v1/responses`) for Home Assistant.

## Standalone (podman on Fedora)

You can also run ACPBox **without Home Assistant** — see [`standalone/README.md`](standalone/README.md). It uses the same image stack with `podman build` + `podman-compose`, persistent `/data` volume, and the same `oauth` / `gemini_api_key` / `adc` modes.

## Installation (Home Assistant App)

1. In Home Assistant, open **Settings** → **Apps** (or **Add-ons**) → **App Store** (or **Add-on Store**).
2. Click the three-dots menu (**⋮**) in the top right → **Repositories**.
3. Add this repository URL:
   ```text
   https://github.com/geNAZt/ha-acpbox
   ```
4. Find **ACPBox (Google Antigravity)** in the store and click **Install**.

## Authentication Modes

The app supports three authentication modes via the `auth_mode` option:

- **`oauth`** *(default)*: Authenticate with your Google Account (Free / Pro / Ultra / Business) via the built-in **Open Web UI** (Home Assistant Ingress) terminal (`agy acp --login`). Credentials persist across restarts in `/data`.
- **`gemini_api_key`**: Provide a Gemini API key from [Google AI Studio](https://aistudio.google.com/app/api-keys) in the app configuration (`gemini_api_key`). The app automatically configures `"modelProvider": "gemini"` in Antigravity CLI settings.
- **`adc`**: Authenticate using Google Cloud Application Default Credentials (`application_default_credentials.json`) placed in the app's config directory (`/addon_configs/<slug>/`).

## Connecting Home Assistant

Point any OpenAI-compatible Home Assistant integration (such as **Extended OpenAI Conversation** or custom OpenAI-compatible conversation agents) at:

- **Base URL:** `http://<addon-hostname>:8080/v1` (check the app's **Info** tab for its hostname, or `http://<home-assistant-ip>:8080/v1`)
- **API Key:** any non-empty placeholder string (e.g. `acpbox`), unless your integration does not require one

> See [`acpbox/DOCS.md`](acpbox/DOCS.md) for full configuration details, Ingress setup, and troubleshooting.
