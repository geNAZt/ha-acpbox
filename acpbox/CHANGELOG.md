# Changelog

## 0.1.0

- Initial release of the ACPBox (Google Antigravity) Home Assistant App.
- Packages `acpbox` (from PyPI) and Google Antigravity CLI (`agy`) on Debian Bookworm (`amd64` and `aarch64`).
- Supports `oauth` (interactive `agy acp --login` via Ingress Web UI with D-Bus + GNOME Keyring), `gemini_api_key`, and `adc` authentication modes.
- Exposes OpenAI-compatible HTTP API on port `8080` and management console via Home Assistant Ingress.
