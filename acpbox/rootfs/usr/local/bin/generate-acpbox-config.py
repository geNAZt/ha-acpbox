#!/usr/bin/env python3
"""Generate ACPBox configuration and Antigravity CLI settings from Home Assistant options."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml


def load_json_file(path: Path) -> dict[str, Any]:
    """Load a JSON file as a dict, returning {} if missing or empty."""
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def update_agy_settings(settings_path: Path, auth_mode: str) -> None:
    """Update Antigravity CLI settings.json while preserving unrelated keys."""
    settings = load_json_file(settings_path)
    if auth_mode == "gemini_api_key":
        settings["modelProvider"] = "gemini"
    else:
        settings.pop("modelProvider", None)

    settings_path.write_text(
        json.dumps(settings, indent=2) + "\n",
        encoding="utf-8",
    )


def build_acp_command(options: dict[str, Any]) -> list[str]:
    """Build the agy acp command line from Home Assistant app options."""
    cmd = ["/usr/local/bin/agy", "acp"]

    if options.get("sandbox", True):
        cmd.append("--sandbox")
    if options.get("dangerously_skip_permissions", False):
        cmd.append("--dangerously-skip-permissions")
    if options.get("disable_telemetry", False):
        cmd.append("--disable-telemetry")

    agent = str(options.get("agent") or "").strip()
    if agent:
        cmd.extend(["--agent", agent])

    extra_args = options.get("extra_agy_args") or []
    for arg in extra_args:
        arg_str = str(arg).strip()
        if arg_str:
            cmd.append(arg_str)

    return cmd


def build_acp_env(options: dict[str, Any], home_dir: Path, run_dir: Path) -> dict[str, str]:
    """Build environment variables for the agy acp subprocess."""
    auth_mode = str(options.get("auth_mode") or "oauth").strip()
    env: dict[str, str] = {
        "HOME": str(home_dir),
        "DBUS_SESSION_BUS_ADDRESS": f"unix:path={run_dir / 'dbus.sock'}",
    }

    if auth_mode == "gemini_api_key":
        api_key = str(options.get("gemini_api_key") or "").strip()
        if api_key:
            env["GEMINI_API_KEY"] = api_key
        else:
            print(
                "WARNING: auth_mode is 'gemini_api_key' but 'gemini_api_key' is empty.",
                file=sys.stderr,
            )
        base_url = str(options.get("google_gemini_base_url") or "").strip()
        if base_url:
            env["GOOGLE_GEMINI_BASE_URL"] = base_url

    elif auth_mode == "adc":
        env["AGY_ADC_AUTH"] = "true"
        creds_file = str(options.get("adc_credentials_file") or "").strip()
        if creds_file:
            env["GOOGLE_APPLICATION_CREDENTIALS"] = creds_file
            if not Path(creds_file).exists():
                print(
                    f"WARNING: ADC credentials file not found at '{creds_file}'.",
                    file=sys.stderr,
                )
        project = str(options.get("google_cloud_project") or "").strip()
        if project:
            env["GOOGLE_CLOUD_QUOTA_PROJECT"] = project
            env["GOOGLE_CLOUD_PROJECT"] = project
        location = str(options.get("google_cloud_location") or "").strip()
        if location:
            env["GOOGLE_CLOUD_LOCATION"] = location

    for item in options.get("extra_env") or []:
        entry = str(item)
        if "=" not in entry:
            if entry.strip():
                print(
                    f"WARNING: Ignoring invalid extra_env entry without '=': {entry!r}",
                    file=sys.stderr,
                )
            continue
        key, value = entry.split("=", 1)
        key = key.strip()
        if key:
            env[key] = value

    return env


def generate_config(data_dir: Path, options_path: Path) -> Path:
    """Create persistent directories, update agy settings, and write acpbox-config.yaml."""
    options = load_json_file(options_path)

    home_dir = data_dir / "home"
    agy_config_dir = home_dir / ".gemini" / "antigravity-cli"
    keyrings_dir = home_dir / ".local" / "share" / "keyrings"
    run_dir = data_dir / "run"

    workspace_raw = str(options.get("workspace") or "").strip() or str(data_dir / "workspace")
    workspace_dir = Path(workspace_raw)

    for directory in (home_dir, agy_config_dir, keyrings_dir, run_dir, workspace_dir):
        directory.mkdir(parents=True, exist_ok=True)

    auth_mode = str(options.get("auth_mode") or "oauth").strip()
    update_agy_settings(agy_config_dir / "settings.json", auth_mode)

    workers_raw = options.get("workers", 1)
    try:
        workers = max(1, int(workers_raw))
    except (TypeError, ValueError):
        workers = 1

    max_workers_raw = options.get("max_workers", 8)
    try:
        max_workers = max(workers, int(max_workers_raw))
    except (TypeError, ValueError):
        max_workers = max(workers, 8)

    acp_stderr = str(options.get("acp_stderr") or "inherit").strip().lower()
    if acp_stderr not in {"inherit", "pipe", "devnull"}:
        acp_stderr = "inherit"

    mcp_timeout_raw = options.get("mcp_timeout_secs", 1800)
    try:
        mcp_timeout_secs = int(mcp_timeout_raw)
    except (TypeError, ValueError):
        mcp_timeout_secs = 1800
    if mcp_timeout_secs == 0:
        mcp_timeout_secs = 1800

    auto_update_raw = options.get("auto_update", True)
    if isinstance(auto_update_raw, str):
        auto_update = auto_update_raw.strip().lower() in {"1", "true", "yes", "on"}
    else:
        auto_update = bool(auto_update_raw)

    auto_update_interval_raw = options.get("auto_update_interval_secs", 3600)
    try:
        auto_update_interval_secs = max(0, int(auto_update_interval_raw))
    except (TypeError, ValueError):
        auto_update_interval_secs = 3600

    acpbox_config = {
        "acp": {
            "command": build_acp_command(options),
            "env": build_acp_env(options, home_dir, run_dir),
            "workspace": str(workspace_dir),
            "stderr": acp_stderr,
        },
        "gateway": {
            "host": "0.0.0.0",
            "port": 8080,
            "workers": workers,
            "max_workers": max_workers,
            "threads": 1,
            "mcp_timeout_secs": mcp_timeout_secs,
            "auto_update": auto_update,
            "auto_update_interval_secs": auto_update_interval_secs,
        },
    }

    output_path = data_dir / "acpbox-config.yaml"
    output_path.write_text(
        yaml.safe_dump(acpbox_config, sort_keys=False),
        encoding="utf-8",
    )
    return output_path


def main() -> int:
    data_dir = Path(os.environ.get("ACPBOX_HA_DATA_DIR", "/data"))
    options_path = Path(os.environ.get("ACPBOX_HA_OPTIONS_PATH", str(data_dir / "options.json")))
    generate_config(data_dir=data_dir, options_path=options_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
