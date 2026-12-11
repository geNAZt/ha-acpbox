#!/bin/bash
set -euo pipefail

# ---- Configuration -------------------------------------------------------
DATA_DIR="${ACPBOX_DATA_DIR:-/data}"
OPTIONS_PATH="${ACPBOX_OPTIONS_PATH:-${DATA_DIR}/options.json}"
export HOME="${HOME:-${DATA_DIR}/home}"
export DBUS_SESSION_BUS_ADDRESS="unix:path=${DATA_DIR}/run/dbus.sock"
export ACPBOX_HA_DATA_DIR="${DATA_DIR}"
export ACPBOX_HA_OPTIONS_PATH="${OPTIONS_PATH}"
export PYTHONPATH="/usr/local/lib/ha-acpbox:${PYTHONPATH:-}"
export ACPBOX_CONFIG_PATH="${ACPBOX_CONFIG_PATH:-${DATA_DIR}/acpbox-config.yaml}"

# Default options file (OAuth mode, as requested) ---------------------------
if [ ! -f "${OPTIONS_PATH}" ]; then
    mkdir -p "$(dirname "${OPTIONS_PATH}")"
    cat > "${OPTIONS_PATH}" << 'JSON'
{
  "auth_mode": "oauth",
  "workers": 1,
  "workspace": "/data/workspace",
  "sandbox": true,
  "dangerously_skip_permissions": false,
  "disable_telemetry": false,
  "acp_stderr": "inherit",
  "extra_agy_args": [],
  "extra_env": []
}
JSON
    echo "[standalone] Wrote default ${OPTIONS_PATH} (auth_mode=oauth)"
fi

# ---- Generate ACPBox config ------------------------------------------------
/opt/acpbox-venv/bin/python3 /usr/local/bin/generate-acpbox-config.py

# ---- D-Bus session daemon (for headless GNOME Keyring) --------------------
mkdir -p "${DATA_DIR}/run"
rm -f "${DATA_DIR}/run/dbus.sock"
dbus-daemon --session --address="${DBUS_SESSION_BUS_ADDRESS}" --nofork &
DBUS_PID=$!

# Wait for socket
for _ in $(seq 1 50); do
    [ -S "${DATA_DIR}/run/dbus.sock" ] && break
    sleep 0.2
done

# ---- Unlock GNOME Keyring (headless OAuth credentials) ---------------------
if [ -S "${DATA_DIR}/run/dbus.sock" ]; then
    if printf '\n' | gnome-keyring-daemon --replace --daemonize --unlock --components=secrets >/dev/null 2>&1; then
        echo "[standalone] GNOME Keyring unlocked"
    else
        echo "[standalone] WARNING: could not unlock GNOME Keyring (OAuth may fail)" >&2
    fi
else
    echo "[standalone] WARNING: D-Bus socket missing; keyring unlock skipped" >&2
fi

# ---- Optional web console (ttyd) -------------------------------------------
TTYD_ENABLED="${ACPBOX_TTYD:-auto}"
TTYD_PORT="${ACPBOX_TTYD_PORT:-7681}"
if [ "${TTYD_ENABLED}" != "off" ]; then
    WRITABLE_FLAG=""
    if ttyd --help 2>&1 | grep -q -- '--writable'; then
        WRITABLE_FLAG="-W"
    fi
    # shellcheck disable=SC2086
    ttyd ${WRITABLE_FLAG} -p "${TTYD_PORT}" /usr/local/bin/acpbox-console &
    TTYD_PID=$!
    echo "[standalone] Web console on port ${TTYD_PORT} (login: agy acp --login)"
fi

echo "[standalone] ACPBox listening on 0.0.0.0:8080"

cleanup() {
    [ -n "${TTYD_PID:-}" ] && kill "${TTYD_PID}" 2>/dev/null || true
    kill "${DBUS_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# ---- Run ACPBox (foreground) ----------------------------------------------
exec /opt/acpbox-venv/bin/python3 -m acpbox_server
