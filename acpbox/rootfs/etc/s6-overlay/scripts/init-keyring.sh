#!/command/with-contenv bashio
set -u

export HOME="/data/home"
export DBUS_SESSION_BUS_ADDRESS="unix:path=/data/run/dbus.sock"

SOCK_PATH="/data/run/dbus.sock"
for _ in $(seq 1 25); do
    if [ -S "${SOCK_PATH}" ]; then
        break
    fi
    sleep 0.2
done

if [ ! -S "${SOCK_PATH}" ]; then
    bashio::log.warning "D-Bus socket ${SOCK_PATH} not ready; skipping GNOME Keyring unlock."
    exit 0
fi

if ! printf '\n' | gnome-keyring-daemon --replace --daemonize --unlock --components=secrets >/dev/null 2>&1; then
    bashio::log.warning "Could not unlock GNOME Keyring daemon (OAuth keyring storage may be unavailable)."
else
    bashio::log.info "GNOME Keyring unlocked for headless Antigravity CLI credentials."
fi
