#!/command/with-contenv bashio
set -euo pipefail

bashio::log.info "Generating ACPBox configuration from app options..."
/opt/acpbox-venv/bin/python3 /usr/local/bin/generate-acpbox-config.py

AUTH_MODE="$(bashio::config 'auth_mode')"
WORKERS="$(bashio::config 'workers')"
WORKSPACE="$(bashio::config 'workspace')"
bashio::log.info "ACPBox configured (auth_mode=${AUTH_MODE}, workers=${WORKERS}, workspace=${WORKSPACE})"
