ARG BUILD_FROM=ghcr.io/home-assistant/amd64-base-debian:bookworm
FROM $BUILD_FROM

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME="/data/home" \
    TTYD_VERSION="1.7.7"

# Install system dependencies: Python, D-Bus + GNOME Keyring for headless OAuth,
# and CLI utilities.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash \
      ca-certificates \
      curl \
      dbus \
      dbus-x11 \
      gnome-keyring \
      jq \
      libsecret-1-0 \
      netcat-openbsd \
      python3 \
      python3-pip \
      python3-venv \
 && rm -rf /var/lib/apt/lists/*

# Install ttyd static binary for Home Assistant Ingress console
RUN arch="$(uname -m)" \
 && case "${arch}" in \
      x86_64|aarch64) ttyd_bin="ttyd.${arch}" ;; \
      *) echo "Unsupported architecture for ttyd: ${arch}" >&2; exit 1 ;; \
    esac \
 && tmpdir="$(mktemp -d)" \
 && curl -fsSL -o "${tmpdir}/SHA256SUMS" "https://github.com/tsl0922/ttyd/releases/download/${TTYD_VERSION}/SHA256SUMS" \
 && curl -fsSL -o "${tmpdir}/${ttyd_bin}" "https://github.com/tsl0922/ttyd/releases/download/${TTYD_VERSION}/${ttyd_bin}" \
 && (cd "${tmpdir}" && grep " ${ttyd_bin}\$" SHA256SUMS | sha256sum -c -) \
 && install -m 0755 "${tmpdir}/${ttyd_bin}" /usr/local/bin/ttyd \
 && rm -rf "${tmpdir}" \
 && /usr/local/bin/ttyd --version

# Install ACPBox in an isolated virtual environment (pin agent-client-protocol<1.0 for acpbox 0.2.x compatibility)
RUN python3 -m venv /opt/acpbox-venv \
 && /opt/acpbox-venv/bin/pip install --no-cache-dir acpbox "agent-client-protocol<1.0" pyyaml \
 && /opt/acpbox-venv/bin/python3 -c "import acpbox.main"

# Install Google Antigravity CLI (agy) into /usr/local/bin
RUN curl -fsSL https://antigravity.google/cli/install.sh | bash -s -- -d /usr/local/bin \
 && chmod +x /usr/local/bin/agy \
 && /usr/local/bin/agy --version \
 && rm -rf /root/.cache

# Copy root filesystem overlay (s6-overlay services & runtime scripts)
COPY rootfs /

# Ensure all scripts and s6 service executables have executable permissions
RUN chmod a+x \
      /usr/local/bin/generate-acpbox-config.py \
      /usr/local/bin/acpbox-console \
      /etc/s6-overlay/scripts/init-acpbox.sh \
      /etc/s6-overlay/scripts/init-keyring.sh \
      /etc/s6-overlay/s6-rc.d/dbus/run \
      /etc/s6-overlay/s6-rc.d/acpbox/run \
      /etc/s6-overlay/s6-rc.d/ttyd/run

WORKDIR /data
