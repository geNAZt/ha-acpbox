ARG BUILD_FROM=ghcr.io/home-assistant/amd64-base-debian:bookworm

FROM rust:1-bookworm AS gateway-builder
WORKDIR /build
COPY gateway/Cargo.toml gateway/Cargo.lock ./
COPY gateway/src ./src
RUN cargo build --release --locked --bin acpbox-gateway

FROM $BUILD_FROM

ENV DEBIAN_FRONTEND=noninteractive \
    HOME="/data/home" \
    TTYD_VERSION="1.7.7"

# Install system dependencies: D-Bus + GNOME Keyring for headless OAuth,
# Python + PyYAML for config generation, and CLI utilities.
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
      python3-yaml \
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

# Install Google Antigravity CLI (agy) into /usr/local/bin
RUN curl -fsSL https://antigravity.google/cli/install.sh | bash -s -- -d /usr/local/bin \
 && chmod +x /usr/local/bin/agy \
 && /usr/local/bin/agy --version \
 && rm -rf /root/.cache

# Install compiled Rust ACPBox gateway binary
COPY --from=gateway-builder /build/target/release/acpbox-gateway /usr/local/bin/acpbox-gateway

# Copy root filesystem overlay (s6-overlay services & runtime scripts)
COPY rootfs /

# Ensure all scripts and s6 service executables have executable permissions
RUN chmod a+x \
      /usr/local/bin/acpbox-gateway \
      /usr/local/bin/generate-acpbox-config.py \
      /usr/local/bin/acpbox-console \
      /etc/s6-overlay/scripts/init-acpbox.sh \
      /etc/s6-overlay/scripts/init-keyring.sh \
      /etc/s6-overlay/s6-rc.d/dbus/run \
      /etc/s6-overlay/s6-rc.d/acpbox/run \
      /etc/s6-overlay/s6-rc.d/ttyd/run

WORKDIR /data
