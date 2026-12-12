# Standalone ACPBox (Google Antigravity) image for podman on Fedora.
# Build context: repository root (see compose.yaml).
FROM fedora:41 AS gateway-builder
RUN dnf install -y cargo rust && dnf clean all
WORKDIR /build
COPY acpbox/gateway/Cargo.toml acpbox/gateway/Cargo.lock ./
COPY acpbox/gateway/src ./src
RUN cargo build --release --locked --bin acpbox-gateway

FROM fedora:41

ENV HOME=/data/home \
    TTYD_VERSION=1.7.7

# System dependencies: D-Bus + GNOME Keyring for headless OAuth, Python + PyYAML, CLI tools.
RUN dnf install -y \
      bash \
      ca-certificates \
      curl \
      dbus \
      dbus-daemon \
      gnome-keyring \
      jq \
      python3 \
      python3-pyyaml \
 && dnf clean all

# Install ttyd static binary for the web console (interactive OAuth login)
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

# Reuse the Home Assistant rootfs scripts (single source of truth)
COPY acpbox/rootfs/usr/local/bin/generate-acpbox-config.py /usr/local/bin/generate-acpbox-config.py
COPY acpbox/rootfs/usr/local/bin/acpbox-console /usr/local/bin/acpbox-console
COPY standalone/entrypoint.sh /usr/local/bin/standalone-entrypoint.sh

RUN chmod a+x \
      /usr/local/bin/acpbox-gateway \
      /usr/local/bin/generate-acpbox-config.py \
      /usr/local/bin/acpbox-console \
      /usr/local/bin/standalone-entrypoint.sh

WORKDIR /data

EXPOSE 8080 7681

ENTRYPOINT ["/usr/local/bin/standalone-entrypoint.sh"]
