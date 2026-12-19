//! Configuration loaded from a YAML file and `ACPBOX_*` environment variables.

use std::collections::HashMap;
use std::env;
use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct AcpConfig {
    #[serde(default = "default_command")]
    pub command: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default = "default_workspace")]
    pub workspace: String,
    #[serde(default = "default_stderr")]
    pub stderr: String,
    #[serde(default)]
    pub stderr_pipe_split: bool,
}

fn default_command() -> Vec<String> {
    vec!["agy".into(), "acp".into()]
}
fn default_workspace() -> String {
    "./workspace".into()
}
fn default_stderr() -> String {
    "inherit".into()
}

impl Default for AcpConfig {
    fn default() -> Self {
        Self {
            command: default_command(),
            env: HashMap::new(),
            workspace: default_workspace(),
            stderr: default_stderr(),
            stderr_pipe_split: false,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct GatewayConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_workers")]
    pub workers: usize,
    #[serde(default = "default_max_workers")]
    pub max_workers: usize,
    #[serde(default = "default_threads")]
    pub threads: usize,
    #[serde(default = "default_session_ttl_secs")]
    pub session_ttl_secs: u64,
    #[serde(default = "default_turn_timeout_secs")]
    pub turn_timeout_secs: u64,
    #[serde(default = "default_mcp_timeout_secs")]
    pub mcp_timeout_secs: i64,
    #[serde(default = "default_max_sessions")]
    pub max_sessions: usize,
    #[serde(default = "default_auto_update")]
    pub auto_update: bool,
    #[serde(default = "default_auto_update_interval_secs")]
    pub auto_update_interval_secs: u64,
    #[serde(default)]
    pub auto_update_command: Vec<String>,
}

fn default_host() -> String {
    "0.0.0.0".into()
}
fn default_port() -> u16 {
    8080
}
fn default_workers() -> usize {
    1
}
fn default_max_workers() -> usize {
    8
}
fn default_threads() -> usize {
    1
}
fn default_session_ttl_secs() -> u64 {
    1800
}
fn default_turn_timeout_secs() -> u64 {
    300
}
fn default_mcp_timeout_secs() -> i64 {
    1800
}
fn default_max_sessions() -> usize {
    256
}
fn default_auto_update() -> bool {
    true
}
fn default_auto_update_interval_secs() -> u64 {
    3600
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            workers: default_workers(),
            max_workers: default_max_workers(),
            threads: default_threads(),
            session_ttl_secs: default_session_ttl_secs(),
            turn_timeout_secs: default_turn_timeout_secs(),
            mcp_timeout_secs: default_mcp_timeout_secs(),
            max_sessions: default_max_sessions(),
            auto_update: default_auto_update(),
            auto_update_interval_secs: default_auto_update_interval_secs(),
            auto_update_command: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub acp: AcpConfig,
    #[serde(default)]
    pub gateway: GatewayConfig,
}

fn resolved_config_path() -> Option<PathBuf> {
    for var in ["ACPBOX_CONFIG_PATH", "CONFIG_PATH"] {
        if let Ok(p) = env::var(var) {
            if !p.trim().is_empty() {
                return Some(PathBuf::from(p));
            }
        }
    }
    None
}

/// First non-empty env var among `names`, or None.
fn env_first(names: &[&str]) -> Option<String> {
    for n in names {
        if let Ok(v) = env::var(n) {
            if !v.trim().is_empty() {
                return Some(v);
            }
        }
    }
    None
}

fn parse_list(raw: &str) -> Result<Vec<String>> {
    if let Ok(v) = serde_json::from_str::<Vec<String>>(raw) {
        return Ok(v);
    }
    Ok(raw
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect())
}

fn parse_dict(raw: &str) -> Result<HashMap<String, String>> {
    serde_json::from_str(raw).context("ACPBOX_ACP_ENV must be a JSON object")
}

fn parse_bool(raw: &str) -> bool {
    let v = raw.trim().to_lowercase();
    matches!(v.as_str(), "1" | "true" | "yes" | "on")
}

impl Config {
    pub fn load() -> Result<Self> {
        let path = resolved_config_path();

        let (mut acp, mut gw) = if let Some(p) = &path {
            let text = std::fs::read_to_string(p)
                .with_context(|| format!("failed to read config file {}", p.display()))?;
            if text.trim().is_empty() {
                (AcpConfig::default(), GatewayConfig::default())
            } else {
                let file: ConfigFile = serde_yaml::from_str(&text)
                    .with_context(|| format!("invalid YAML in config file {}", p.display()))?;
                (
                    file.acp.unwrap_or_default(),
                    file.gateway.unwrap_or_default(),
                )
            }
        } else {
            (AcpConfig::default(), GatewayConfig::default())
        };

        // Environment overlay (takes precedence over YAML)
        if let Some(raw) = env_first(&["ACPBOX_ACP_COMMAND", "ACP_COMMAND"]) {
            acp.command = parse_list(&raw)?;
        }
        if let Some(raw) = env_first(&["ACPBOX_ACP_ENV", "ACP_ENV"]) {
            acp.env = parse_dict(&raw)?;
        }
        if let Some(v) = env_first(&["ACPBOX_ACP_WORKSPACE", "ACP_WORKSPACE"]) {
            acp.workspace = v;
        }
        if let Some(v) = env_first(&["ACPBOX_ACP_STDERR", "ACP_STDERR"]) {
            acp.stderr = v.trim().to_lowercase();
        }
        if let Some(v) = env_first(&["ACPBOX_ACP_STDERR_PIPE_SPLIT", "ACP_STDERR_PIPE_SPLIT"]) {
            acp.stderr_pipe_split = parse_bool(&v);
        }
        if let Some(v) = env_first(&["ACPBOX_GATEWAY_HOST", "GATEWAY_HOST"]) {
            gw.host = v;
        }
        if let Some(v) = env_first(&["ACPBOX_GATEWAY_PORT", "GATEWAY_PORT"]) {
            gw.port = v
                .parse()
                .context("ACPBOX_GATEWAY_PORT must be an integer")?;
        }
        if let Some(v) = env_first(&["ACPBOX_GATEWAY_WORKERS", "GATEWAY_WORKERS"]) {
            gw.workers = v
                .parse()
                .context("ACPBOX_GATEWAY_WORKERS must be an integer")?;
        }
        if let Some(v) = env_first(&["ACPBOX_MAX_WORKERS", "MAX_WORKERS"]) {
            gw.max_workers = v.parse().context("ACPBOX_MAX_WORKERS must be an integer")?;
        }
        if let Some(v) = env_first(&["ACPBOX_GATEWAY_THREADS", "GATEWAY_THREADS"]) {
            gw.threads = v
                .parse()
                .context("ACPBOX_GATEWAY_THREADS must be an integer")?;
        }
        if let Some(v) = env_first(&["ACPBOX_SESSION_TTL_SECS", "SESSION_TTL_SECS"]) {
            gw.session_ttl_secs = v
                .parse()
                .context("ACPBOX_SESSION_TTL_SECS must be an integer")?;
        }
        if let Some(v) = env_first(&["ACPBOX_TURN_TIMEOUT_SECS", "TURN_TIMEOUT_SECS"]) {
            gw.turn_timeout_secs = v
                .parse()
                .context("ACPBOX_TURN_TIMEOUT_SECS must be an integer")?;
        }
        if let Some(v) = env_first(&["ACPBOX_MCP_TIMEOUT_SECS", "MCP_TIMEOUT_SECS"]) {
            gw.mcp_timeout_secs = v
                .parse()
                .context("ACPBOX_MCP_TIMEOUT_SECS must be an integer")?;
        }
        if let Some(v) = env_first(&["ACPBOX_MAX_SESSIONS", "MAX_SESSIONS"]) {
            gw.max_sessions = v
                .parse()
                .context("ACPBOX_MAX_SESSIONS must be an integer")?;
        }
        if let Some(v) = env_first(&["ACPBOX_AUTO_UPDATE"]) {
            gw.auto_update = parse_bool(&v);
        }
        if let Some(v) = env_first(&["ACPBOX_AUTO_UPDATE_INTERVAL_SECS"]) {
            gw.auto_update_interval_secs = v
                .parse()
                .context("ACPBOX_AUTO_UPDATE_INTERVAL_SECS must be an integer")?;
        }
        if let Some(v) = env_first(&["ACPBOX_AUTO_UPDATE_COMMAND"]) {
            gw.auto_update_command = parse_list(&v)?;
        }

        if gw.workers < 1 {
            gw.workers = 1;
        }
        if gw.max_workers < gw.workers {
            gw.max_workers = gw.workers;
        }
        if gw.max_sessions < 1 {
            gw.max_sessions = 1;
        }
        if gw.turn_timeout_secs < 1 {
            gw.turn_timeout_secs = 1;
        }
        if gw.mcp_timeout_secs == 0 {
            gw.mcp_timeout_secs = default_mcp_timeout_secs();
        }

        Ok(Config { acp, gateway: gw })
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct ConfigFile {
    acp: Option<AcpConfig>,
    gateway: Option<GatewayConfig>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_yaml_and_env_parsing() {
        // Defaults
        let cfg = GatewayConfig::default();
        assert!(cfg.auto_update);
        assert_eq!(cfg.auto_update_interval_secs, 3600);
        assert!(cfg.auto_update_command.is_empty());

        // YAML parsing (full config shape via ConfigFile)
        let text = "gateway:\n  auto_update: false\n  auto_update_interval_secs: 120\n  auto_update_command: [\"agy\", \"update\", \"--force\"]\n";
        let file: ConfigFile = serde_yaml::from_str(text).unwrap();
        let gw = file.gateway.unwrap_or_default();
        assert!(!gw.auto_update);
        assert_eq!(gw.auto_update_interval_secs, 120);
        assert_eq!(gw.auto_update_command, vec!["agy", "update", "--force"]);

        // Environment overrides
        env::remove_var("ACPBOX_CONFIG_PATH");
        env::remove_var("CONFIG_PATH");
        env::set_var("ACPBOX_AUTO_UPDATE", "yes");
        env::set_var("ACPBOX_AUTO_UPDATE_INTERVAL_SECS", "60");
        env::set_var("ACPBOX_AUTO_UPDATE_COMMAND", "agy,update");
        let cfg = Config::load().unwrap();
        assert!(cfg.gateway.auto_update);
        assert_eq!(cfg.gateway.auto_update_interval_secs, 60);
        assert_eq!(cfg.gateway.auto_update_command, vec!["agy", "update"]);

        // Explicit false and JSON array command via env
        env::set_var("ACPBOX_AUTO_UPDATE", "off");
        env::set_var("ACPBOX_AUTO_UPDATE_INTERVAL_SECS", "0");
        env::set_var("ACPBOX_AUTO_UPDATE_COMMAND", "[\"agy\", \"update\"]");
        let cfg = Config::load().unwrap();
        assert!(!cfg.gateway.auto_update);
        assert_eq!(cfg.gateway.auto_update_interval_secs, 0);
        assert_eq!(cfg.gateway.auto_update_command, vec!["agy", "update"]);

        env::remove_var("ACPBOX_AUTO_UPDATE");
        env::remove_var("ACPBOX_AUTO_UPDATE_INTERVAL_SECS");
        env::remove_var("ACPBOX_AUTO_UPDATE_COMMAND");
    }
}
