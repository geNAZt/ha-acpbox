//! Multiplexed async ACP agent subprocess client speaking JSON-RPC 2.0 over stdio.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot, Mutex as AsyncMutex};

use crate::config::AcpConfig;

#[derive(Debug, Clone, Default)]
pub struct AgentCapabilities {
    pub mcp_http: bool,
    pub session_close: bool,
    pub session_load: bool,
    pub session_resume: bool,
    pub session_fork: bool,
    pub session_list: bool,
    pub session_additional_directories: bool,
    pub auth_logout: bool,
    pub prompt_image: bool,
    pub prompt_audio: bool,
    pub prompt_embedded_context: bool,
    pub antigravity_system_prompt_append: bool,
    pub antigravity_turn_usage: bool,
    pub antigravity_tier: bool,
    pub antigravity_auto_review: bool,
}

impl AgentCapabilities {
    pub fn from_init_result(result: &Value) -> Self {
        let caps = result
            .get("agentCapabilities")
            .or_else(|| result.get("agent_capabilities"))
            .unwrap_or(&Value::Null);
        let mcp_http = caps
            .get("mcpCapabilities")
            .or_else(|| caps.get("mcp_capabilities"))
            .and_then(|m| m.get("http"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let session_caps = caps
            .get("sessionCapabilities")
            .or_else(|| caps.get("session_capabilities"));
        let session_close = session_caps.and_then(|s| s.get("close")).is_some();
        let session_load = caps
            .get("loadSession")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || caps
                .get("load_session")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            || session_caps.and_then(|sc| sc.get("load")).is_some();
        let session_resume = session_caps.and_then(|sc| sc.get("resume")).is_some();
        let session_fork = session_caps.and_then(|sc| sc.get("fork")).is_some();
        let session_list = session_caps.and_then(|sc| sc.get("list")).is_some();
        let session_additional_directories = session_caps
            .and_then(|sc| {
                sc.get("additionalDirectories")
                    .or_else(|| sc.get("additional_directories"))
            })
            .is_some();
        let auth_logout = caps
            .get("auth")
            .or_else(|| result.get("auth"))
            .and_then(|a| a.get("logout"))
            .is_some();
        let prompt_caps = caps
            .get("promptCapabilities")
            .or_else(|| caps.get("prompt_capabilities"));
        let prompt_image = prompt_caps
            .and_then(|p| p.get("image"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let prompt_audio = prompt_caps
            .and_then(|p| p.get("audio"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let prompt_embedded_context = prompt_caps
            .and_then(|p| {
                p.get("embeddedContext")
                    .or_else(|| p.get("embedded_context"))
            })
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let antigravity = caps
            .get("_meta")
            .and_then(|m| m.get("antigravity"))
            .or_else(|| result.get("_meta").and_then(|m| m.get("antigravity")))
            .unwrap_or(&Value::Null);
        let antigravity_system_prompt_append = antigravity
            .get("systemPrompt")
            .or_else(|| antigravity.get("system_prompt"))
            .and_then(|sp| sp.get("append"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let antigravity_turn_usage = antigravity
            .get("turnUsage")
            .or_else(|| antigravity.get("turn_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let antigravity_tier = antigravity
            .get("tier")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let antigravity_auto_review = antigravity
            .get("autoReview")
            .or_else(|| antigravity.get("auto_review"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Self {
            mcp_http,
            session_close,
            session_load,
            session_resume,
            session_fork,
            session_list,
            session_additional_directories,
            auth_logout,
            prompt_image,
            prompt_audio,
            prompt_embedded_context,
            antigravity_system_prompt_append,
            antigravity_turn_usage,
            antigravity_tier,
            antigravity_auto_review,
        }
    }
}

const EFFORT_SUFFIXES: &[&str] = &[
    "-xhigh", "-high", "-medium", "-low", "-minimal", "-none", "-max",
];

/// Strips a single trailing reasoning-effort suffix (case-insensitive) from a model id.
/// Returns the original `model_id` if no recognized suffix is found or if stripping
/// would leave an empty prefix.
fn strip_reasoning_effort_suffix(model_id: &str) -> &str {
    for suffix in EFFORT_SUFFIXES {
        if model_id.len() > suffix.len()
            && model_id[model_id.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
        {
            return &model_id[..model_id.len() - suffix.len()];
        }
    }
    model_id
}

#[derive(Debug, Clone, Default)]
pub struct SessionMeta {
    pub available_models: Vec<String>,
    pub config_model_id: Option<String>,
    pub config_model_values: Vec<String>,
    pub available_modes: Vec<String>,
    pub thought_level_config_id: Option<String>,
    pub thought_level_options: Vec<String>,
    pub tier: Option<Value>,
}

impl SessionMeta {
    pub fn from_new_result(result: &Value) -> Self {
        let mut available_models = Vec::new();
        let mut config_model_id = None;
        let mut config_model_values = Vec::new();
        let mut available_modes = Vec::new();
        let mut thought_level_config_id = None;
        let mut thought_level_options = Vec::new();

        if let Some(arr) = result
            .get("models")
            .and_then(|v| v.get("availableModels"))
            .and_then(Value::as_array)
        {
            for item in arr {
                if let Some(id) = item.get("modelId").and_then(Value::as_str) {
                    available_models.push(id.to_string());
                }
            }
        }

        if let Some(opts) = result.get("configOptions").and_then(Value::as_array) {
            let mut model_seen = false;
            for opt in opts {
                let opt_id = opt.get("id").and_then(Value::as_str);
                let category = opt.get("category").and_then(Value::as_str);
                let is_model = category == Some("model") || opt_id == Some("model");
                let is_thought_level =
                    category == Some("thought_level") || opt_id == Some("thought_level");
                if is_model && !model_seen {
                    model_seen = true;
                    if let Some(id) = opt_id {
                        config_model_id = Some(id.to_string());
                    }
                    if let Some(options) = opt.get("options").and_then(Value::as_array) {
                        for choice in options {
                            if let Some(v) = choice.get("value").and_then(Value::as_str) {
                                config_model_values.push(v.to_string());
                            }
                        }
                    }
                }
                if is_thought_level && thought_level_config_id.is_none() {
                    if let Some(id) = opt_id {
                        thought_level_config_id = Some(id.to_string());
                    }
                    if let Some(options) = opt.get("options").and_then(Value::as_array) {
                        for choice in options {
                            if let Some(v) = choice.get("value").and_then(Value::as_str) {
                                thought_level_options.push(v.to_string());
                            }
                        }
                    }
                }
            }
        }

        if let Some(arr) = result
            .get("modes")
            .and_then(|v| v.get("availableModes"))
            .and_then(Value::as_array)
        {
            for item in arr {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    available_modes.push(id.to_string());
                }
            }
        }

        let tier = result
            .get("_meta")
            .and_then(|m| m.get("antigravity"))
            .and_then(|a| a.get("tier"))
            .cloned();

        Self {
            available_models,
            config_model_id,
            config_model_values,
            available_modes,
            thought_level_config_id,
            thought_level_options,
            tier,
        }
    }

    /// Best non-empty list of model identifiers exposed by the agent,
    /// with reasoning-effort suffixes stripped and duplicates removed.
    pub fn catalog_models(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();

        if !self.config_model_values.is_empty() {
            for v in &self.config_model_values {
                let stripped = strip_reasoning_effort_suffix(v).to_string();
                if seen.insert(stripped.clone()) {
                    out.push(stripped);
                }
            }
        } else if !self.available_models.is_empty() {
            for v in &self.available_models {
                let stripped = strip_reasoning_effort_suffix(v).to_string();
                if seen.insert(stripped.clone()) {
                    out.push(stripped);
                }
            }
        } else {
            return self.available_modes.clone();
        }

        out
    }
}

/// Parsed token usage from an ACP notification or RPC result.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AcpUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
    pub cached_read_tokens: u64,
    pub cached_write_tokens: u64,
    pub context_used: Option<u64>,
    pub context_size: Option<u64>,
}

#[derive(Debug, Clone)]
pub enum AcpSessionUpdate {
    AgentMessageChunk(String),
    AgentThoughtChunk(String),
    UsageUpdate {
        used: u64,
        size: u64,
        input_tokens: Option<u64>,
        output_tokens: Option<u64>,
        total_tokens: Option<u64>,
        cached_read_tokens: Option<u64>,
        cached_write_tokens: Option<u64>,
    },
    Other(Value),
}

type PendingMap = StdMutex<HashMap<u64, oneshot::Sender<Result<Value>>>>;
type SessionMap = StdMutex<HashMap<String, mpsc::UnboundedSender<AcpSessionUpdate>>>;

/// Cancellation guard that cleans up an unclaimed pending RPC entry if the
/// caller's future is dropped (e.g. on timeout or client disconnect).
struct PendingGuard<'a> {
    pending: &'a PendingMap,
    id: u64,
    armed: bool,
}

impl Drop for PendingGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            if let Ok(mut map) = self.pending.lock() {
                map.remove(&self.id);
            }
        }
    }
}

/// Multiplexed ACP stdio subprocess handle.
///
/// Multiple sessions and control RPCs (`session/new`, `session/prompt`,
/// `session/close`, `session/cancel`) can safely execute concurrently over
/// the same stdio connection without blocking one another when a session's
/// `session/prompt` is suspended waiting for an OpenAI client tool result.
pub struct AcpAgent {
    child: AsyncMutex<Child>,
    stdin: Arc<AsyncMutex<ChildStdin>>,
    pending: Arc<PendingMap>,
    sessions: Arc<SessionMap>,
    next_id: AtomicU64,
    dead: Arc<AtomicBool>,
    workspace: PathBuf,
    capabilities: AgentCapabilities,
}

fn shellexpand_tilde(p: &str) -> Result<PathBuf> {
    let p = p.trim();
    if let Some(rest) = p.strip_prefix('~') {
        let home = std::env::var("HOME").context("HOME not set")?;
        return Ok(PathBuf::from(home).join(rest.trim_start_matches('/')));
    }
    Ok(PathBuf::from(p))
}

impl AcpAgent {
    pub async fn start(config: &AcpConfig) -> Result<Arc<Self>> {
        if config.command.is_empty() {
            return Err(anyhow!("ACP command cannot be empty"));
        }

        let mut cmd = Command::new(&config.command[0]);
        for arg in &config.command[1..] {
            cmd.arg(arg);
        }
        cmd.kill_on_drop(true);

        let workspace = shellexpand_tilde(&config.workspace)?;
        std::fs::create_dir_all(&workspace)
            .with_context(|| format!("failed to create workspace {}", workspace.display()))?;
        cmd.current_dir(&workspace);

        for (k, v) in &config.env {
            cmd.env(k, v);
        }
        cmd.stdin(std::process::Stdio::piped());
        cmd.stdout(std::process::Stdio::piped());
        match config.stderr.as_str() {
            "inherit" => cmd.stderr(std::process::Stdio::inherit()),
            "devnull" => cmd.stderr(std::process::Stdio::null()),
            "pipe" => cmd.stderr(std::process::Stdio::piped()),
            other => return Err(anyhow!("unknown ACP stderr mode: {other:?}")),
        };

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn ACP agent: {:?}", config.command))?;

        let stdin = child.stdin.take().context("ACP child stdin unavailable")?;
        let stdout = child
            .stdout
            .take()
            .context("ACP child stdout unavailable")?;

        if config.stderr == "pipe" {
            if let Some(stderr) = child.stderr.take() {
                let mut lines = BufReader::new(stderr);
                tokio::spawn(async move {
                    let mut buf = String::new();
                    loop {
                        buf.clear();
                        match lines.read_line(&mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(_) => {
                                let trimmed = buf.trim_end();
                                if !trimmed.is_empty() {
                                    tracing::info!(target: "acp.stderr", line = trimmed);
                                }
                            }
                        }
                    }
                });
            }
        }

        let stdin = Arc::new(AsyncMutex::new(stdin));
        let pending = Arc::new(StdMutex::new(HashMap::new()));
        let sessions = Arc::new(StdMutex::new(HashMap::new()));
        let dead = Arc::new(AtomicBool::new(false));

        spawn_stdout_reader(
            stdout,
            Arc::clone(&stdin),
            Arc::clone(&pending),
            Arc::clone(&sessions),
            Arc::clone(&dead),
        );

        let mut agent = Self {
            child: AsyncMutex::new(child),
            stdin,
            pending,
            sessions,
            next_id: AtomicU64::new(1),
            dead,
            workspace,
            capabilities: AgentCapabilities::default(),
        };

        let init_result = agent
            .request(
                "initialize",
                json!({
                    "protocolVersion": 1,
                    "clientCapabilities": {},
                    "clientInfo": {
                        "name": "acpbox",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                }),
                Duration::from_secs(30),
            )
            .await
            .context("ACP initialize handshake failed")?;

        agent.capabilities = AgentCapabilities::from_init_result(&init_result);
        tracing::info!(
            mcp_http = agent.capabilities.mcp_http,
            session_close = agent.capabilities.session_close,
            session_load = agent.capabilities.session_load,
            session_resume = agent.capabilities.session_resume,
            system_prompt_append = agent.capabilities.antigravity_system_prompt_append,
            "ACP agent initialized"
        );

        Ok(Arc::new(agent))
    }

    pub fn capabilities(&self) -> &AgentCapabilities {
        &self.capabilities
    }

    pub async fn is_dead(&self) -> bool {
        if self.dead.load(Ordering::SeqCst) {
            return true;
        }
        let mut child = self.child.lock().await;
        if child.try_wait().ok().flatten().is_some() {
            self.dead.store(true, Ordering::SeqCst);
            return true;
        }
        false
    }

    pub async fn stop(&self) {
        self.dead.store(true, Ordering::SeqCst);
        let mut child = self.child.lock().await;
        let _ = child.start_kill();
        let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
    }

    pub async fn session_new(
        &self,
        mcp_servers: Vec<Value>,
        timeout: Duration,
    ) -> Result<(String, SessionMeta, Value)> {
        self.session_new_with_options(mcp_servers, None, timeout)
            .await
    }

    /// Like [`Self::session_new`], but optionally appends an Antigravity
    /// system prompt via `session/new` `_meta.antigravity.systemPrompt.append`
    /// when the agent advertises that capability.
    pub async fn session_new_with_options(
        &self,
        mcp_servers: Vec<Value>,
        system_prompt_append: Option<&str>,
        timeout: Duration,
    ) -> Result<(String, SessionMeta, Value)> {
        let mut params = json!({
            "cwd": self.workspace.to_string_lossy(),
            "mcpServers": mcp_servers,
        });
        if self.capabilities.antigravity_system_prompt_append {
            if let Some(text) = system_prompt_append
                .map(str::trim)
                .filter(|t| !t.is_empty())
            {
                params["_meta"] = json!({"antigravity": {"systemPrompt": {"append": text}}});
            }
        }
        let result = self.request("session/new", params, timeout).await?;
        let sid = result
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if sid.is_empty() {
            return Err(anyhow!("session/new did not return sessionId"));
        }
        let meta = SessionMeta::from_new_result(&result);
        Ok((sid, meta, result))
    }

    /// Fork an existing session into a new one via `session/fork`.
    pub async fn session_fork(
        &self,
        session_id: &str,
        mcp_servers: Vec<Value>,
        timeout: Duration,
    ) -> Result<(String, SessionMeta)> {
        let params = json!({
            "sessionId": session_id,
            "cwd": self.workspace.to_string_lossy(),
            "mcpServers": mcp_servers,
        });
        let result = self.request("session/fork", params, timeout).await?;
        let sid = result
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if sid.is_empty() {
            return Err(anyhow!("session/fork did not return sessionId"));
        }
        let meta = SessionMeta::from_new_result(&result);
        Ok((sid, meta))
    }

    /// List sessions known to the agent via `session/list`.
    pub async fn session_list(&self, timeout: Duration) -> Result<Value> {
        self.request("session/list", json!({}), timeout).await
    }

    pub async fn session_resume(
        &self,
        session_id: &str,
        mcp_servers: Vec<Value>,
        timeout: Duration,
    ) -> Result<(String, SessionMeta, Value)> {
        let params = json!({
            "sessionId": session_id,
            "cwd": self.workspace.to_string_lossy(),
            "mcpServers": mcp_servers,
        });
        let result = self.request("session/resume", params, timeout).await?;
        let sid = result
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let sid = if sid.is_empty() {
            session_id.to_string()
        } else {
            sid
        };
        let meta = SessionMeta::from_new_result(&result);
        Ok((sid, meta, result))
    }

    pub async fn session_load(
        &self,
        session_id: &str,
        mcp_servers: Vec<Value>,
        timeout: Duration,
    ) -> Result<(String, SessionMeta, Value)> {
        let params = json!({
            "sessionId": session_id,
            "cwd": self.workspace.to_string_lossy(),
            "mcpServers": mcp_servers,
        });
        let result = self.request("session/load", params, timeout).await?;
        let sid = result
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let sid = if sid.is_empty() {
            session_id.to_string()
        } else {
            sid
        };
        let meta = SessionMeta::from_new_result(&result);
        Ok((sid, meta, result))
    }

    pub async fn session_restore(
        &self,
        session_id: &str,
        mcp_servers: Vec<Value>,
        timeout: Duration,
    ) -> Result<(String, SessionMeta, Value)> {
        let mut resume_failed = false;
        if self.capabilities.session_resume {
            match self
                .session_resume(session_id, mcp_servers.clone(), timeout)
                .await
            {
                Ok(out) => return Ok(out),
                Err(_) => resume_failed = true,
            }
        }
        if self.capabilities.session_load && (resume_failed || !self.capabilities.session_resume) {
            if resume_failed {
                tracing::warn!("session/resume failed; falling back to session/load");
            }
            return self.session_load(session_id, mcp_servers, timeout).await;
        }
        Err(anyhow!(
            "ACP agent does not support session/resume or session/load"
        ))
    }

    /// Switch the session's model or mode using the appropriate ACP method
    /// (`session/set_model`, `session/set_config_option`, or `session/set_mode`).
    pub async fn select_model(
        &self,
        session_id: &str,
        meta: &SessionMeta,
        requested: &str,
        timeout: Duration,
    ) {
        let requested = requested.trim();
        if requested.is_empty() || requested == "default" || requested == "auto" {
            return;
        }

        // Priority 1: config option with exact value match (e.g. "gemini-4-neon").
        let (method, params) = if let Some(cfg_id) = meta
            .config_model_id
            .as_deref()
            .filter(|_| meta.config_model_values.iter().any(|v| v == requested))
        {
            (
                "session/set_config_option",
                json!({
                    "sessionId": session_id,
                    "configId": cfg_id,
                    "value": requested,
                }),
            )
        // Priority 2: exact match in available_models (full tiered ID like
        // "gemini-4-neon-medium") for backwards compatibility.
        } else if meta.available_models.iter().any(|m| m == requested) {
            (
                "session/set_model",
                json!({"sessionId": session_id, "modelId": requested}),
            )
        // Priority 3: try to find a tiered variant of `requested` in
        // available_models (e.g. "gemini-4-neon-medium") for agents without
        // configOptions.
        } else if let Some(tiered) = meta.available_models.iter().find(|m| {
            if m.len() <= requested.len() || !m.starts_with(requested) {
                return false;
            }
            let suffix = &m[requested.len()..];
            EFFORT_SUFFIXES
                .iter()
                .any(|s| suffix.eq_ignore_ascii_case(s))
        }) {
            (
                "session/set_model",
                json!({"sessionId": session_id, "modelId": tiered}),
            )
        // Priority 4: available_modes (e.g. "plan", "fast").
        } else if meta.available_modes.iter().any(|m| m == requested) {
            (
                "session/set_mode",
                json!({"sessionId": session_id, "modeId": requested}),
            )
        // Fallback: best-effort set_model.
        } else {
            (
                "session/set_model",
                json!({"sessionId": session_id, "modelId": requested}),
            )
        };

        if let Err(e) = self.request(method, params, timeout).await {
            tracing::warn!(
                session_id,
                requested,
                method,
                error = %e,
                "best-effort model selection returned an error"
            );
        }
    }

    /// Best-effort thought level (reasoning effort) selection via
    /// `session/set_config_option`, mirroring [`Self::select_model`].
    pub async fn select_thought_level(
        &self,
        session_id: &str,
        meta: &SessionMeta,
        effort: &str,
        timeout: Duration,
    ) {
        let requested = effort.trim().to_lowercase();
        if requested.is_empty() || requested == "default" || requested == "auto" {
            return;
        }
        let Some(config_id) = meta.thought_level_config_id.as_deref() else {
            return;
        };

        let value = if meta.thought_level_options.is_empty() {
            requested.clone()
        } else {
            let has = |name: &str| {
                meta.thought_level_options
                    .iter()
                    .any(|v| v.eq_ignore_ascii_case(name))
            };
            if let Some(v) = meta
                .thought_level_options
                .iter()
                .find(|v| v.eq_ignore_ascii_case(&requested))
            {
                v.clone()
            } else {
                match requested.as_str() {
                    "minimal" | "none" if has("low") => "low".to_string(),
                    "max" | "extra" => {
                        if has("xhigh") {
                            "xhigh".to_string()
                        } else if has("high") {
                            "high".to_string()
                        } else {
                            requested.clone()
                        }
                    }
                    "xhigh" if !has("xhigh") && has("high") => "high".to_string(),
                    _ => requested.clone(),
                }
            }
        };

        let params = json!({
            "sessionId": session_id,
            "configId": config_id,
            "value": value,
        });
        if let Err(e) = self
            .request("session/set_config_option", params, timeout)
            .await
        {
            tracing::warn!(
                session_id,
                effort,
                error = %e,
                "best-effort thought level selection returned an error"
            );
        }
    }

    pub fn subscribe_session(&self, session_id: &str) -> mpsc::UnboundedReceiver<AcpSessionUpdate> {
        let (tx, rx) = mpsc::unbounded_channel();
        if let Ok(mut map) = self.sessions.lock() {
            map.insert(session_id.to_string(), tx);
        }
        rx
    }

    pub fn unsubscribe_session(&self, session_id: &str) {
        if let Ok(mut map) = self.sessions.lock() {
            map.remove(session_id);
        }
    }

    /// Execute `session/prompt` without a fixed overall timeout so multi-step
    /// interactive tool loops can stay suspended across arbitrary user latency.
    pub async fn prompt_unbounded(
        &self,
        session_id: &str,
        prompt_blocks: Vec<Value>,
    ) -> Result<Value> {
        self.request_optional_timeout(
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": prompt_blocks,
            }),
            None,
        )
        .await
    }

    pub async fn session_cancel(&self, session_id: &str) -> Result<()> {
        let notif = json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": {"sessionId": session_id},
        });
        write_message(&self.stdin, &notif).await
    }

    pub async fn session_close(&self, session_id: &str) {
        self.unsubscribe_session(session_id);
        if self.dead.load(Ordering::SeqCst) {
            return;
        }
        if self.capabilities.session_close {
            let _ = self
                .request(
                    "session/close",
                    json!({"sessionId": session_id}),
                    Duration::from_secs(5),
                )
                .await;
        }
    }

    pub async fn request(&self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        self.request_optional_timeout(method, params, Some(timeout))
            .await
    }

    async fn request_optional_timeout(
        &self,
        method: &str,
        params: Value,
        timeout: Option<Duration>,
    ) -> Result<Value> {
        if self.dead.load(Ordering::SeqCst) {
            return Err(anyhow!("ACP agent process is not running"));
        }

        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        {
            let mut map = self
                .pending
                .lock()
                .map_err(|_| anyhow!("ACP pending lock poisoned"))?;
            map.insert(id, tx);
        }
        let mut guard = PendingGuard {
            pending: &self.pending,
            id,
            armed: true,
        };

        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        write_message(&self.stdin, &req).await?;

        let res = match timeout {
            Some(dur) => tokio::time::timeout(dur, rx)
                .await
                .map_err(|_| anyhow!("timeout waiting for ACP response to {method}"))?,
            None => rx.await,
        };

        guard.armed = false;
        res.map_err(|_| anyhow!("ACP connection closed while awaiting {method}"))?
    }
}

fn spawn_stdout_reader(
    stdout: ChildStdout,
    stdin: Arc<AsyncMutex<ChildStdin>>,
    pending: Arc<PendingMap>,
    sessions: Arc<SessionMap>,
    dead: Arc<AtomicBool>,
) {
    tokio::spawn(async move {
        let mut reader = BufReader::new(stdout);
        let mut buf = String::new();

        loop {
            buf.clear();
            let n = match reader.read_line(&mut buf).await {
                Ok(n) => n,
                Err(e) => {
                    tracing::error!(error = %e, "failed reading ACP stdout");
                    break;
                }
            };
            if n == 0 {
                tracing::warn!("ACP stdout reached EOF");
                break;
            }
            let trimmed = buf.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.len() > 32 * 1024 * 1024 {
                tracing::error!(
                    len = trimmed.len(),
                    "ACP JSON-RPC line exceeds 32 MiB; skipping"
                );
                continue;
            }
            let msg: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(e) => {
                    tracing::warn!(error = %e, "ignoring malformed JSON line on ACP stdout");
                    continue;
                }
            };

            let method = msg.get("method").and_then(Value::as_str);
            let has_id = msg.get("id").is_some_and(|v| !v.is_null());

            match (method, has_id) {
                // Server -> Client JSON-RPC request
                (Some(m), true) => {
                    let req_id = msg["id"].clone();
                    let reply = if m == "session/request_permission" {
                        let params = msg.get("params").unwrap_or(&Value::Null);
                        let option_id = select_permission_option(params);
                        json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "outcome": {
                                    "outcome": "selected",
                                    "optionId": option_id,
                                }
                            }
                        })
                    } else {
                        json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {
                                "code": -32601,
                                "message": format!("Method not found: {m}"),
                            }
                        })
                    };
                    let stdin_clone = Arc::clone(&stdin);
                    tokio::spawn(async move {
                        if let Err(e) = write_message(&stdin_clone, &reply).await {
                            tracing::warn!(error = %e, "failed writing reply to ACP server request");
                        }
                    });
                }

                // Response to Client -> Server JSON-RPC request
                (None, true) => {
                    let id_opt = msg.get("id").and_then(Value::as_u64).or_else(|| {
                        msg.get("id")
                            .and_then(Value::as_str)
                            .and_then(|s| s.parse().ok())
                    });
                    if let Some(id) = id_opt {
                        let sender = pending.lock().ok().and_then(|mut map| map.remove(&id));
                        if let Some(tx) = sender {
                            let outcome = if let Some(err) = msg.get("error") {
                                let err_msg = err
                                    .get("message")
                                    .and_then(Value::as_str)
                                    .unwrap_or("Unknown ACP JSON-RPC error");
                                let data_suffix = err
                                    .get("data")
                                    .filter(|d| !d.is_null())
                                    .map(|d| format!(" ({d})"))
                                    .unwrap_or_default();
                                Err(anyhow!("{err_msg}{data_suffix}"))
                            } else {
                                Ok(msg.get("result").cloned().unwrap_or_else(|| json!({})))
                            };
                            let _ = tx.send(outcome);
                        }
                    }
                }

                // Server -> Client JSON-RPC notification
                (Some("session/update"), false) => {
                    if let Some(params) = msg.get("params") {
                        let sid = params
                            .get("sessionId")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if !sid.is_empty() {
                            let update =
                                parse_session_update(params.get("update").unwrap_or(&Value::Null));
                            let tx_opt = sessions.lock().ok().and_then(|map| map.get(sid).cloned());
                            if let Some(tx) = tx_opt {
                                let _ = tx.send(update);
                            }
                        }
                    }
                }

                _ => {
                    tracing::debug!(message = %msg, "unhandled ACP stdout message");
                }
            }
        }

        // Subprocess exited or stdout closed: mark dead and fail all in-flight RPCs.
        dead.store(true, Ordering::SeqCst);
        if let Ok(mut map) = pending.lock() {
            for (_, tx) in map.drain() {
                let _ = tx.send(Err(anyhow!("ACP agent process exited unexpectedly")));
            }
        }
        if let Ok(mut map) = sessions.lock() {
            map.clear();
        }
    });
}

fn get_opt_u64(obj: &Value, keys: &[&str]) -> Option<u64> {
    for key in keys {
        if let Some(v) = obj.get(*key).and_then(Value::as_u64) {
            return Some(v);
        }
    }
    None
}

/// Extract an optional token-like field from `update`, `update.usage`, or nested `_meta`
/// usage containers (including Antigravity's `_meta.antigravity.turnUsage`).
fn parse_token_field(update: &Value, keys: &[&str]) -> Option<u64> {
    let meta = update.get("_meta");
    let antigravity = meta.and_then(|m| m.get("antigravity"));
    let sources: [Option<&Value>; 7] = [
        Some(update),
        update.get("usage"),
        meta.and_then(|m| m.get("usage")),
        antigravity.and_then(|a| a.get("turnUsage")),
        antigravity.and_then(|a| a.get("turn_usage")),
        meta.and_then(|m| m.get("turnUsage")),
        meta.and_then(|m| m.get("turn_usage")),
    ];
    for src in sources.into_iter().flatten() {
        if let Some(v) = get_opt_u64(src, keys) {
            return Some(v);
        }
    }
    None
}

const INPUT_TOKEN_KEYS: &[&str] = &[
    "inputTokens",
    "input_tokens",
    "promptTokens",
    "prompt_tokens",
];
const OUTPUT_TOKEN_KEYS: &[&str] = &[
    "outputTokens",
    "output_tokens",
    "completionTokens",
    "completion_tokens",
];
const TOTAL_TOKEN_KEYS: &[&str] = &["totalTokens", "total_tokens"];
const CACHED_READ_TOKEN_KEYS: &[&str] = &[
    "cachedReadTokens",
    "cached_read_tokens",
    "cacheReadInputTokens",
    "cache_read_input_tokens",
    "cachedTokens",
    "cached_tokens",
];
const CACHED_WRITE_TOKEN_KEYS: &[&str] = &[
    "cachedWriteTokens",
    "cached_write_tokens",
    "cacheCreationInputTokens",
    "cache_creation_input_tokens",
    "cacheWriteTokens",
    "cache_write_tokens",
];

pub fn parse_prompt_usage(result: &Value) -> Option<AcpUsage> {
    let meta = result.get("_meta");
    let antigravity = meta.and_then(|m| m.get("antigravity"));
    let usage = result
        .get("usage")
        .or_else(|| meta.and_then(|m| m.get("usage")))
        .or_else(|| antigravity.and_then(|a| a.get("turnUsage")))
        .or_else(|| antigravity.and_then(|a| a.get("turn_usage")))
        .or_else(|| meta.and_then(|m| m.get("turnUsage")))
        .or_else(|| meta.and_then(|m| m.get("turn_usage")))?;

    let input_tokens = get_opt_u64(usage, INPUT_TOKEN_KEYS).unwrap_or(0);
    let output_tokens = get_opt_u64(usage, OUTPUT_TOKEN_KEYS).unwrap_or(0);
    let mut total_tokens = get_opt_u64(usage, TOTAL_TOKEN_KEYS).unwrap_or(0);
    let cached_read_tokens = get_opt_u64(usage, CACHED_READ_TOKEN_KEYS).unwrap_or(0);
    let cached_write_tokens = get_opt_u64(usage, CACHED_WRITE_TOKEN_KEYS).unwrap_or(0);
    let context_used = get_opt_u64(usage, &["contextUsed", "context_used", "used"]);
    let context_size = get_opt_u64(
        usage,
        &[
            "contextSize",
            "context_size",
            "size",
            "contextWindow",
            "context_window",
        ],
    );

    if total_tokens == 0
        && (input_tokens > 0
            || output_tokens > 0
            || cached_read_tokens > 0
            || cached_write_tokens > 0)
    {
        total_tokens = input_tokens
            .saturating_add(cached_read_tokens)
            .saturating_add(cached_write_tokens)
            .saturating_add(output_tokens);
    }

    if input_tokens == 0
        && output_tokens == 0
        && total_tokens == 0
        && cached_read_tokens == 0
        && cached_write_tokens == 0
        && context_used.is_none()
        && context_size.is_none()
    {
        return None;
    }

    Some(AcpUsage {
        input_tokens,
        output_tokens,
        total_tokens,
        cached_read_tokens,
        cached_write_tokens,
        context_used,
        context_size,
    })
}

fn parse_session_update(update: &Value) -> AcpSessionUpdate {
    match update.get("sessionUpdate").and_then(Value::as_str) {
        Some("agent_message_chunk") => {
            let content = update.get("content").unwrap_or(&Value::Null);
            if content.get("type").and_then(Value::as_str) == Some("text") {
                if let Some(text) = content.get("text").and_then(Value::as_str) {
                    return AcpSessionUpdate::AgentMessageChunk(text.to_string());
                }
            }
            AcpSessionUpdate::Other(update.clone())
        }
        Some("agent_thought_chunk") => {
            let content = update.get("content").unwrap_or(&Value::Null);
            if content.get("type").and_then(Value::as_str) == Some("text") {
                if let Some(text) = content.get("text").and_then(Value::as_str) {
                    return AcpSessionUpdate::AgentThoughtChunk(text.to_string());
                }
            }
            AcpSessionUpdate::Other(update.clone())
        }
        Some("usage_update") => {
            let used = get_opt_u64(update, &["used", "contextUsed", "context_used"]).unwrap_or(0);
            let size = get_opt_u64(
                update,
                &[
                    "size",
                    "contextSize",
                    "context_size",
                    "contextWindow",
                    "context_window",
                ],
            )
            .unwrap_or(0);
            let input_tokens = parse_token_field(update, INPUT_TOKEN_KEYS);
            let output_tokens = parse_token_field(update, OUTPUT_TOKEN_KEYS);
            let total_tokens = parse_token_field(update, TOTAL_TOKEN_KEYS);
            let cached_read_tokens = parse_token_field(update, CACHED_READ_TOKEN_KEYS);
            let cached_write_tokens = parse_token_field(update, CACHED_WRITE_TOKEN_KEYS);
            AcpSessionUpdate::UsageUpdate {
                used,
                size,
                input_tokens,
                output_tokens,
                total_tokens,
                cached_read_tokens,
                cached_write_tokens,
            }
        }
        _ => AcpSessionUpdate::Other(update.clone()),
    }
}

/// Choose the most appropriate allow option from an ACP `session/request_permission` payload.
pub fn select_permission_option(params: &Value) -> String {
    let Some(options) = params.get("options").and_then(Value::as_array) else {
        return "allow_once".to_string();
    };
    for preferred_kind in ["allow_once", "allow_always"] {
        for opt in options {
            if opt.get("kind").and_then(Value::as_str) == Some(preferred_kind) {
                if let Some(id) = opt.get("optionId").and_then(Value::as_str) {
                    return id.to_string();
                }
            }
        }
    }
    for opt in options {
        if let Some(id) = opt.get("optionId").and_then(Value::as_str) {
            if id.to_lowercase().contains("allow") {
                return id.to_string();
            }
        }
    }
    options
        .first()
        .and_then(|o| o.get("optionId"))
        .and_then(Value::as_str)
        .unwrap_or("allow_once")
        .to_string()
}

async fn write_message(stdin: &AsyncMutex<ChildStdin>, obj: &Value) -> Result<()> {
    let mut line = serde_json::to_vec(obj)?;
    line.push(b'\n');
    let mut guard = stdin.lock().await;
    guard
        .write_all(&line)
        .await
        .context("failed to write ACP stdin")?;
    guard.flush().await.context("failed to flush ACP stdin")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_allow_once_permission_option() {
        let params = json!({
            "sessionId": "s1",
            "options": [
                {"optionId": "reject_1", "kind": "reject_once", "name": "Reject"},
                {"optionId": "allow_always_1", "kind": "allow_always", "name": "Always"},
                {"optionId": "allow_once_1", "kind": "allow_once", "name": "Allow once"},
            ]
        });
        assert_eq!(select_permission_option(&params), "allow_once_1");
    }

    #[test]
    fn parses_capabilities_and_session_meta() {
        let init = json!({
            "agentCapabilities": {
                "mcpCapabilities": {"http": true},
                "loadSession": true,
                "sessionCapabilities": {"close": {}, "resume": {}, "load": {}},
            }
        });
        let caps = AgentCapabilities::from_init_result(&init);
        assert!(caps.mcp_http);
        assert!(caps.session_close);
        assert!(caps.session_load);
        assert!(caps.session_resume);

        // snake_case aliases + boolean loadSession/load_session forms
        let init_snake = json!({
            "agentCapabilities": {
                "load_session": true,
                "session_capabilities": {"resume": {}},
            }
        });
        let caps2 = AgentCapabilities::from_init_result(&init_snake);
        assert!(caps2.session_load);
        assert!(caps2.session_resume);

        let init_empty = json!({"agentCapabilities": {}});
        let caps3 = AgentCapabilities::from_init_result(&init_empty);
        assert!(!caps3.session_load);
        assert!(!caps3.session_resume);

        let new_res = json!({
            "sessionId": "abc",
            "models": {"availableModels": [{"modelId": "gemini-4-carbon-medium"}]},
            "modes": {"availableModes": [{"id": "default"}]},
        });
        let meta = SessionMeta::from_new_result(&new_res);
        assert_eq!(meta.catalog_models(), vec!["gemini-4-carbon"]);
    }

    #[test]
    fn catalog_models_prefers_config_model_values_over_tiered_available_models() {
        let meta = SessionMeta {
            available_models: vec![
                "gemini-4-neon-medium".into(),
                "gemini-4-neon-high".into(),
                "gemini-4-neon-low".into(),
            ],
            config_model_id: Some("model".into()),
            config_model_values: vec!["gemini-4-neon".into(), "gemini-4-pro".into()],
            available_modes: vec!["default".into()],
            thought_level_config_id: None,
            thought_level_options: vec![],
            tier: None,
        };
        let models = meta.catalog_models();
        assert_eq!(models, vec!["gemini-4-neon", "gemini-4-pro"]);
    }

    #[test]
    fn catalog_models_strips_effort_suffixes_and_deduplicates_when_config_empty() {
        let meta = SessionMeta {
            available_models: vec![
                "gemini-4-neon-medium".into(),
                "gemini-4-neon-high".into(),
                "gemini-4-neon-low".into(),
                "gemini-4-neon".into(),
                "gemini-pro-orchestrator-neon".into(),
                "claude-sonnet-5-5-xhigh".into(),
                "claude-sonnet-5-5-medium".into(),
            ],
            config_model_id: None,
            config_model_values: vec![],
            available_modes: vec!["default".into()],
            thought_level_config_id: None,
            thought_level_options: vec![],
            tier: None,
        };
        let models = meta.catalog_models();
        assert_eq!(
            models,
            vec![
                "gemini-4-neon",
                "gemini-pro-orchestrator-neon",
                "claude-sonnet-5-5",
            ]
        );
    }

    #[test]
    fn catalog_models_falls_back_to_available_modes_when_both_empty() {
        let meta = SessionMeta {
            available_models: vec![],
            config_model_id: None,
            config_model_values: vec![],
            available_modes: vec!["default".into(), "plan".into()],
            thought_level_config_id: None,
            thought_level_options: vec![],
            tier: None,
        };
        let models = meta.catalog_models();
        assert_eq!(models, vec!["default", "plan"]);
    }

    #[test]
    fn strip_reasoning_effort_suffix_removes_only_single_trailing_suffix() {
        assert_eq!(
            strip_reasoning_effort_suffix("gemini-4-neon-medium"),
            "gemini-4-neon"
        );
        assert_eq!(
            strip_reasoning_effort_suffix("gemini-4-neon-high"),
            "gemini-4-neon"
        );
        assert_eq!(
            strip_reasoning_effort_suffix("gemini-4-neon-low"),
            "gemini-4-neon"
        );
        assert_eq!(
            strip_reasoning_effort_suffix("gemini-4-neon-xhigh"),
            "gemini-4-neon"
        );
        assert_eq!(
            strip_reasoning_effort_suffix("gemini-4-neon-max"),
            "gemini-4-neon"
        );
        assert_eq!(
            strip_reasoning_effort_suffix("gemini-4-neon"),
            "gemini-4-neon"
        );
        assert_eq!(
            strip_reasoning_effort_suffix("gemini-pro-orchestrator-neon"),
            "gemini-pro-orchestrator-neon"
        );
        assert_eq!(strip_reasoning_effort_suffix("-medium"), "-medium");
        assert_eq!(
            strip_reasoning_effort_suffix("gemini-4-neon-MEDIUM"),
            "gemini-4-neon"
        );
    }

    #[test]
    fn parses_prompt_capabilities() {
        let init = json!({
            "agentCapabilities": {
                "promptCapabilities": {
                    "image": true,
                    "audio": true,
                    "embeddedContext": true,
                }
            }
        });
        let caps = AgentCapabilities::from_init_result(&init);
        assert!(caps.prompt_image);
        assert!(caps.prompt_audio);
        assert!(caps.prompt_embedded_context);

        // snake_case aliases for agent/prompt/embedded context keys
        let init_snake = json!({
            "agent_capabilities": {
                "prompt_capabilities": {
                    "image": true,
                    "audio": true,
                    "embedded_context": true,
                }
            }
        });
        let caps2 = AgentCapabilities::from_init_result(&init_snake);
        assert!(caps2.prompt_image);
        assert!(caps2.prompt_audio);
        assert!(caps2.prompt_embedded_context);

        let init_empty = json!({"agentCapabilities": {}});
        let caps3 = AgentCapabilities::from_init_result(&init_empty);
        assert!(!caps3.prompt_image);
        assert!(!caps3.prompt_audio);
        assert!(!caps3.prompt_embedded_context);
    }

    #[test]
    fn parses_usage_update_with_used_and_size() {
        let update = json!({
            "sessionUpdate": "usage_update",
            "used": 100,
            "size": 200,
        });
        match parse_session_update(&update) {
            AcpSessionUpdate::UsageUpdate {
                used,
                size,
                input_tokens,
                output_tokens,
                total_tokens,
                cached_read_tokens,
                cached_write_tokens,
            } => {
                assert_eq!(used, 100);
                assert_eq!(size, 200);
                assert_eq!(input_tokens, None);
                assert_eq!(output_tokens, None);
                assert_eq!(total_tokens, None);
                assert_eq!(cached_read_tokens, None);
                assert_eq!(cached_write_tokens, None);
            }
            other => panic!("expected UsageUpdate, got {other:?}"),
        }

        // aliases for used/size
        let alias = json!({
            "sessionUpdate": "usage_update",
            "contextUsed": 42,
            "contextSize": 84,
        });
        match parse_session_update(&alias) {
            AcpSessionUpdate::UsageUpdate { used, size, .. } => {
                assert_eq!(used, 42);
                assert_eq!(size, 84);
            }
            other => panic!("expected UsageUpdate, got {other:?}"),
        }
    }

    #[test]
    fn parses_usage_update_with_optional_token_fields() {
        // top-level camelCase token fields
        let update = json!({
            "sessionUpdate": "usage_update",
            "used": 10,
            "size": 100,
            "inputTokens": 5,
            "outputTokens": 7,
            "totalTokens": 12,
        });
        match parse_session_update(&update) {
            AcpSessionUpdate::UsageUpdate {
                input_tokens,
                output_tokens,
                total_tokens,
                ..
            } => {
                assert_eq!(input_tokens, Some(5));
                assert_eq!(output_tokens, Some(7));
                assert_eq!(total_tokens, Some(12));
            }
            other => panic!("expected UsageUpdate, got {other:?}"),
        }

        // nested usage object with snake_case aliases (prompt/completion tokens)
        let update = json!({
            "sessionUpdate": "usage_update",
            "context_used": 9,
            "context_size": 90,
            "usage": {
                "prompt_tokens": 3,
                "completionTokens": 4,
                "total_tokens": 7,
            }
        });
        match parse_session_update(&update) {
            AcpSessionUpdate::UsageUpdate {
                used,
                size,
                input_tokens,
                output_tokens,
                total_tokens,
                ..
            } => {
                assert_eq!(used, 9);
                assert_eq!(size, 90);
                assert_eq!(input_tokens, Some(3));
                assert_eq!(output_tokens, Some(4));
                assert_eq!(total_tokens, Some(7));
            }
            other => panic!("expected UsageUpdate, got {other:?}"),
        }
    }

    #[test]
    fn parses_usage_update_from_antigravity_meta_turn_usage_and_cache_tokens() {
        let update = json!({
            "sessionUpdate": "usage_update",
            "used": 12700,
            "size": 1048576,
            "_meta": {
                "antigravity": {
                    "turnUsage": {
                        "inputTokens": 14833,
                        "outputTokens": 321,
                        "cachedReadTokens": 10110,
                        "cachedWriteTokens": 50,
                        "thoughtTokens": 242,
                        "totalTokens": 25314,
                    }
                }
            }
        });
        match parse_session_update(&update) {
            AcpSessionUpdate::UsageUpdate {
                used,
                size,
                input_tokens,
                output_tokens,
                total_tokens,
                cached_read_tokens,
                cached_write_tokens,
            } => {
                assert_eq!(used, 12700);
                assert_eq!(size, 1048576);
                assert_eq!(input_tokens, Some(14833));
                assert_eq!(output_tokens, Some(321));
                assert_eq!(total_tokens, Some(25314));
                assert_eq!(cached_read_tokens, Some(10110));
                assert_eq!(cached_write_tokens, Some(50));
            }
            other => panic!("expected UsageUpdate, got {other:?}"),
        }
    }

    #[test]
    fn parses_prompt_usage_camel_and_snake() {
        let res = json!({
            "usage": {
                "inputTokens": 10,
                "outputTokens": 5,
                "contextUsed": 15,
                "contextSize": 100,
            }
        });
        let usage = parse_prompt_usage(&res).expect("should parse");
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.output_tokens, 5);
        assert_eq!(usage.total_tokens, 15); // computed
        assert_eq!(usage.context_used, Some(15));
        assert_eq!(usage.context_size, Some(100));

        let res2 = json!({
            "usage": {
                "input_tokens": 3,
                "output_tokens": 4,
                "total_tokens": 7,
                "context_used": 11,
                "context_size": 55,
            }
        });
        let usage2 = parse_prompt_usage(&res2).expect("should parse");
        assert_eq!(usage2.input_tokens, 3);
        assert_eq!(usage2.output_tokens, 4);
        assert_eq!(usage2.total_tokens, 7); // explicit total preserved
        assert_eq!(usage2.context_used, Some(11));
        assert_eq!(usage2.context_size, Some(55));
    }

    #[test]
    fn parses_prompt_usage_from_meta() {
        let res = json!({
            "_meta": {
                "usage": {
                    "promptTokens": 8,
                    "completionTokens": 9,
                }
            }
        });
        let usage = parse_prompt_usage(&res).expect("should parse from _meta.usage");
        assert_eq!(usage.input_tokens, 8);
        assert_eq!(usage.output_tokens, 9);
        assert_eq!(usage.total_tokens, 17);
    }

    #[test]
    fn parse_prompt_usage_absent_returns_none() {
        assert_eq!(parse_prompt_usage(&json!({})), None);
        assert_eq!(parse_prompt_usage(&json!({"result": {}})), None);
        // empty usage object yields no signal -> None
        assert_eq!(parse_prompt_usage(&json!({"usage": {}})), None);
    }

    #[test]
    fn parses_extended_and_antigravity_capabilities() {
        let init = json!({
            "agentCapabilities": {
                "sessionCapabilities": {
                    "fork": {},
                    "list": {},
                    "additionalDirectories": {},
                },
                "auth": {"logout": {}},
            },
            "_meta": {
                "antigravity": {
                    "systemPrompt": {"append": true},
                    "turnUsage": true,
                    "tier": true,
                    "autoReview": true,
                }
            }
        });
        let caps = AgentCapabilities::from_init_result(&init);
        assert!(caps.session_fork);
        assert!(caps.session_list);
        assert!(caps.session_additional_directories);
        assert!(caps.auth_logout);
        assert!(caps.antigravity_system_prompt_append);
        assert!(caps.antigravity_turn_usage);
        assert!(caps.antigravity_tier);
        assert!(caps.antigravity_auto_review);

        // snake_case aliases + top-level auth object
        let init_snake = json!({
            "agent_capabilities": {
                "session_capabilities": {
                    "fork": {},
                    "list": {},
                    "additional_directories": {},
                },
            },
            "auth": {"logout": {}},
            "_meta": {
                "antigravity": {
                    "system_prompt": {"append": true},
                    "turn_usage": true,
                    "auto_review": true,
                }
            }
        });
        let caps2 = AgentCapabilities::from_init_result(&init_snake);
        assert!(caps2.session_fork);
        assert!(caps2.session_list);
        assert!(caps2.session_additional_directories);
        assert!(caps2.auth_logout);
        assert!(caps2.antigravity_system_prompt_append);
        assert!(caps2.antigravity_turn_usage);
        assert!(!caps2.antigravity_tier);
        assert!(caps2.antigravity_auto_review);

        let caps3 = AgentCapabilities::from_init_result(&json!({"agentCapabilities": {}}));
        assert!(!caps3.session_fork);
        assert!(!caps3.session_list);
        assert!(!caps3.session_additional_directories);
        assert!(!caps3.auth_logout);
        assert!(!caps3.antigravity_system_prompt_append);
        assert!(!caps3.antigravity_turn_usage);
        assert!(!caps3.antigravity_tier);
        assert!(!caps3.antigravity_auto_review);

        // Real AGY nests `_meta.antigravity` inside `agentCapabilities`.
        let init_nested_meta = json!({
            "protocolVersion": 1,
            "agentCapabilities": {
                "loadSession": true,
                "sessionCapabilities": {"resume": {}, "close": {}, "load": {}, "fork": {}},
                "mcpCapabilities": {"http": true},
                "_meta": {
                    "antigravity": {
                        "tier": true,
                        "systemPrompt": {"append": true},
                        "autoReview": true,
                        "turnUsage": true,
                    }
                }
            }
        });
        let caps4 = AgentCapabilities::from_init_result(&init_nested_meta);
        assert!(caps4.antigravity_system_prompt_append);
        assert!(caps4.antigravity_turn_usage);
        assert!(caps4.antigravity_tier);
        assert!(caps4.antigravity_auto_review);
    }

    #[test]
    fn parses_thought_level_config_option_and_tier() {
        let res = json!({
            "sessionId": "abc",
            "configOptions": [
                {"id": "model", "category": "model", "options": [{"value": "gemini-4"}]},
                {"id": "thought_level", "category": "thought_level", "options": [
                    {"value": "low"}, {"value": "medium"}, {"value": "high"},
                ]},
            ],
            "_meta": {"antigravity": {"tier": "pro"}},
        });
        let meta = SessionMeta::from_new_result(&res);
        assert_eq!(meta.config_model_id.as_deref(), Some("model"));
        assert_eq!(meta.config_model_values, vec!["gemini-4".to_string()]);
        assert_eq!(
            meta.thought_level_config_id.as_deref(),
            Some("thought_level")
        );
        assert_eq!(
            meta.thought_level_options,
            vec!["low".to_string(), "medium".to_string(), "high".to_string()]
        );
        assert_eq!(meta.tier.as_ref(), Some(&json!("pro")));

        // category-only thought_level option (no id) still records options
        let res2 = json!({
            "configOptions": [
                {"category": "thought_level", "options": [{"value": "low"}, {"value": "high"}]},
            ],
        });
        let meta2 = SessionMeta::from_new_result(&res2);
        assert_eq!(meta2.thought_level_config_id, None);
        assert_eq!(
            meta2.thought_level_options,
            vec!["low".to_string(), "high".to_string()]
        );
        assert_eq!(meta2.tier, None);
    }

    #[test]
    fn parses_agent_thought_chunk() {
        let update = json!({
            "sessionUpdate": "agent_thought_chunk",
            "content": {"type": "text", "text": "thinking..."},
        });
        match parse_session_update(&update) {
            AcpSessionUpdate::AgentThoughtChunk(text) => assert_eq!(text, "thinking..."),
            other => panic!("expected AgentThoughtChunk, got {other:?}"),
        }

        // non-text thought content falls back to Other
        let update2 = json!({
            "sessionUpdate": "agent_thought_chunk",
            "content": {"type": "image"},
        });
        assert!(matches!(
            parse_session_update(&update2),
            AcpSessionUpdate::Other(_)
        ));
    }

    #[test]
    fn parses_prompt_usage_from_antigravity_turn_usage() {
        let res = json!({
            "_meta": {
                "antigravity": {
                    "turnUsage": {"inputTokens": 6, "outputTokens": 4},
                }
            }
        });
        let usage =
            parse_prompt_usage(&res).expect("should parse from _meta.antigravity.turnUsage");
        assert_eq!(usage.input_tokens, 6);
        assert_eq!(usage.output_tokens, 4);
        assert_eq!(usage.total_tokens, 10);

        // snake_case alias at the _meta level
        let res2 = json!({
            "_meta": {"turn_usage": {"promptTokens": 2, "completion_tokens": 3}}
        });
        let usage2 = parse_prompt_usage(&res2).expect("should parse from _meta.turn_usage");
        assert_eq!(usage2.input_tokens, 2);
        assert_eq!(usage2.output_tokens, 3);

        // explicit usage wins over turnUsage fallback
        let res3 = json!({
            "usage": {"inputTokens": 1},
            "_meta": {"antigravity": {"turnUsage": {"inputTokens": 99}}},
        });
        let usage3 = parse_prompt_usage(&res3).expect("should parse explicit usage");
        assert_eq!(usage3.input_tokens, 1);
    }
}
