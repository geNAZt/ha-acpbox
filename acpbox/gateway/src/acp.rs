//! Multiplexed async ACP agent subprocess client speaking JSON-RPC 2.0 over stdio.

use std::collections::HashMap;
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
}

impl AgentCapabilities {
    pub fn from_init_result(result: &Value) -> Self {
        let caps = result.get("agentCapabilities").unwrap_or(&Value::Null);
        let mcp_http = caps
            .get("mcpCapabilities")
            .or_else(|| caps.get("mcp_capabilities"))
            .and_then(|m| m.get("http"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let session_caps = caps
            .get("sessionCapabilities")
            .or_else(|| caps.get("session_capabilities"));
        let session_close = session_caps
            .and_then(|s| s.get("close"))
            .is_some();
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
        Self {
            mcp_http,
            session_close,
            session_load,
            session_resume,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SessionMeta {
    pub available_models: Vec<String>,
    pub config_model_id: Option<String>,
    pub config_model_values: Vec<String>,
    pub available_modes: Vec<String>,
}

impl SessionMeta {
    pub fn from_new_result(result: &Value) -> Self {
        let mut available_models = Vec::new();
        let mut config_model_id = None;
        let mut config_model_values = Vec::new();
        let mut available_modes = Vec::new();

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
            for opt in opts {
                let is_model = opt.get("category").and_then(Value::as_str) == Some("model")
                    || opt.get("id").and_then(Value::as_str) == Some("model");
                if !is_model {
                    continue;
                }
                if let Some(id) = opt.get("id").and_then(Value::as_str) {
                    config_model_id = Some(id.to_string());
                }
                if let Some(options) = opt.get("options").and_then(Value::as_array) {
                    for choice in options {
                        if let Some(v) = choice.get("value").and_then(Value::as_str) {
                            config_model_values.push(v.to_string());
                        }
                    }
                }
                break;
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

        Self {
            available_models,
            config_model_id,
            config_model_values,
            available_modes,
        }
    }

    /// Best non-empty list of model identifiers exposed by the agent.
    pub fn catalog_models(&self) -> &[String] {
        if !self.available_models.is_empty() {
            &self.available_models
        } else if !self.config_model_values.is_empty() {
            &self.config_model_values
        } else {
            &self.available_modes
        }
    }
}

#[derive(Debug, Clone)]
pub enum AcpSessionUpdate {
    AgentMessageChunk(String),
    UsageUpdate { used: u64, size: u64 },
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
        let params = json!({
            "cwd": self.workspace.to_string_lossy(),
            "mcpServers": mcp_servers,
        });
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
        let sid = if sid.is_empty() { session_id.to_string() } else { sid };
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
        let sid = if sid.is_empty() { session_id.to_string() } else { sid };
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
            match self.session_resume(session_id, mcp_servers.clone(), timeout).await {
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
        Err(anyhow!("ACP agent does not support session/resume or session/load"))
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

        let (method, params) = if meta.available_models.iter().any(|m| m == requested) {
            (
                "session/set_model",
                json!({"sessionId": session_id, "modelId": requested}),
            )
        } else if let Some(cfg_id) = meta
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
        } else if meta.available_modes.iter().any(|m| m == requested) {
            (
                "session/set_mode",
                json!({"sessionId": session_id, "modeId": requested}),
            )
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
        Some("usage_update") => {
            let used = update.get("used").and_then(Value::as_u64).unwrap_or(0);
            let size = update.get("size").and_then(Value::as_u64).unwrap_or(0);
            AcpSessionUpdate::UsageUpdate { used, size }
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
        assert_eq!(meta.catalog_models(), &["gemini-4-carbon-medium"]);
    }
}
