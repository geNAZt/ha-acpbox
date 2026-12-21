//! Session lifecycle manager bridging OpenAI HTTP turns with persistent/temporary
//! ACP sessions and their session-bound MCP tool proxies.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock, RwLock as StdRwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use tokio::sync::{
    broadcast, mpsc, oneshot, watch, Mutex as AsyncMutex, OwnedMutexGuard, RwLock as AsyncRwLock,
};
use tokio::task::JoinHandle;

use crate::acp::{AcpAgent, AcpSessionUpdate, AgentCapabilities, SessionMeta};
use crate::config::AcpConfig;
use crate::error::{quota_error_for_text, ApiError};
use crate::mcp::{McpToolDef, McpToolResult, PendingToolCall, MCP_SERVER_NAME};
use crate::openai::{PromptTokensDetails, ToolCallFunction, ToolCallItem, Usage};
use crate::prompt::{
    acp_prompt_text_bytes, build_delta_acp_blocks_with_options,
    build_delta_acp_blocks_with_tool_transition, build_initial_acp_blocks_with_options,
    build_native_system_prompt, fingerprint_assistant_reply, fingerprint_messages,
    match_committed_prefix, match_suspended_prefix, NormalizedMessage, PromptAttachment,
    MAX_ACP_PROMPT_TEXT_BYTES,
};
use crate::session_store::{ArchivedSessionMeta, SessionStore};

const PARALLEL_TOOL_COALESCE_WINDOW: Duration = Duration::from_millis(25);
const PARALLEL_TOOL_COALESCE_MAX: Duration = Duration::from_millis(150);
const ABANDONED_CANCEL_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_RESPONSE_OBJECTS: usize = 256;

fn resolve_base_home(acp_config: &AcpConfig) -> PathBuf {
    acp_config
        .env
        .get("HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn truncate(text: &str, max_chars: usize) -> String {
    if text.len() <= max_chars {
        return text.to_string();
    }
    let mut end = max_chars;
    while !text.is_char_boundary(end) && end > 0 {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// One ACP subprocess worker with automatic crash recovery and metadata cache.
pub struct Worker {
    id: usize,
    total_workers: usize,
    mcp_timeout_secs: i64,
    acp_config: AcpConfig,
    prepared_acp_config: StdMutex<Option<AcpConfig>>,
    agent: AsyncMutex<Option<Arc<AcpAgent>>>,
    meta: AsyncMutex<Option<SessionMeta>>,
    active_sessions: AtomicUsize,
    last_used_ms: AtomicU64,
    mcp_notifications: broadcast::Sender<Value>,
    active_session: StdMutex<Option<Arc<SessionState>>>,
    last_exposed_tools: StdMutex<Option<Vec<McpToolDef>>>,
    turn_owner: AsyncMutex<Option<String>>,
    turn_notify: tokio::sync::Notify,
}

impl Worker {
    /// Legacy eager-spawn constructor used before per-worker MCP config is available.
    #[allow(dead_code)]
    pub async fn start(id: usize, acp_config: AcpConfig) -> Result<Arc<Self>> {
        let agent = AcpAgent::start(&acp_config).await?;
        let (mcp_notifications, _) = broadcast::channel(32);
        Ok(Arc::new(Self {
            id,
            total_workers: 1,
            mcp_timeout_secs: 0,
            acp_config,
            prepared_acp_config: StdMutex::new(None),
            agent: AsyncMutex::new(Some(agent)),
            meta: AsyncMutex::new(None),
            active_sessions: AtomicUsize::new(0),
            last_used_ms: AtomicU64::new(now_millis()),
            mcp_notifications,
            active_session: StdMutex::new(None),
            last_exposed_tools: StdMutex::new(None),
            turn_owner: AsyncMutex::new(None),
            turn_notify: tokio::sync::Notify::new(),
        }))
    }

    pub fn new_unstarted(
        id: usize,
        acp_config: AcpConfig,
        total_workers: usize,
        mcp_timeout_secs: i64,
    ) -> Arc<Self> {
        let (mcp_notifications, _) = broadcast::channel(32);
        Arc::new(Self {
            id,
            total_workers,
            mcp_timeout_secs,
            acp_config,
            prepared_acp_config: StdMutex::new(None),
            agent: AsyncMutex::new(None),
            meta: AsyncMutex::new(None),
            active_sessions: AtomicUsize::new(0),
            last_used_ms: AtomicU64::new(now_millis()),
            mcp_notifications,
            active_session: StdMutex::new(None),
            last_exposed_tools: StdMutex::new(None),
            turn_owner: AsyncMutex::new(None),
            turn_notify: tokio::sync::Notify::new(),
        })
    }

    fn base_home(&self) -> PathBuf {
        resolve_base_home(&self.acp_config)
    }

    fn effective_home(&self) -> PathBuf {
        self.base_home()
            .join(".acpbox-workers")
            .join(format!("worker-{}", self.id))
    }

    /// Copy any new/updated auth or settings files from `base_home` into this worker's
    /// isolated home. If files changed while the worker has no active sessions, restart
    /// the idle `agy acp` process on the next `ensure_agent()` call so it picks up the
    /// fresh credentials automatically.
    pub async fn sync_auth_if_idle(&self) {
        let base = self.base_home();
        let eff = self.effective_home();
        match crate::mcp::sync_worker_auth_from_base_home(&base, &eff) {
            Ok(true) => {
                tracing::info!(
                    worker = self.id,
                    "synced updated auth/config from real home into worker"
                );
                if self.active_sessions.load(Ordering::Relaxed) == 0 {
                    self.stop().await;
                    *self.meta.lock().await = None;
                }
            }
            Ok(false) => {}
            Err(e) => {
                tracing::warn!(
                    worker = self.id,
                    error = %e,
                    "failed syncing auth/config from real home into worker"
                );
            }
        }
    }

    pub async fn start_agent(&self, mcp_base_url: &str) -> Result<()> {
        let mcp_url = format!("{mcp_base_url}/mcp/worker/{}", self.id);
        let base_home = self.base_home();
        let cfg = crate::mcp::write_worker_mcp_config(
            self.id,
            self.total_workers,
            &base_home,
            MCP_SERVER_NAME,
            &mcp_url,
            self.mcp_timeout_secs,
        )?;
        let mut worker_cfg = self.acp_config.clone();
        worker_cfg.env.insert(
            "HOME".into(),
            cfg.effective_home.to_string_lossy().into_owned(),
        );
        worker_cfg.env.insert("ACPBOX_MCP_URL".into(), mcp_url);
        worker_cfg.env.insert(
            "ACPBOX_MCP_CONFIG_PATH".into(),
            cfg.config_path.to_string_lossy().into_owned(),
        );
        *self.prepared_acp_config.lock().unwrap() = Some(worker_cfg.clone());
        let agent = AcpAgent::start(&worker_cfg).await?;
        let mut guard = self.agent.lock().await;
        *guard = Some(agent);
        Ok(())
    }

    pub fn active_session(&self) -> Option<Arc<SessionState>> {
        self.active_session.lock().ok()?.clone()
    }

    pub fn subscribe_mcp_notifications(&self) -> broadcast::Receiver<Value> {
        self.mcp_notifications.subscribe()
    }

    pub fn notify_tools_changed_if_needed(&self, tools: &[McpToolDef]) {
        if let Ok(mut guard) = self.last_exposed_tools.lock() {
            let changed = match guard.as_ref() {
                Some(prev) => prev != tools,
                None => true,
            };
            if changed {
                *guard = Some(tools.to_vec());
                drop(guard);
                let _ = self
                    .mcp_notifications
                    .send(json!({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}));
            }
        }
    }

    pub async fn acquire_turn_slot(&self, session: &Arc<SessionState>) {
        loop {
            // Create the future first so any intervening `notify_waiters` (including one
            // fired between here and our re-check below) wakes us instead of being lost.
            let notified = self.turn_notify.notified();
            tokio::pin!(notified);
            let mut owner = self.turn_owner.lock().await;
            if owner.is_none() || owner.as_deref() == Some(session.mcp_id()) {
                *owner = Some(session.mcp_id.clone());
                break;
            }
            drop(owner);
            notified.await;
        }
        // Now that we hold the slot, publish active session and notify tools changed.
        self.touch_used();
        if let Ok(mut guard) = self.active_session.lock() {
            *guard = Some(Arc::clone(session));
        }
        self.notify_tools_changed_if_needed(&session.mcp_tools());
    }

    pub async fn release_turn_slot(&self, mcp_id: &str) {
        let should_clear_active = {
            let mut owner = self.turn_owner.lock().await;
            if owner.as_deref() == Some(mcp_id) {
                *owner = None;
                true
            } else {
                false
            }
        };
        if !should_clear_active {
            return;
        }
        self.touch_used();
        if let Ok(mut guard) = self.active_session.lock() {
            if let Some(s) = guard.as_ref() {
                if s.mcp_id == mcp_id {
                    *guard = None;
                }
            }
        }
        self.notify_tools_changed_if_needed(&[]);
        self.turn_notify.notify_waiters();
    }

    pub fn is_turn_busy(&self) -> bool {
        self.turn_owner
            .try_lock()
            .map(|g| g.is_some())
            .unwrap_or(true)
    }

    pub fn touch_used(&self) {
        self.last_used_ms.store(now_millis(), Ordering::Relaxed);
    }

    pub fn last_used_ms(&self) -> u64 {
        self.last_used_ms.load(Ordering::Relaxed)
    }

    pub async fn ensure_agent(&self) -> Result<Arc<AcpAgent>> {
        let mut guard = self.agent.lock().await;
        if let Some(existing) = guard.as_ref() {
            if !existing.is_dead().await {
                return Ok(Arc::clone(existing));
            }
        }
        tracing::warn!(
            worker = self.id,
            "ACP agent process exited or not started; restarting worker"
        );
        let _ =
            crate::mcp::sync_worker_auth_from_base_home(&self.base_home(), &self.effective_home());
        let cfg = self
            .prepared_acp_config
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| self.acp_config.clone());
        let fresh = AcpAgent::start(&cfg).await?;
        *guard = Some(Arc::clone(&fresh));
        drop(guard);
        *self.meta.lock().await = None;
        Ok(fresh)
    }

    pub async fn meta(&self) -> SessionMeta {
        self.sync_auth_if_idle().await;
        {
            let cached = self.meta.lock().await;
            if let Some(m) = cached.as_ref() {
                return m.clone();
            }
        }
        let Ok(agent) = self.ensure_agent().await else {
            return SessionMeta::default();
        };
        match agent.session_new(Vec::new(), Duration::from_secs(30)).await {
            Ok((sid, meta, _)) => {
                agent.session_close(&sid).await;
                let mut guard = self.meta.lock().await;
                *guard = Some(meta.clone());
                meta
            }
            Err(e) => {
                tracing::warn!(worker = self.id, error = %e, "failed to fetch ACP session metadata");
                SessionMeta::default()
            }
        }
    }

    pub async fn remember_meta(&self, meta: &SessionMeta) {
        let mut guard = self.meta.lock().await;
        if guard.is_none() {
            *guard = Some(meta.clone());
        }
    }

    pub async fn stop(&self) {
        let guard = self.agent.lock().await;
        if let Some(agent) = guard.as_ref() {
            agent.stop().await;
        }
    }
}

pub enum PromptEvent {
    TextDelta(String),
    ReasoningDelta(String),
    Usage(Usage),
    ToolCall(PendingToolCall),
    Finished(Result<String, String>),
}

pub struct SessionTurnState {
    pub current_model: String,
    pub prompt_active: bool,
    pub prompt_task: Option<JoinHandle<()>>,
    pub event_rx: mpsc::UnboundedReceiver<PromptEvent>,
    pub inflight_calls: HashMap<String, oneshot::Sender<McpToolResult>>,
    pub suspended_fingerprints: Vec<String>,
    pub committed_fingerprints: Vec<String>,
    pub committed_last_reasoning: Option<String>,
    pub last_usage: Usage,
}

pub struct SessionState {
    mcp_id: String,
    session_key: Option<String>,
    worker: Arc<Worker>,
    agent: Arc<AcpAgent>,
    acp_session_id: StdRwLock<String>,
    acp_meta: StdRwLock<SessionMeta>,
    tools: StdRwLock<Vec<McpToolDef>>,
    event_tx: StdMutex<Option<mpsc::UnboundedSender<PromptEvent>>>,
    last_active_ms: AtomicU64,
    closed: AtomicBool,
    pub turn: Arc<AsyncMutex<SessionTurnState>>,
}

impl SessionState {
    pub fn mcp_id(&self) -> &str {
        &self.mcp_id
    }

    pub fn acp_session_id(&self) -> String {
        self.acp_session_id
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn touch(&self) {
        self.last_active_ms.store(now_millis(), Ordering::Relaxed);
    }

    pub fn last_active_ms(&self) -> u64 {
        self.last_active_ms.load(Ordering::Relaxed)
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    pub fn mcp_tools(&self) -> Vec<McpToolDef> {
        self.tools.read().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn set_mcp_tools(&self, new_tools: Vec<McpToolDef>) {
        let changed = if let Ok(mut guard) = self.tools.write() {
            if *guard != new_tools {
                *guard = new_tools;
                true
            } else {
                false
            }
        } else {
            false
        };
        if changed
            && self
                .worker
                .active_session()
                .is_some_and(|active| active.mcp_id == self.mcp_id)
        {
            self.worker
                .notify_tools_changed_if_needed(&self.mcp_tools());
        }
    }

    fn send_event(&self, ev: PromptEvent) -> Result<(), String> {
        if self.is_closed() {
            return Err("MCP session is closed".into());
        }
        let tx = self
            .event_tx
            .lock()
            .ok()
            .and_then(|g| g.as_ref().cloned())
            .ok_or_else(|| "no active prompt awaiting MCP tool calls".to_string())?;
        tx.send(ev)
            .map_err(|_| "active prompt receiver already closed".to_string())
    }
}

/// Output of a single OpenAI turn step (either suspended on MCP tool calls or finished).
#[derive(Debug, Clone)]
pub enum StepResult {
    ToolCalls {
        text: String,
        tool_calls: Vec<ToolCallItem>,
        usage: Usage,
    },
    Finished {
        text: String,
        reasoning_text: String,
        stop_reason: String,
        usage: Usage,
    },
}

/// Cancellation guard that aborts & removes a session if the HTTP client disconnects
/// mid-step before receiving a complete `tool_calls` or `stop` response.
pub struct ActiveStepGuard {
    sessions: Arc<SessionManager>,
    mcp_id: String,
    armed: bool,
}

impl ActiveStepGuard {
    fn new(sessions: Arc<SessionManager>, mcp_id: String) -> Self {
        Self {
            sessions,
            mcp_id,
            armed: true,
        }
    }

    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ActiveStepGuard {
    fn drop(&mut self) {
        if self.armed {
            let sessions = Arc::clone(&self.sessions);
            let mcp_id = self.mcp_id.clone();
            tokio::spawn(async move {
                tracing::info!(
                    mcp_session = %mcp_id,
                    "HTTP client disconnected mid-turn; cancelling ACP prompt and closing session (preserving committed checkpoint if any)"
                );
                sessions
                    .close_and_remove_session_with_archive(&mcp_id, true, true)
                    .await;
            });
        }
    }
}

/// A locked session turn ready to yield events for either non-streaming or SSE responses.
pub struct PreparedTurn {
    pub sessions: Arc<SessionManager>,
    pub session: Arc<SessionState>,
    pub turn: OwnedMutexGuard<SessionTurnState>,
    pub incoming_fingerprints: Vec<String>,
    pub trailing_followup: Option<FollowupPrompt>,
    pub step_timeout: Duration,
    pub guard: ActiveStepGuard,
}

pub struct FollowupPrompt {
    pub blocks: Vec<Value>,
}

pub struct TurnInput<'a> {
    pub session_key: Option<String>,
    pub model: &'a str,
    pub messages: Vec<NormalizedMessage>,
    pub mcp_tools: Vec<McpToolDef>,
    pub tool_choice: Option<&'a Value>,
    pub parallel_tool_calls: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub response_format: Option<&'a Value>,
}

type ResponseHistoryEntry = (Option<String>, Vec<NormalizedMessage>);

pub struct SessionManager {
    acp_config: AcpConfig,
    min_workers: usize,
    max_workers: usize,
    mcp_timeout_secs: i64,
    next_worker_id: AtomicUsize,
    workers: StdRwLock<BTreeMap<usize, Arc<Worker>>>,
    scale_lock: AsyncMutex<()>,
    sessions: StdRwLock<HashMap<String, Arc<SessionState>>>,
    call_to_session: StdRwLock<HashMap<String, String>>,
    responses_history: StdRwLock<HashMap<String, ResponseHistoryEntry>>,
    responses_objects: AsyncMutex<HashMap<String, Value>>,
    active_responses: AsyncMutex<HashMap<String, watch::Sender<bool>>>,
    files: crate::files::FileStore,
    mcp_base_url: OnceLock<String>,
    session_ttl: Duration,
    turn_timeout: Duration,
    max_sessions: usize,
    session_store: Arc<SessionStore>,
    auto_update: bool,
    auto_update_interval: Duration,
    auto_update_command: Vec<String>,
    last_auto_update_ms: AtomicU64,
    update_gate: AsyncRwLock<()>,
}

impl SessionManager {
    pub fn new(
        workers: Arc<Vec<Arc<Worker>>>,
        session_ttl: Duration,
        turn_timeout: Duration,
        max_sessions: usize,
    ) -> Arc<Self> {
        let count = workers.len().max(1);
        let acp_config = workers
            .first()
            .map(|w| w.acp_config.clone())
            .unwrap_or_default();
        let session_store = Arc::new(SessionStore::open(
            resolve_base_home(&acp_config).join(".acpbox-sessions"),
        ));
        let mcp_timeout_secs = workers.first().map(|w| w.mcp_timeout_secs).unwrap_or(1800);
        let mut map = BTreeMap::new();
        for w in workers.iter() {
            map.insert(w.id, Arc::clone(w));
        }
        let mgr = Arc::new(Self {
            acp_config,
            min_workers: count,
            max_workers: count,
            mcp_timeout_secs,
            next_worker_id: AtomicUsize::new(count),
            workers: StdRwLock::new(map),
            scale_lock: AsyncMutex::new(()),
            sessions: StdRwLock::new(HashMap::new()),
            call_to_session: StdRwLock::new(HashMap::new()),
            responses_history: StdRwLock::new(HashMap::new()),
            responses_objects: AsyncMutex::new(HashMap::new()),
            active_responses: AsyncMutex::new(HashMap::new()),
            files: crate::files::FileStore::new(),
            mcp_base_url: OnceLock::new(),
            session_ttl,
            turn_timeout,
            max_sessions: max_sessions.max(1),
            session_store,
            auto_update: false,
            auto_update_interval: Duration::ZERO,
            auto_update_command: Vec::new(),
            last_auto_update_ms: AtomicU64::new(now_millis()),
            update_gate: AsyncRwLock::new(()),
        });
        Self::spawn_reaper(&mgr);
        mgr
    }

    pub fn new_unstarted(config: &crate::config::Config) -> Arc<Self> {
        let min_workers = config.gateway.workers.max(1);
        let max_workers = config.gateway.max_workers.max(min_workers);
        let session_store = Arc::new(SessionStore::open(
            resolve_base_home(&config.acp).join(".acpbox-sessions"),
        ));
        let mut map = BTreeMap::new();
        for i in 0..min_workers {
            map.insert(
                i,
                Worker::new_unstarted(
                    i,
                    config.acp.clone(),
                    max_workers,
                    config.gateway.mcp_timeout_secs,
                ),
            );
        }
        let mgr = Arc::new(Self {
            acp_config: config.acp.clone(),
            min_workers,
            max_workers,
            mcp_timeout_secs: config.gateway.mcp_timeout_secs,
            next_worker_id: AtomicUsize::new(min_workers),
            workers: StdRwLock::new(map),
            scale_lock: AsyncMutex::new(()),
            sessions: StdRwLock::new(HashMap::new()),
            call_to_session: StdRwLock::new(HashMap::new()),
            responses_history: StdRwLock::new(HashMap::new()),
            responses_objects: AsyncMutex::new(HashMap::new()),
            active_responses: AsyncMutex::new(HashMap::new()),
            files: crate::files::FileStore::new(),
            mcp_base_url: OnceLock::new(),
            session_ttl: Duration::from_secs(config.gateway.session_ttl_secs),
            turn_timeout: Duration::from_secs(config.gateway.turn_timeout_secs),
            max_sessions: config.gateway.max_sessions.max(1),
            session_store,
            auto_update: config.gateway.auto_update,
            auto_update_interval: Duration::from_secs(config.gateway.auto_update_interval_secs),
            auto_update_command: config.gateway.auto_update_command.clone(),
            last_auto_update_ms: AtomicU64::new(now_millis()),
            update_gate: AsyncRwLock::new(()),
        });
        Self::spawn_reaper(&mgr);
        mgr
    }

    pub async fn start_workers(&self) -> Result<()> {
        let base_url = self.mcp_base_url().to_string();
        let workers = self.workers();
        for worker in workers {
            worker
                .start_agent(&base_url)
                .await
                .map_err(|e| anyhow!("worker {} failed to start: {e}", worker.id))?;
            tracing::info!(worker = worker.id, "ACP agent worker started");
        }
        Ok(())
    }

    pub fn get_worker(&self, worker_id: usize) -> Option<Arc<Worker>> {
        self.workers
            .read()
            .ok()
            .and_then(|map| map.get(&worker_id).cloned())
    }

    pub fn set_mcp_base_url(&self, base_url: String) {
        let _ = self.mcp_base_url.set(base_url);
    }

    pub fn mcp_base_url(&self) -> &str {
        self.mcp_base_url
            .get()
            .map(String::as_str)
            .unwrap_or("http://127.0.0.1:8080")
    }

    pub fn workers(&self) -> Vec<Arc<Worker>> {
        self.workers
            .read()
            .map(|map| map.values().cloned().collect())
            .unwrap_or_default()
    }

    pub fn session_ttl(&self) -> Duration {
        self.session_ttl
    }

    pub fn session_store(&self) -> &Arc<SessionStore> {
        &self.session_store
    }

    pub fn get_session(&self, mcp_id: &str) -> Option<Arc<SessionState>> {
        self.sessions
            .read()
            .ok()
            .and_then(|map| map.get(mcp_id).cloned())
            .filter(|s| !s.is_closed())
    }

    pub fn remember_response_history(
        &self,
        response_id: String,
        mcp_session_id: Option<String>,
        transcript: Vec<NormalizedMessage>,
    ) {
        if let Ok(mut map) = self.responses_history.write() {
            if map.len() >= self.max_sessions * 2 {
                if let Some(arbitrary_key) = map.keys().next().cloned() {
                    map.remove(&arbitrary_key);
                }
            }
            map.insert(response_id, (mcp_session_id, transcript));
        }
    }

    pub fn lookup_response_history(
        &self,
        previous_response_id: &str,
    ) -> Option<(Option<String>, Vec<NormalizedMessage>)> {
        self.responses_history
            .read()
            .ok()
            .and_then(|map| map.get(previous_response_id).cloned())
    }

    pub fn files(&self) -> &crate::files::FileStore {
        &self.files
    }

    pub async fn store_response_object(&self, id: String, body: Value) {
        let mut map = self.responses_objects.lock().await;
        if map.len() >= MAX_RESPONSE_OBJECTS {
            if let Some(arbitrary_key) = map.keys().next().cloned() {
                map.remove(&arbitrary_key);
            }
        }
        map.insert(id, body);
    }

    pub async fn get_response_object(&self, id: &str) -> Option<Value> {
        self.responses_objects.lock().await.get(id).cloned()
    }

    pub async fn delete_response(&self, id: &str) -> bool {
        let had_object = self.responses_objects.lock().await.remove(id).is_some();
        let had_history = self
            .responses_history
            .write()
            .map(|mut map| map.remove(id).is_some())
            .unwrap_or(false);
        had_object || had_history
    }

    pub async fn register_active_response(&self, id: String) -> watch::Receiver<bool> {
        let (tx, rx) = watch::channel(false);
        self.active_responses.lock().await.insert(id, tx);
        rx
    }

    pub async fn unregister_active_response(&self, id: &str) {
        self.active_responses.lock().await.remove(id);
    }

    pub async fn cancel_active_response(&self, id: &str) -> bool {
        match self.active_responses.lock().await.get(id) {
            Some(tx) => tx.send(true).is_ok(),
            None => false,
        }
    }

    /// Called by `POST /mcp/{session_id}` when the ACP agent invokes `tools/call`.
    pub fn enqueue_tool_call(
        &self,
        session: &Arc<SessionState>,
        call: PendingToolCall,
    ) -> Result<(), String> {
        session.touch();
        session.send_event(PromptEvent::ToolCall(call))
    }

    fn register_inflight_call(&self, call_id: &str, mcp_id: &str) {
        if let Ok(mut map) = self.call_to_session.write() {
            map.insert(call_id.to_string(), mcp_id.to_string());
        }
    }

    fn unregister_inflight_call(&self, call_id: &str) {
        if let Ok(mut map) = self.call_to_session.write() {
            map.remove(call_id);
        }
    }

    fn find_idle_worker(&self) -> Option<Arc<Worker>> {
        self.workers
            .read()
            .ok()?
            .values()
            .filter(|w| !w.is_turn_busy())
            .min_by_key(|w| w.active_sessions.load(Ordering::Relaxed))
            .cloned()
    }

    fn pick_least_loaded_worker(&self) -> Arc<Worker> {
        self.workers
            .read()
            .ok()
            .and_then(|map| {
                map.values()
                    .min_by_key(|w| (w.is_turn_busy(), w.active_sessions.load(Ordering::Relaxed)))
                    .cloned()
            })
            .expect("at least one worker configured")
    }

    async fn pick_or_spawn_worker(&self) -> Result<Arc<Worker>, ApiError> {
        if let Some(idle) = self.find_idle_worker() {
            idle.touch_used();
            return Ok(idle);
        }

        let _scale_guard = self.scale_lock.lock().await;
        if let Some(idle) = self.find_idle_worker() {
            idle.touch_used();
            return Ok(idle);
        }

        let current_count = self.workers.read().map(|m| m.len()).unwrap_or(0);
        if current_count < self.max_workers {
            let id = self.next_worker_id.fetch_add(1, Ordering::Relaxed);
            let worker = Worker::new_unstarted(
                id,
                self.acp_config.clone(),
                self.max_workers,
                self.mcp_timeout_secs,
            );
            if let Ok(mut map) = self.workers.write() {
                map.insert(id, Arc::clone(&worker));
            }
            let base_url = self.mcp_base_url().to_string();
            if let Err(e) = worker.start_agent(&base_url).await {
                if let Ok(mut map) = self.workers.write() {
                    map.remove(&id);
                }
                return Err(ApiError::server_error(format!(
                    "failed to spawn dynamic ACP worker {id}: {e}"
                )));
            }
            tracing::info!(
                worker = id,
                total_workers = current_count + 1,
                max_workers = self.max_workers,
                "dynamically spawned ACP worker"
            );
            worker.touch_used();
            return Ok(worker);
        }

        let fallback = self.pick_least_loaded_worker();
        fallback.touch_used();
        Ok(fallback)
    }

    pub fn has_active_sessions(&self) -> bool {
        if !self.sessions.read().unwrap().is_empty() {
            return true;
        }
        self.workers.read().unwrap().values().any(|worker| {
            worker.active_sessions.load(Ordering::Acquire) > 0
                || match worker.turn_owner.try_lock() {
                    Ok(guard) => guard.is_some(),
                    Err(_) => true,
                }
        })
    }

    fn resolve_auto_update_command(&self) -> Option<Vec<String>> {
        if !self.auto_update_command.is_empty() {
            return Some(self.auto_update_command.clone());
        }
        let bin = self.acp_config.command.first()?;
        Some(vec![bin.clone(), "update".to_string()])
    }

    pub async fn try_auto_update_if_idle(&self) -> bool {
        if self.has_active_sessions() {
            return false;
        }
        let _write_guard = match self.update_gate.try_write() {
            Ok(g) => g,
            Err(_) => return false,
        };
        if self.has_active_sessions() {
            return false;
        }
        let Some(cmd) = self.resolve_auto_update_command() else {
            return false;
        };
        if cmd.is_empty() {
            return false;
        }
        self.last_auto_update_ms
            .store(now_millis(), Ordering::Release);
        let workers: Vec<Arc<Worker>> = self.workers.read().unwrap().values().cloned().collect();
        for worker in &workers {
            worker.stop().await;
        }
        let spawn_result = tokio::time::timeout(
            Duration::from_secs(120),
            tokio::process::Command::new(&cmd[0])
                .args(&cmd[1..])
                .envs(&self.acp_config.env)
                .stdin(Stdio::null())
                .output(),
        )
        .await;
        match spawn_result {
            Ok(Ok(out)) => {
                if out.status.success() {
                    tracing::info!(exit_code = ?out.status.code(), "AGY auto-update completed");
                } else {
                    tracing::warn!(
                        exit_code = ?out.status.code(),
                        stdout = %truncate(&String::from_utf8_lossy(&out.stdout), 500),
                        stderr = %truncate(&String::from_utf8_lossy(&out.stderr), 500),
                        "AGY auto-update failed"
                    );
                }
            }
            Ok(Err(e)) => {
                tracing::warn!(error = %e, "AGY auto-update command failed to spawn");
            }
            Err(_) => {
                tracing::warn!("AGY auto-update timed out after 120s");
            }
        }
        for worker in workers.iter().filter(|w| w.id < self.min_workers) {
            if let Err(err) = worker.ensure_agent().await {
                tracing::warn!(worker = worker.id, error = %err, "failed to restart ACP agent after auto-update");
            }
        }
        true
    }

    /// Acquire or create the appropriate `SessionState` for an incoming OpenAI request:
    /// 1. Match active suspended `tool_call_id`s -> unblock suspended MCP `tools/call` futures.
    /// 2. Or match an idle session whose committed conversation prefix + tools match -> send delta prompt.
    /// 3. Or create a fresh ACP session + temporary `/mcp/{session_id}` endpoint -> send initial prompt.
    pub async fn prepare_turn(
        self: &Arc<Self>,
        input: TurnInput<'_>,
    ) -> Result<PreparedTurn, ApiError> {
        let _update_guard = self.update_gate.read().await;
        let incoming_fingerprints = fingerprint_messages(&input.messages);

        // 1. Check if any incoming Tool message resolves an in-flight suspended MCP tool call.
        if let Some(prepared) = self
            .try_resume_suspended_tool_turn(&input, &incoming_fingerprints)
            .await?
        {
            return Ok(prepared);
        }

        // 1b. If the client crashed/restarted mid-tool-call and sent a follow-up or retry
        // without the lost tool_call_id, cancel the stalled prompt and recover on the same
        // live ACP session (or close it cleanly to free the worker if cancel times out).
        if let Some(prepared) = self
            .try_recover_abandoned_tool_session(&input, &incoming_fingerprints)
            .await?
        {
            return Ok(prepared);
        }

        // 2. Check if an idle existing session matches the committed prefix and MCP tool definitions.
        if let Some(prepared) = self
            .try_continue_idle_session(&input, &incoming_fingerprints)
            .await?
        {
            return Ok(prepared);
        }

        // 2a. No exact idle match: try forking a session that advertises `session/fork`.
        if let Some(prepared) = self
            .try_fork_idle_session(&input, &incoming_fingerprints)
            .await?
        {
            return Ok(prepared);
        }

        // 2b. Try restoring a previously archived matching conversation from disk.
        if let Some(prepared) = self
            .try_restore_archived_session(&input, &incoming_fingerprints)
            .await?
        {
            return Ok(prepared);
        }

        // 3. If an explicit session_key was given and an older incompatible/aborted session had it, close it.
        if let Some(ref key) = input.session_key {
            self.evict_sessions_with_key(key).await;
        }

        // Log diagnostics when a multi-turn request could not reuse any live or archived session.
        self.log_multi_turn_session_miss(&input, &incoming_fingerprints);

        // 4. Create a brand new session + temporary MCP endpoint.
        self.start_fresh_session(input, incoming_fingerprints).await
    }

    fn log_multi_turn_session_miss(&self, input: &TurnInput<'_>, incoming_fingerprints: &[String]) {
        let Some(inc_start) = incoming_fingerprints
            .iter()
            .position(|fp| !fp.starts_with("sys:"))
        else {
            return;
        };
        let inc_conv = &incoming_fingerprints[inc_start..];
        if inc_conv.len() <= 1 {
            return;
        }

        let live_sessions: Vec<Arc<SessionState>> = self
            .sessions
            .read()
            .map(|m| m.values().filter(|s| !s.is_closed()).cloned().collect())
            .unwrap_or_default();
        let archived_sessions = self.session_store.snapshot_for_diagnostics();

        struct BestMiss {
            source: &'static str,
            sid: String,
            shared_prefix: usize,
            cand_conv_len: usize,
            first_mismatch_idx: Option<usize>,
            cand_tools: usize,
            has_reasoning: bool,
            busy: bool,
            key_mismatch: bool,
        }

        let mut best: Option<BestMiss> = None;
        let mut consider = |source: &'static str,
                            sid: String,
                            session_key: Option<&str>,
                            fps: &[String],
                            cand_tools: usize,
                            has_reasoning: bool,
                            busy: bool| {
            let key_mismatch = match input.session_key.as_deref() {
                Some(k) => session_key.is_some_and(|ck| ck != k),
                None => session_key.is_some(),
            };
            let Some(c_start) = fps.iter().position(|fp| !fp.starts_with("sys:")) else {
                return;
            };
            let c_conv = &fps[c_start..];
            let mut shared = 0usize;
            while shared < c_conv.len()
                && shared < inc_conv.len()
                && c_conv[shared] == inc_conv[shared]
            {
                shared += 1;
            }
            let first_mismatch_idx = if shared < c_conv.len() && shared < inc_conv.len() {
                Some(inc_start + shared)
            } else {
                None
            };
            let better = match &best {
                None => true,
                Some(cur) => (shared, c_conv.len()) > (cur.shared_prefix, cur.cand_conv_len),
            };
            if better {
                best = Some(BestMiss {
                    source,
                    sid,
                    shared_prefix: shared,
                    cand_conv_len: c_conv.len(),
                    first_mismatch_idx,
                    cand_tools,
                    has_reasoning,
                    busy,
                    key_mismatch,
                });
            }
        };

        for s in &live_sessions {
            let sid = s.acp_session_id();
            let tools_len = s.mcp_tools().len();
            if let Ok(t) = s.turn.try_lock() {
                let busy = t.prompt_active || !t.inflight_calls.is_empty();
                let fps = if !t.committed_fingerprints.is_empty() {
                    &t.committed_fingerprints
                } else {
                    &t.suspended_fingerprints
                };
                consider(
                    "live",
                    sid,
                    s.session_key.as_deref(),
                    fps,
                    tools_len,
                    t.committed_last_reasoning.is_some(),
                    busy,
                );
            }
        }
        for a in &archived_sessions {
            consider(
                "archived",
                a.acp_session_id.clone(),
                a.session_key.as_deref(),
                &a.committed_fingerprints,
                a.tools.len(),
                a.last_assistant_reasoning.is_some(),
                false,
            );
        }

        if let Some(b) = best {
            tracing::info!(
                incoming_msgs = incoming_fingerprints.len(),
                incoming_conv_msgs = inc_conv.len(),
                incoming_tools = input.mcp_tools.len(),
                live_sessions = live_sessions.len(),
                archived_sessions = archived_sessions.len(),
                best_source = b.source,
                best_sid = %b.sid,
                best_shared_conv_prefix = b.shared_prefix,
                best_cand_conv_msgs = b.cand_conv_len,
                first_mismatch_idx = ?b.first_mismatch_idx,
                best_cand_tools = b.cand_tools,
                best_has_reasoning = b.has_reasoning,
                best_busy = b.busy,
                best_key_mismatch = b.key_mismatch,
                "multi-turn request missed existing sessions; starting fresh session"
            );
        } else {
            tracing::info!(
                incoming_msgs = incoming_fingerprints.len(),
                incoming_conv_msgs = inc_conv.len(),
                incoming_tools = input.mcp_tools.len(),
                live_sessions = live_sessions.len(),
                archived_sessions = archived_sessions.len(),
                "multi-turn request found no candidate sessions; starting fresh session"
            );
        }
    }

    async fn try_resume_suspended_tool_turn(
        self: &Arc<Self>,
        input: &TurnInput<'_>,
        incoming_fingerprints: &[String],
    ) -> Result<Option<PreparedTurn>, ApiError> {
        // Scan messages for tool results whose `tool_call_id` belongs to an active session.
        let mut target_mcp_id: Option<String> = None;
        let mut last_matched_idx = 0usize;

        {
            let call_map = self
                .call_to_session
                .read()
                .map_err(|_| ApiError::server_error("session call map poisoned"))?;
            for (idx, msg) in input.messages.iter().enumerate() {
                if let NormalizedMessage::Tool { tool_call_id, .. } = msg {
                    if let Some(mcp_id) = call_map.get(tool_call_id) {
                        target_mcp_id = Some(mcp_id.clone());
                        last_matched_idx = idx;
                    }
                }
            }
        }

        let Some(mcp_id) = target_mcp_id else {
            return Ok(None);
        };
        let Some(session) = self.get_session(&mcp_id) else {
            return Ok(None);
        };
        if session.agent.is_dead().await {
            self.close_and_remove_session_with_archive(&mcp_id, false, true)
                .await;
            return Ok(None);
        }

        let mut turn = Arc::clone(&session.turn).lock_owned().await;
        if turn.inflight_calls.is_empty() {
            return Ok(None);
        }

        // If the client also appended new user message(s) after the tool outputs, validate
        // and prepare the follow-up BEFORE mutating/unblocking in-flight tool calls.
        let trailing_slice = &input.messages[last_matched_idx + 1..];
        let has_trailing_user = trailing_slice
            .iter()
            .any(|m| matches!(m, NormalizedMessage::User { .. }));
        let trailing_followup = if has_trailing_user {
            let blocks = build_delta_acp_blocks_with_options(
                trailing_slice,
                !input.mcp_tools.is_empty(),
                input.tool_choice,
                input.parallel_tool_calls,
                input.response_format,
            );
            validate_acp_prompt_size(&blocks, false)?;
            warn_unsupported_attachments(session.agent.capabilities(), trailing_slice);
            Some(FollowupPrompt { blocks })
        } else {
            None
        };

        session.touch();
        session.set_mcp_tools(input.mcp_tools.clone());
        turn.suspended_fingerprints.clear();

        // Deliver all matching tool outputs to their suspended oneshot channels.
        for msg in &input.messages {
            if let NormalizedMessage::Tool {
                tool_call_id,
                result,
                ..
            } = msg
            {
                if let Some(tx) = turn.inflight_calls.remove(tool_call_id) {
                    self.unregister_inflight_call(tool_call_id);
                    tracing::debug!(
                        mcp_session = %mcp_id,
                        call_id = %tool_call_id,
                        "resuming suspended MCP tool call with client tool output"
                    );
                    let _ = tx.send(result.clone());
                }
            }
        }

        // Never leave orphaned parallel tool calls blocked if the client omitted one.
        for (skipped_id, tx) in turn.inflight_calls.drain() {
            self.unregister_inflight_call(&skipped_id);
            tracing::warn!(
                mcp_session = %mcp_id,
                call_id = %skipped_id,
                "client omitted result for parallel tool call; completing with cancellation notice"
            );
            let _ = tx.send(McpToolResult::text(
                "Tool call was skipped or cancelled by the client.",
                true,
            ));
        }

        session.worker.acquire_turn_slot(&session).await;

        let guard = ActiveStepGuard::new(Arc::clone(self), mcp_id);
        Ok(Some(PreparedTurn {
            sessions: Arc::clone(self),
            session,
            turn,
            incoming_fingerprints: incoming_fingerprints.to_vec(),
            trailing_followup,
            step_timeout: self.turn_timeout,
            guard,
        }))
    }

    /// Detect a live ACP session that suspended on MCP tool call(s) which the client never
    /// returned (e.g. client crash/restart), cancel the stalled prompt, unblock its MCP
    /// handler, and continue the conversation on the same live ACP session with only the delta.
    ///
    /// If cancellation fails or times out, the orphaned session is closed immediately so its
    /// worker slot is freed before falling through to fresh-session creation.
    async fn try_recover_abandoned_tool_session(
        self: &Arc<Self>,
        input: &TurnInput<'_>,
        incoming_fingerprints: &[String],
    ) -> Result<Option<PreparedTurn>, ApiError> {
        let mut candidates: Vec<Arc<SessionState>> = self
            .sessions
            .read()
            .map(|map| map.values().filter(|s| !s.is_closed()).cloned().collect())
            .unwrap_or_default();

        candidates.sort_by(|a, b| {
            let a_key_match = input.session_key.is_some() && a.session_key == input.session_key;
            let b_key_match = input.session_key.is_some() && b.session_key == input.session_key;
            let a_tools_match = a.mcp_tools() == input.mcp_tools;
            let b_tools_match = b.mcp_tools() == input.mcp_tools;
            b_key_match
                .cmp(&a_key_match)
                .then_with(|| b_tools_match.cmp(&a_tools_match))
                .then_with(|| b.last_active_ms().cmp(&a.last_active_ms()))
        });

        for candidate in candidates {
            if let Some(ref req_key) = input.session_key {
                if candidate.session_key.as_ref().is_some_and(|k| k != req_key) {
                    continue;
                }
            } else if candidate.session_key.is_some() {
                continue;
            }

            if candidate.agent.is_dead().await {
                continue;
            }

            let Ok(mut turn) = Arc::clone(&candidate.turn).try_lock_owned() else {
                continue;
            };
            if turn.inflight_calls.is_empty() || turn.suspended_fingerprints.is_empty() {
                continue;
            }
            let Some(delta_start) =
                match_suspended_prefix(&turn.suspended_fingerprints, incoming_fingerprints)
            else {
                continue;
            };

            let retry_msg;
            let delta_slice: &[NormalizedMessage] = if delta_start < input.messages.len() {
                &input.messages[delta_start..]
            } else {
                retry_msg = [NormalizedMessage::User {
                    text: "The previous tool call was interrupted before completing. Continue from where you left off."
                        .to_string(),
                    attachments: Vec::new(),
                }];
                &retry_msg
            };

            let prev_had_tools = !candidate.mcp_tools().is_empty();
            let now_has_tools = !input.mcp_tools.is_empty();
            let delta_blocks = build_delta_acp_blocks_with_tool_transition(
                delta_slice,
                prev_had_tools,
                now_has_tools,
                input.tool_choice,
                input.parallel_tool_calls,
                input.response_format,
            );
            validate_acp_prompt_size(&delta_blocks, false)?;

            let acp_sid = candidate.acp_session_id();
            let mcp_id = candidate.mcp_id().to_string();
            let abandoned_calls = turn.inflight_calls.len();
            tracing::info!(
                mcp_session = %mcp_id,
                acp_session = %acp_sid,
                abandoned_calls,
                "recovering suspended ACP session after abandoned tool call"
            );

            // 1. Tell the ACP agent to cancel the stalled prompt BEFORE unblocking MCP tool
            //    calls so it does not kick off a new LLM generation on the cancelled step.
            let cancel_res = if !acp_sid.is_empty() {
                candidate.agent.session_cancel(&acp_sid).await
            } else {
                Err(anyhow!("missing ACP session id"))
            };

            // 2. Unblock any suspended MCP `tools/call` HTTP handlers immediately.
            for (call_id, tx) in turn.inflight_calls.drain() {
                self.unregister_inflight_call(&call_id);
                let _ = tx.send(McpToolResult::text(
                    "Tool call was cancelled because the client disconnected or crashed before returning a result.",
                    true,
                ));
            }
            turn.suspended_fingerprints.clear();

            // 3. Wait briefly for the cancelled `session/prompt` task to settle.
            let settled = if let Some(mut handle) = turn.prompt_task.take() {
                match tokio::time::timeout(ABANDONED_CANCEL_TIMEOUT, &mut handle).await {
                    Ok(_) => true,
                    Err(_) => {
                        handle.abort();
                        false
                    }
                }
            } else {
                true
            };
            turn.prompt_active = false;

            if cancel_res.is_err() || !settled || candidate.agent.is_dead().await {
                tracing::warn!(
                    mcp_session = %mcp_id,
                    acp_session = %acp_sid,
                    cancel_ok = cancel_res.is_ok(),
                    settled,
                    "abandoned tool session did not cancel cleanly; closing orphaned session to free worker"
                );
                drop(turn);
                self.close_and_remove_session_with_archive(&mcp_id, true, true)
                    .await;
                return Ok(None);
            }

            // 4. Reuse the same live ACP session with only the delta messages.
            candidate.touch();
            candidate.set_mcp_tools(input.mcp_tools.clone());
            warn_unsupported_attachments(candidate.agent.capabilities(), delta_slice);
            if now_has_tools {
                candidate.worker.acquire_turn_slot(&candidate).await;
            } else {
                candidate.worker.release_turn_slot(&mcp_id).await;
            }
            if !input.model.is_empty() && turn.current_model != input.model {
                let meta = candidate
                    .acp_meta
                    .read()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                candidate
                    .agent
                    .select_model(&acp_sid, &meta, input.model, Duration::from_secs(15))
                    .await;
                turn.current_model = input.model.to_string();
            }
            if let Some(effort) = input.reasoning_effort {
                let meta = candidate
                    .acp_meta
                    .read()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                candidate
                    .agent
                    .select_thought_level(&acp_sid, &meta, effort, Duration::from_secs(15))
                    .await;
            }

            turn.last_usage = Usage::default();
            spawn_prompt_on_session(&candidate, &mut turn, delta_blocks);

            let guard = ActiveStepGuard::new(Arc::clone(self), mcp_id);
            return Ok(Some(PreparedTurn {
                sessions: Arc::clone(self),
                session: candidate,
                turn,
                incoming_fingerprints: incoming_fingerprints.to_vec(),
                trailing_followup: None,
                step_timeout: self.turn_timeout,
                guard,
            }));
        }

        Ok(None)
    }

    async fn try_continue_idle_session(
        self: &Arc<Self>,
        input: &TurnInput<'_>,
        incoming_fingerprints: &[String],
    ) -> Result<Option<PreparedTurn>, ApiError> {
        if self.session_ttl.is_zero() {
            return Ok(None);
        }

        let mut candidates: Vec<Arc<SessionState>> = self
            .sessions
            .read()
            .map(|map| map.values().filter(|s| !s.is_closed()).cloned().collect())
            .unwrap_or_default();

        // Prefer matching explicit session_key first, then exact tool match, then most recently active.
        candidates.sort_by(|a, b| {
            let a_key_match = input.session_key.is_some() && a.session_key == input.session_key;
            let b_key_match = input.session_key.is_some() && b.session_key == input.session_key;
            let a_tools_match = a.mcp_tools() == input.mcp_tools;
            let b_tools_match = b.mcp_tools() == input.mcp_tools;
            b_key_match
                .cmp(&a_key_match)
                .then_with(|| b_tools_match.cmp(&a_tools_match))
                .then_with(|| b.last_active_ms().cmp(&a.last_active_ms()))
        });

        for candidate in candidates {
            if let Some(ref req_key) = input.session_key {
                if candidate.session_key.as_ref().is_some_and(|k| k != req_key) {
                    continue;
                }
            } else if candidate.session_key.is_some() {
                continue;
            }

            if candidate.agent.is_dead().await {
                continue;
            }

            let Ok(mut turn) = Arc::clone(&candidate.turn).try_lock_owned() else {
                continue;
            };
            if turn.prompt_active || !turn.inflight_calls.is_empty() {
                continue;
            }

            let Some(delta_start) = match_committed_prefix(
                &turn.committed_fingerprints,
                incoming_fingerprints,
                turn.committed_last_reasoning.as_deref(),
            ) else {
                continue;
            };

            let prev_had_tools = !candidate.mcp_tools().is_empty();
            let now_has_tools = !input.mcp_tools.is_empty();
            let delta_blocks = build_delta_acp_blocks_with_tool_transition(
                &input.messages[delta_start..],
                prev_had_tools,
                now_has_tools,
                input.tool_choice,
                input.parallel_tool_calls,
                input.response_format,
            );
            validate_acp_prompt_size(&delta_blocks, false)?;

            // Prefix matches! Update tools if changed, switch model if changed, and send only the delta messages.
            candidate.touch();
            candidate.set_mcp_tools(input.mcp_tools.clone());
            warn_unsupported_attachments(
                candidate.agent.capabilities(),
                &input.messages[delta_start..],
            );
            if now_has_tools {
                candidate.worker.acquire_turn_slot(&candidate).await;
            }
            let acp_sid = candidate.acp_session_id();
            if turn.current_model != input.model {
                let meta = candidate
                    .acp_meta
                    .read()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                candidate
                    .agent
                    .select_model(&acp_sid, &meta, input.model, Duration::from_secs(15))
                    .await;
                turn.current_model = input.model.to_string();
            }
            if let Some(effort) = input.reasoning_effort {
                let meta = candidate
                    .acp_meta
                    .read()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                candidate
                    .agent
                    .select_thought_level(&acp_sid, &meta, effort, Duration::from_secs(15))
                    .await;
            }

            turn.last_usage = Usage::default();
            spawn_prompt_on_session(&candidate, &mut turn, delta_blocks);

            let guard = ActiveStepGuard::new(Arc::clone(self), candidate.mcp_id().to_string());
            return Ok(Some(PreparedTurn {
                sessions: Arc::clone(self),
                session: candidate,
                turn,
                incoming_fingerprints: incoming_fingerprints.to_vec(),
                trailing_followup: None,
                step_timeout: self.turn_timeout,
                guard,
            }));
        }

        Ok(None)
    }

    /// Attempt to fork an idle session whose committed conversation is a strict prefix of the
    /// incoming one when the agent advertises `session/fork`, so branched conversations do not
    /// have to replay the full history. Any error falls through to fresh-session creation.
    async fn try_fork_idle_session(
        self: &Arc<Self>,
        input: &TurnInput<'_>,
        incoming_fingerprints: &[String],
    ) -> Result<Option<PreparedTurn>, ApiError> {
        if self.session_ttl.is_zero() {
            return Ok(None);
        }

        let mut candidates: Vec<Arc<SessionState>> = self
            .sessions
            .read()
            .map(|map| map.values().filter(|s| !s.is_closed()).cloned().collect())
            .unwrap_or_default();

        // Prefer matching explicit session_key first, then exact tool match, then most recently active.
        candidates.sort_by(|a, b| {
            let a_key_match = input.session_key.is_some() && a.session_key == input.session_key;
            let b_key_match = input.session_key.is_some() && b.session_key == input.session_key;
            let a_tools_match = a.mcp_tools() == input.mcp_tools;
            let b_tools_match = b.mcp_tools() == input.mcp_tools;
            b_key_match
                .cmp(&a_key_match)
                .then_with(|| b_tools_match.cmp(&a_tools_match))
                .then_with(|| b.last_active_ms().cmp(&a.last_active_ms()))
        });

        for candidate in candidates {
            if let Some(ref req_key) = input.session_key {
                if candidate.session_key.as_ref().is_some_and(|k| k != req_key) {
                    continue;
                }
            } else if candidate.session_key.is_some() {
                continue;
            }

            if !candidate.agent.capabilities().session_fork {
                continue;
            }
            if candidate.agent.is_dead().await {
                continue;
            }

            let (parent_committed, parent_reasoning, parent_model) = {
                let Ok(parent_turn) = Arc::clone(&candidate.turn).try_lock_owned() else {
                    continue;
                };
                if parent_turn.prompt_active || !parent_turn.inflight_calls.is_empty() {
                    continue;
                }
                (
                    parent_turn.committed_fingerprints.clone(),
                    parent_turn.committed_last_reasoning.clone(),
                    parent_turn.current_model.clone(),
                )
            };

            let Some(delta_start) = match_committed_prefix(
                &parent_committed,
                incoming_fingerprints,
                parent_reasoning.as_deref(),
            ) else {
                continue;
            };
            let prev_had_tools = !candidate.mcp_tools().is_empty();
            let with_mcp_tools = !input.mcp_tools.is_empty();
            let delta_blocks = build_delta_acp_blocks_with_tool_transition(
                &input.messages[delta_start..],
                prev_had_tools,
                with_mcp_tools,
                input.tool_choice,
                input.parallel_tool_calls,
                input.response_format,
            );
            validate_acp_prompt_size(&delta_blocks, false)?;

            // Strict prefix only: the exact-continuation case is handled by step 2.
            let parent_acp_sid = candidate.acp_session_id();
            let (new_sid, new_meta) = match candidate
                .agent
                .session_fork(&parent_acp_sid, Vec::new(), self.turn_timeout)
                .await
            {
                Ok(res) => res,
                Err(e) => {
                    tracing::warn!(error = %e, "failed to fork idle session; falling back to fresh session");
                    return Ok(None);
                }
            };

            let mcp_id = uuid::Uuid::new_v4().simple().to_string();
            let (dummy_tx, dummy_rx) = mpsc::unbounded_channel();
            drop(dummy_tx);

            let session = Arc::new(SessionState {
                mcp_id: mcp_id.clone(),
                session_key: input.session_key.clone(),
                worker: Arc::clone(&candidate.worker),
                agent: Arc::clone(&candidate.agent),
                acp_session_id: StdRwLock::new(new_sid.clone()),
                acp_meta: StdRwLock::new(new_meta.clone()),
                tools: StdRwLock::new(input.mcp_tools.clone()),
                event_tx: StdMutex::new(None),
                last_active_ms: AtomicU64::new(now_millis()),
                closed: AtomicBool::new(false),
                turn: Arc::new(AsyncMutex::new(SessionTurnState {
                    current_model: parent_model,
                    prompt_active: false,
                    prompt_task: None,
                    event_rx: dummy_rx,
                    inflight_calls: HashMap::new(),
                    suspended_fingerprints: Vec::new(),
                    committed_fingerprints: parent_committed,
                    committed_last_reasoning: parent_reasoning,
                    last_usage: Usage::default(),
                })),
            });

            candidate.touch();
            candidate
                .worker
                .active_sessions
                .fetch_add(1, Ordering::Relaxed);
            if let Ok(mut map) = self.sessions.write() {
                map.insert(mcp_id.clone(), Arc::clone(&session));
            }

            let mut turn = Arc::clone(&session.turn).lock_owned().await;
            if with_mcp_tools {
                candidate.worker.acquire_turn_slot(&session).await;
            }
            candidate.worker.remember_meta(&new_meta).await;

            if !input.model.is_empty() && input.model != turn.current_model {
                candidate
                    .agent
                    .select_model(&new_sid, &new_meta, input.model, Duration::from_secs(15))
                    .await;
                turn.current_model = input.model.to_string();
            }
            if let Some(effort) = input.reasoning_effort {
                candidate
                    .agent
                    .select_thought_level(&new_sid, &new_meta, effort, Duration::from_secs(15))
                    .await;
            }
            warn_unsupported_attachments(
                candidate.agent.capabilities(),
                &input.messages[delta_start..],
            );

            spawn_prompt_on_session(&session, &mut turn, delta_blocks);

            let guard = ActiveStepGuard::new(Arc::clone(self), mcp_id);
            return Ok(Some(PreparedTurn {
                sessions: Arc::clone(self),
                session,
                turn,
                incoming_fingerprints: incoming_fingerprints.to_vec(),
                trailing_followup: None,
                step_timeout: self.turn_timeout,
                guard,
            }));
        }

        Ok(None)
    }

    /// Attempt to restore a previously archived conversation from disk when no live idle
    /// session matched and an explicit key did not diverge it. Returns `Ok(None)` when there
    /// is nothing restorable; caller should fall through to fresh-session creation.
    async fn try_restore_archived_session(
        self: &Arc<Self>,
        input: &TurnInput<'_>,
        incoming_fingerprints: &[String],
    ) -> Result<Option<PreparedTurn>, ApiError> {
        if self.session_ttl.is_zero() {
            return Ok(None);
        }

        let Some((meta, delta_start)) = self.session_store.find_and_claim(
            input.session_key.as_deref(),
            &input.mcp_tools,
            incoming_fingerprints,
        ) else {
            return Ok(None);
        };

        let prev_had_tools = !meta.tools.is_empty();
        let with_mcp_tools = !input.mcp_tools.is_empty();
        let delta_blocks = build_delta_acp_blocks_with_tool_transition(
            &input.messages[delta_start..],
            prev_had_tools,
            with_mcp_tools,
            input.tool_choice,
            input.parallel_tool_calls,
            input.response_format,
        );
        if delta_blocks.is_empty() {
            self.session_store.restore_claim(meta);
            return Ok(None);
        }
        if let Err(err) = validate_acp_prompt_size(&delta_blocks, false) {
            self.session_store.restore_claim(meta);
            return Err(err);
        }

        self.enforce_capacity().await;

        let worker = self.pick_or_spawn_worker().await?;
        worker.sync_auth_if_idle().await;
        let agent = worker
            .ensure_agent()
            .await
            .map_err(|e| ApiError::server_error(format!("failed to start ACP worker: {e}")))?;

        if !agent.capabilities().session_resume && !agent.capabilities().session_load {
            self.session_store.restore_claim(meta);
            return Ok(None);
        }

        // Materialize archived agy files into the worker's isolated home before resume/load.
        let store = Arc::clone(&self.session_store);
        let meta_sid = meta.acp_session_id.clone();
        let worker_home = worker.effective_home();
        match tokio::task::spawn_blocking(move || {
            store.materialize_to_worker_sync(&meta_sid, &worker_home)
        })
        .await
        {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                tracing::warn!(error = %e, "failed to materialize archived session into worker home");
                self.session_store.delete_from_disk(&meta.acp_session_id);
                return Ok(None);
            }
            Err(e) => {
                tracing::warn!(error = %e, "archive materialization task failed");
                self.session_store.delete_from_disk(&meta.acp_session_id);
                return Ok(None);
            }
        }

        // Build the live SessionState + turn from the archive metadata.
        let mcp_id = uuid::Uuid::new_v4().simple().to_string();
        let (dummy_tx, dummy_rx) = mpsc::unbounded_channel();
        drop(dummy_tx);

        let session = Arc::new(SessionState {
            mcp_id: mcp_id.clone(),
            session_key: meta.session_key.clone(),
            worker: Arc::clone(&worker),
            agent: Arc::clone(&agent),
            acp_session_id: StdRwLock::new(String::new()),
            acp_meta: StdRwLock::new(SessionMeta::default()),
            tools: StdRwLock::new(input.mcp_tools.clone()),
            event_tx: StdMutex::new(None),
            last_active_ms: AtomicU64::new(now_millis()),
            closed: AtomicBool::new(false),
            turn: Arc::new(AsyncMutex::new(SessionTurnState {
                current_model: meta.current_model.clone(),
                prompt_active: false,
                prompt_task: None,
                event_rx: dummy_rx,
                inflight_calls: HashMap::new(),
                suspended_fingerprints: Vec::new(),
                committed_fingerprints: meta.committed_fingerprints.clone(),
                committed_last_reasoning: meta.last_assistant_reasoning.clone(),
                last_usage: Usage::default(),
            })),
        });

        worker.active_sessions.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut map) = self.sessions.write() {
            map.insert(mcp_id.clone(), Arc::clone(&session));
        }

        let mut turn = Arc::clone(&session.turn).lock_owned().await;

        if with_mcp_tools {
            worker.acquire_turn_slot(&session).await;
        }

        let (sid, acp_meta, _raw) = match agent
            .session_restore(&meta.acp_session_id, Vec::new(), self.turn_timeout)
            .await
        {
            Ok(res) => res,
            Err(e) => {
                tracing::warn!(error = %e, "failed to restore archived session");
                drop(turn);
                self.close_and_remove_session_with_archive(&mcp_id, false, false)
                    .await;
                self.session_store.delete_from_disk(&meta.acp_session_id);
                return Ok(None);
            }
        };

        if let Ok(mut w) = session.acp_session_id.write() {
            *w = sid.clone();
        }
        if let Ok(mut w) = session.acp_meta.write() {
            *w = acp_meta.clone();
        }
        worker.remember_meta(&acp_meta).await;

        // Archive is now live; remove it from disk so it does not resurrect later.
        self.session_store.delete_from_disk(&meta.acp_session_id);

        // Switch model if the caller asked for something different.
        if !input.model.is_empty() && input.model != turn.current_model {
            let meta2 = session
                .acp_meta
                .read()
                .map(|g| g.clone())
                .unwrap_or_default();
            agent
                .select_model(&sid, &meta2, input.model, Duration::from_secs(15))
                .await;
            turn.current_model = input.model.to_string();
        }
        if let Some(effort) = input.reasoning_effort {
            let meta2 = session
                .acp_meta
                .read()
                .map(|g| g.clone())
                .unwrap_or_default();
            agent
                .select_thought_level(&sid, &meta2, effort, Duration::from_secs(15))
                .await;
        }
        warn_unsupported_attachments(agent.capabilities(), &input.messages[delta_start..]);

        spawn_prompt_on_session(&session, &mut turn, delta_blocks);

        let guard = ActiveStepGuard::new(Arc::clone(self), mcp_id);
        Ok(Some(PreparedTurn {
            sessions: Arc::clone(self),
            session,
            turn,
            incoming_fingerprints: incoming_fingerprints.to_vec(),
            trailing_followup: None,
            step_timeout: self.turn_timeout,
            guard,
        }))
    }

    async fn start_fresh_session(
        self: &Arc<Self>,
        input: TurnInput<'_>,
        incoming_fingerprints: Vec<String>,
    ) -> Result<PreparedTurn, ApiError> {
        self.enforce_capacity().await;

        let worker = self.pick_or_spawn_worker().await?;
        worker.sync_auth_if_idle().await;
        let agent = worker
            .ensure_agent()
            .await
            .map_err(|e| ApiError::server_error(format!("failed to start ACP worker: {e}")))?;

        let use_native_sys = agent.capabilities().antigravity_system_prompt_append;
        let sys_append = if use_native_sys {
            build_native_system_prompt(
                &input.messages,
                !input.mcp_tools.is_empty(),
                input.tool_choice,
                input.parallel_tool_calls,
                input.response_format,
            )
        } else {
            None
        };

        let with_mcp_tools = !input.mcp_tools.is_empty();
        let initial_blocks = build_initial_acp_blocks_with_options(
            &input.messages,
            with_mcp_tools,
            input.tool_choice,
            input.parallel_tool_calls,
            input.response_format,
            use_native_sys && sys_append.is_some(),
        );
        let has_history = input
            .messages
            .iter()
            .filter(|m| !matches!(m, NormalizedMessage::System(_)))
            .count()
            > 1;
        validate_acp_prompt_size(&initial_blocks, has_history)?;

        let mcp_id = uuid::Uuid::new_v4().simple().to_string();
        let (dummy_tx, dummy_rx) = mpsc::unbounded_channel();
        drop(dummy_tx);

        let session = Arc::new(SessionState {
            mcp_id: mcp_id.clone(),
            session_key: input.session_key,
            worker: Arc::clone(&worker),
            agent: Arc::clone(&agent),
            acp_session_id: StdRwLock::new(String::new()),
            acp_meta: StdRwLock::new(SessionMeta::default()),
            tools: StdRwLock::new(input.mcp_tools),
            event_tx: StdMutex::new(None),
            last_active_ms: AtomicU64::new(now_millis()),
            closed: AtomicBool::new(false),
            turn: Arc::new(AsyncMutex::new(SessionTurnState {
                current_model: input.model.to_string(),
                prompt_active: false,
                prompt_task: None,
                event_rx: dummy_rx,
                inflight_calls: HashMap::new(),
                suspended_fingerprints: Vec::new(),
                committed_fingerprints: Vec::new(),
                committed_last_reasoning: None,
                last_usage: Usage::default(),
            })),
        });

        worker.active_sessions.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut map) = self.sessions.write() {
            map.insert(mcp_id.clone(), Arc::clone(&session));
        }

        let mut turn = Arc::clone(&session.turn).lock_owned().await;

        // Bind tool-using sessions to the worker's static MCP endpoint before `session/new`
        // so any tool discovery sees only this session's tools. Tool-less sessions do not
        // need the MCP slot and can run concurrently on the same worker.
        if with_mcp_tools {
            worker.acquire_turn_slot(&session).await;
        }

        let (acp_sid, meta, _) = match agent
            .session_new_with_options(Vec::new(), sys_append.as_deref(), self.turn_timeout)
            .await
        {
            Ok(res) => res,
            Err(e) => {
                drop(turn);
                self.close_and_remove_session(&mcp_id, false).await;
                return Err(classify_agent_error(&e.to_string()));
            }
        };

        worker.remember_meta(&meta).await;
        if let Ok(mut w) = session.acp_session_id.write() {
            *w = acp_sid.clone();
        }
        if let Ok(mut w) = session.acp_meta.write() {
            *w = meta.clone();
        }

        agent
            .select_model(&acp_sid, &meta, input.model, Duration::from_secs(15))
            .await;
        if let Some(effort) = input.reasoning_effort {
            agent
                .select_thought_level(&acp_sid, &meta, effort, Duration::from_secs(15))
                .await;
        }
        warn_unsupported_attachments(agent.capabilities(), &input.messages);

        spawn_prompt_on_session(&session, &mut turn, initial_blocks);

        let guard = ActiveStepGuard::new(Arc::clone(self), mcp_id);
        Ok(PreparedTurn {
            sessions: Arc::clone(self),
            session,
            turn,
            incoming_fingerprints,
            trailing_followup: None,
            step_timeout: self.turn_timeout,
            guard,
        })
    }

    async fn evict_sessions_with_key(&self, key: &str) {
        let matching_ids: Vec<String> = self
            .sessions
            .read()
            .map(|map| {
                map.values()
                    .filter(|s| s.session_key.as_deref() == Some(key))
                    .map(|s| s.mcp_id().to_string())
                    .collect()
            })
            .unwrap_or_default();

        for id in matching_ids {
            self.close_and_remove_session(&id, true).await;
        }
        self.session_store.remove_by_session_key(key);
    }

    async fn enforce_capacity(&self) {
        let victim_id = {
            let Ok(map) = self.sessions.read() else {
                return;
            };
            if map.len() < self.max_sessions {
                None
            } else {
                // Prefer evicting an unlocked idle session first; fall back to the stalest session.
                map.values()
                    .min_by_key(|s| {
                        let is_busy = s
                            .turn
                            .try_lock()
                            .map(|t| t.prompt_active || !t.inflight_calls.is_empty())
                            .unwrap_or(true);
                        (is_busy, s.last_active_ms())
                    })
                    .map(|s| s.mcp_id().to_string())
            }
        };
        if let Some(id) = victim_id {
            self.close_and_remove_session_with_archive(&id, true, true)
                .await;
        }
    }

    pub async fn close_and_remove_session(&self, mcp_id: &str, cancel_prompt: bool) {
        self.close_and_remove_session_with_archive(mcp_id, cancel_prompt, false)
            .await;
    }

    pub async fn close_and_remove_session_with_archive(
        &self,
        mcp_id: &str,
        cancel_prompt: bool,
        archive: bool,
    ) {
        let removed = self
            .sessions
            .write()
            .ok()
            .and_then(|mut map| map.remove(mcp_id));
        let Some(session) = removed else {
            return;
        };
        if session.closed.swap(true, Ordering::SeqCst) {
            return;
        }

        // Stop new events from arriving and wake readers waiting on event_rx.
        if let Ok(mut tx_guard) = session.event_tx.lock() {
            *tx_guard = None;
        }

        // Remove any call_id mappings pointing to this session.
        if let Ok(mut call_map) = self.call_to_session.write() {
            call_map.retain(|_, sid| sid != mcp_id);
        }

        // Snapshot metadata for archival at the last committed checkpoint whenever at least one
        // turn was previously committed — even if the current turn was suspended on a slow tool
        // call or cancelled mid-flight — so long conversations are never lost on reap/cancel/error.
        let mut archive_meta: Option<ArchivedSessionMeta> = None;
        let mut prompt_task_to_join: Option<tokio::task::JoinHandle<()>> = None;
        let acp_sid_for_archive = session.acp_session_id();

        if let Ok(mut turn) =
            tokio::time::timeout(Duration::from_millis(500), session.turn.lock()).await
        {
            let was_prompt_active = turn.prompt_active || !turn.inflight_calls.is_empty();
            if archive
                && !self.session_ttl.is_zero()
                && !acp_sid_for_archive.is_empty()
                && !turn.committed_fingerprints.is_empty()
            {
                let tools = session.tools.read().map(|g| g.clone()).unwrap_or_default();
                archive_meta = Some(ArchivedSessionMeta {
                    acp_session_id: acp_sid_for_archive,
                    session_key: session.session_key.clone(),
                    tools,
                    committed_fingerprints: turn.committed_fingerprints.clone(),
                    last_assistant_reasoning: turn.committed_last_reasoning.clone(),
                    current_model: turn.current_model.clone(),
                    cwd: self.acp_config.workspace.clone(),
                    last_active_ms: session.last_active_ms(),
                    archived_at_ms: now_millis(),
                });
            }

            // Unblock both in-flight and queued sibling MCP tool calls immediately so the agent
            // does not stall waiting on orphaned HTTP tool responses.
            turn.inflight_calls.clear();
            turn.suspended_fingerprints.clear();
            turn.event_rx.close();
            while turn.event_rx.try_recv().is_ok() {}
            turn.prompt_active = false;
            if let Some(handle) = turn.prompt_task.take() {
                if archive_meta.is_some() && was_prompt_active && cancel_prompt {
                    prompt_task_to_join = Some(handle);
                } else {
                    handle.abort();
                }
            }
        }

        session
            .worker
            .active_sessions
            .fetch_sub(1, Ordering::Relaxed);

        let acp_sid = session.acp_session_id();
        if !acp_sid.is_empty() {
            if cancel_prompt {
                let _ = session.agent.session_cancel(&acp_sid).await;
            }
            if let Some(mut handle) = prompt_task_to_join {
                if tokio::time::timeout(Duration::from_secs(2), &mut handle)
                    .await
                    .is_err()
                {
                    handle.abort();
                }
            }
            session.agent.session_close(&acp_sid).await;
        }

        if let Some(meta) = archive_meta {
            let store = Arc::clone(&self.session_store);
            let worker_home = session.worker.effective_home();
            match tokio::task::spawn_blocking(move || store.archive_sync(meta, &worker_home)).await
            {
                Ok(Ok(())) => {}
                Ok(Err(e)) => tracing::warn!(error=%e, "failed to archive session"),
                Err(e) => tracing::warn!(error=%e, "archive task failed"),
            }
        }

        session.worker.release_turn_slot(&session.mcp_id).await;
    }

    pub async fn shutdown_all(&self) {
        let ids: Vec<String> = self
            .sessions
            .read()
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        for id in ids {
            self.close_and_remove_session_with_archive(&id, true, true)
                .await;
        }
        for w in self.workers() {
            w.stop().await;
        }
    }

    fn spawn_reaper(mgr: &Arc<Self>) {
        let weak = Arc::downgrade(mgr);
        let check_interval = if mgr.auto_update && !mgr.auto_update_interval.is_zero() {
            Duration::from_secs(15).min(mgr.auto_update_interval.max(Duration::from_millis(200)))
        } else {
            Duration::from_secs(15)
        };
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(check_interval);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                interval.tick().await;
                let Some(mgr) = weak.upgrade() else {
                    break;
                };
                let ttl_ms = if mgr.session_ttl.is_zero() {
                    // Even with idle TTL = 0, abandon suspended tool sessions after 2x turn_timeout.
                    (mgr.turn_timeout.as_millis() as u64)
                        .saturating_mul(2)
                        .max(60_000)
                } else {
                    mgr.session_ttl.as_millis() as u64
                };
                let cutoff = now_millis().saturating_sub(ttl_ms);
                let expired: Vec<String> = mgr
                    .sessions
                    .read()
                    .map(|map| {
                        map.values()
                            .filter(|s| s.last_active_ms() < cutoff)
                            .map(|s| s.mcp_id().to_string())
                            .collect()
                    })
                    .unwrap_or_default();
                for id in expired {
                    tracing::debug!(mcp_session = %id, "reaping expired session");
                    mgr.close_and_remove_session_with_archive(&id, true, true)
                        .await;
                }

                // Prune archives older than a week or beyond capacity (best effort).
                let store = Arc::clone(&mgr.session_store);
                let max_entries = mgr.max_sessions.max(16) * 16;
                match tokio::task::spawn_blocking(move || {
                    store.prune_expired(Duration::from_secs(7 * 24 * 3600), max_entries)
                })
                .await
                {
                    Ok(removed) => {
                        if removed > 0 {
                            tracing::info!(removed, "pruned archived sessions");
                        }
                    }
                    Err(e) => tracing::warn!(error=%e, "failed to prune archived sessions"),
                }

                // Reap dynamically scaled-up workers once they have no active sessions and
                // have been idle for the session TTL (preserving `min_workers` warm workers).
                let extra_idle: Vec<Arc<Worker>> = mgr
                    .workers
                    .write()
                    .map(|mut map| {
                        let removable_ids: Vec<usize> = map
                            .iter()
                            .filter(|(&id, w)| {
                                id >= mgr.min_workers
                                    && w.active_sessions.load(Ordering::Relaxed) == 0
                                    && !w.is_turn_busy()
                                    && w.last_used_ms() < cutoff
                            })
                            .map(|(&id, _)| id)
                            .collect();
                        removable_ids
                            .into_iter()
                            .filter_map(|id| map.remove(&id))
                            .collect()
                    })
                    .unwrap_or_default();
                for w in extra_idle {
                    tracing::info!(worker = w.id, "reaping idle dynamic ACP worker");
                    w.stop().await;
                }

                if mgr.auto_update && !mgr.auto_update_interval.is_zero() {
                    let last = mgr.last_auto_update_ms.load(Ordering::Acquire);
                    let now = now_millis();
                    if now.saturating_sub(last) >= mgr.auto_update_interval.as_millis() as u64
                        && !mgr.has_active_sessions()
                    {
                        let _ = mgr.try_auto_update_if_idle().await;
                    }
                }
            }
        });
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct RawTokenSnapshot {
    input_tokens: u64,
    output_tokens: u64,
    cached_read_tokens: u64,
    cached_write_tokens: u64,
    total_tokens: u64,
}

impl RawTokenSnapshot {
    fn is_monotonic_from(self, prev: Self) -> bool {
        self.input_tokens >= prev.input_tokens
            && self.output_tokens >= prev.output_tokens
            && self.cached_read_tokens >= prev.cached_read_tokens
            && self.cached_write_tokens >= prev.cached_write_tokens
            && self.total_tokens >= prev.total_tokens
    }

    fn checked_delta_from(self, prev: Self) -> Option<Self> {
        if !self.is_monotonic_from(prev) {
            return None;
        }
        Some(Self {
            input_tokens: self.input_tokens - prev.input_tokens,
            output_tokens: self.output_tokens - prev.output_tokens,
            cached_read_tokens: self.cached_read_tokens - prev.cached_read_tokens,
            cached_write_tokens: self.cached_write_tokens - prev.cached_write_tokens,
            total_tokens: self.total_tokens.saturating_sub(prev.total_tokens),
        })
    }

    fn effective_total(self) -> u64 {
        if self.total_tokens > 0 {
            self.total_tokens
        } else {
            self.input_tokens
                .saturating_add(self.cached_read_tokens)
                .saturating_add(self.cached_write_tokens)
                .saturating_add(self.output_tokens)
        }
    }

    fn total_input_component(self) -> u64 {
        self.input_tokens
            .saturating_add(self.cached_read_tokens)
            .saturating_add(self.cached_write_tokens)
    }
}

/// Converts a single-step raw ACP token snapshot into OpenAI-compatible [`Usage`].
///
/// OpenAI clients (such as Zed) compute context window occupancy from `prompt_tokens +
/// completion_tokens` (Chat Completions) or `input_tokens + output_tokens` (Responses),
/// with cached tokens included inside `prompt_tokens`/`input_tokens` and broken out via
/// `prompt_tokens_details`/`input_tokens_details`.
fn normalize_step_usage(
    raw: RawTokenSnapshot,
    context_used: Option<u64>,
    context_size: Option<u64>,
) -> Usage {
    let cached_total = raw
        .cached_read_tokens
        .saturating_add(raw.cached_write_tokens);
    let mut prompt_tokens = if cached_total == 0 {
        raw.input_tokens
    } else if raw.total_tokens > 0
        && raw.input_tokens.saturating_add(raw.output_tokens) == raw.total_tokens
    {
        // OpenAI-style source where `input_tokens` already includes cached tokens.
        raw.input_tokens
    } else {
        // Antigravity/Anthropic-style source where `input_tokens` excludes cached tokens.
        raw.input_tokens.saturating_add(cached_total)
    };
    let completion_tokens = raw.output_tokens;
    let total_tokens = if raw.total_tokens > 0 {
        raw.total_tokens
    } else if prompt_tokens > 0 || completion_tokens > 0 {
        prompt_tokens.saturating_add(completion_tokens)
    } else {
        context_used.unwrap_or(0)
    };

    // If the ACP notification reported `used` (or `total_tokens`) without an input/output
    // breakdown, expose it in `prompt_tokens` so OpenAI clients that sum
    // `prompt_tokens + completion_tokens` do not display a 0-token context window.
    if prompt_tokens == 0 && completion_tokens == 0 {
        if let Some(used) = context_used.filter(|&v| v > 0) {
            prompt_tokens = used;
        } else if total_tokens > 0 {
            prompt_tokens = total_tokens;
        }
    }

    let prompt_tokens_details = if raw.cached_read_tokens > 0 || raw.cached_write_tokens > 0 {
        Some(PromptTokensDetails {
            cached_tokens: (raw.cached_read_tokens > 0).then_some(raw.cached_read_tokens),
            cache_write_tokens: (raw.cached_write_tokens > 0).then_some(raw.cached_write_tokens),
        })
    } else {
        None
    };

    Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens,
        prompt_tokens_details,
        context_size,
        context_used,
    }
}

/// Tracks cumulative turn-level token counters within a single ACP `session/prompt` RPC so
/// multi-step tool turns report accurate per-step OpenAI [`Usage`] snapshots instead of
/// summing across prior tool steps or clobbering per-step metrics at turn completion.
#[derive(Debug, Default)]
struct PromptUsageTracker {
    prev_cumulative: Option<RawTokenSnapshot>,
}

impl PromptUsageTracker {
    #[allow(clippy::too_many_arguments)]
    fn on_usage_update(
        &mut self,
        used: u64,
        size: u64,
        input_tokens: Option<u64>,
        output_tokens: Option<u64>,
        total_tokens: Option<u64>,
        cached_read_tokens: Option<u64>,
        cached_write_tokens: Option<u64>,
    ) -> Usage {
        let context_size = (size > 0).then_some(size);
        let context_used = (used > 0).then_some(used);
        let has_breakdown = input_tokens.is_some()
            || output_tokens.is_some()
            || total_tokens.is_some()
            || cached_read_tokens.is_some()
            || cached_write_tokens.is_some();

        if !has_breakdown {
            return normalize_step_usage(RawTokenSnapshot::default(), context_used, context_size);
        }

        let cur = RawTokenSnapshot {
            input_tokens: input_tokens.unwrap_or(0),
            output_tokens: output_tokens.unwrap_or(0),
            cached_read_tokens: cached_read_tokens.unwrap_or(0),
            cached_write_tokens: cached_write_tokens.unwrap_or(0),
            total_tokens: total_tokens.unwrap_or(0),
        };

        if self.prev_cumulative == Some(cur) {
            return Usage {
                context_size,
                context_used,
                ..Default::default()
            };
        }

        let step_raw = match self.prev_cumulative {
            Some(prev) if used > 0 && cur.effective_total() > used => cur
                .checked_delta_from(prev)
                .filter(|delta| delta.total_input_component() > 0)
                .unwrap_or(cur),
            _ => cur,
        };
        self.prev_cumulative = Some(cur);
        normalize_step_usage(step_raw, context_used, context_size)
    }

    fn on_prompt_result(&mut self, u: crate::acp::AcpUsage) -> Option<Usage> {
        let cur = RawTokenSnapshot {
            input_tokens: u.input_tokens,
            output_tokens: u.output_tokens,
            cached_read_tokens: u.cached_read_tokens,
            cached_write_tokens: u.cached_write_tokens,
            total_tokens: u.total_tokens,
        };

        if let Some(prev) = self.prev_cumulative {
            if cur == prev {
                return (u.context_size.is_some() || u.context_used.is_some()).then_some(Usage {
                    context_size: u.context_size,
                    context_used: u.context_used,
                    ..Default::default()
                });
            }
            if let Some(delta) = cur.checked_delta_from(prev) {
                if delta.total_input_component() > 0 {
                    self.prev_cumulative = Some(cur);
                    return Some(normalize_step_usage(delta, u.context_used, u.context_size));
                }
            }
        }

        self.prev_cumulative = Some(cur);
        Some(normalize_step_usage(cur, u.context_used, u.context_size))
    }
}

fn spawn_prompt_on_session(
    session: &Arc<SessionState>,
    turn: &mut SessionTurnState,
    prompt_blocks: Vec<Value>,
) {
    if let Some(prev) = turn.prompt_task.take() {
        prev.abort();
    }
    let (event_tx, event_rx) = mpsc::unbounded_channel::<PromptEvent>();
    if let Ok(mut guard) = session.event_tx.lock() {
        *guard = Some(event_tx.clone());
    }
    turn.event_rx = event_rx;
    turn.prompt_active = true;

    let agent = Arc::clone(&session.agent);
    let acp_sid = session.acp_session_id();
    let mut acp_rx = agent.subscribe_session(&acp_sid);

    let handle = tokio::spawn(async move {
        let prompt_fut = agent.prompt_unbounded(&acp_sid, prompt_blocks);
        tokio::pin!(prompt_fut);
        let mut usage_tracker = PromptUsageTracker::default();

        loop {
            tokio::select! {
                biased;

                maybe_upd = acp_rx.recv() => {
                    match maybe_upd {
                        Some(AcpSessionUpdate::AgentMessageChunk(chunk)) => {
                            if !chunk.is_empty() {
                                let _ = event_tx.send(PromptEvent::TextDelta(chunk));
                            }
                        }
                        Some(AcpSessionUpdate::UsageUpdate {
                            used,
                            size,
                            input_tokens,
                            output_tokens,
                            total_tokens,
                            cached_read_tokens,
                            cached_write_tokens,
                        }) => {
                            let usage = usage_tracker.on_usage_update(
                                used,
                                size,
                                input_tokens,
                                output_tokens,
                                total_tokens,
                                cached_read_tokens,
                                cached_write_tokens,
                            );
                            let _ = event_tx.send(PromptEvent::Usage(usage));
                        }
                        Some(AcpSessionUpdate::AgentThoughtChunk(text)) => {
                            if !text.is_empty() {
                                let _ = event_tx.send(PromptEvent::ReasoningDelta(text));
                            }
                        }
                        Some(AcpSessionUpdate::Other(_)) => {}
                        None => {
                            let res = (&mut prompt_fut).await;
                            emit_prompt_finished(&agent, &acp_sid, &event_tx, &mut usage_tracker, res);
                            break;
                        }
                    }
                }

                res = &mut prompt_fut => {
                    agent.unsubscribe_session(&acp_sid);
                    while let Ok(upd) = acp_rx.try_recv() {
                        match upd {
                            AcpSessionUpdate::AgentMessageChunk(chunk) if !chunk.is_empty() => {
                                let _ = event_tx.send(PromptEvent::TextDelta(chunk));
                            }
                            AcpSessionUpdate::AgentThoughtChunk(text) if !text.is_empty() => {
                                let _ = event_tx.send(PromptEvent::ReasoningDelta(text));
                            }
                            AcpSessionUpdate::UsageUpdate {
                                used,
                                size,
                                input_tokens,
                                output_tokens,
                                total_tokens,
                                cached_read_tokens,
                                cached_write_tokens,
                            } => {
                                let usage = usage_tracker.on_usage_update(
                                    used,
                                    size,
                                    input_tokens,
                                    output_tokens,
                                    total_tokens,
                                    cached_read_tokens,
                                    cached_write_tokens,
                                );
                                let _ = event_tx.send(PromptEvent::Usage(usage));
                            }
                            _ => {}
                        }
                    }
                    emit_prompt_finished(&agent, &acp_sid, &event_tx, &mut usage_tracker, res);
                    break;
                }
            }
        }
    });

    turn.prompt_task = Some(handle);
}

fn emit_prompt_finished(
    agent: &AcpAgent,
    acp_sid: &str,
    event_tx: &mpsc::UnboundedSender<PromptEvent>,
    usage_tracker: &mut PromptUsageTracker,
    res: Result<Value>,
) {
    agent.unsubscribe_session(acp_sid);
    match res {
        Ok(val) => {
            if let Some(acp_usage) = crate::acp::parse_prompt_usage(&val) {
                if let Some(usage) = usage_tracker.on_prompt_result(acp_usage) {
                    let _ = event_tx.send(PromptEvent::Usage(usage));
                }
            }
            let stop_reason = val
                .get("stopReason")
                .and_then(Value::as_str)
                .unwrap_or("end_turn")
                .to_string();
            let _ = event_tx.send(PromptEvent::Finished(Ok(stop_reason)));
        }
        Err(e) => {
            let _ = event_tx.send(PromptEvent::Finished(Err(e.to_string())));
        }
    }
}

pub fn classify_agent_error(msg: &str) -> ApiError {
    if let Some(rate_err) = quota_error_for_text(msg) {
        return rate_err;
    }
    if msg.to_lowercase().contains("timeout") {
        return ApiError::gateway_timeout(msg.to_string());
    }
    ApiError::server_error(msg.to_string())
}

fn validate_acp_prompt_size(blocks: &[Value], is_fresh_replay: bool) -> Result<(), ApiError> {
    let bytes = acp_prompt_text_bytes(blocks);
    if bytes > MAX_ACP_PROMPT_TEXT_BYTES {
        let reason = if is_fresh_replay {
            "No existing ACP session matched the conversation history, so the full history had to be replayed into a fresh session"
        } else {
            "The prompt text for this turn is too large to send in a single ACP prompt"
        };
        return Err(ApiError::context_length_exceeded(format!(
            "ACP prompt text ({bytes} bytes) exceeds the {MAX_ACP_PROMPT_TEXT_BYTES}-byte safe limit \
             (AGY truncates USER_INPUT at 192,000 bytes, which would silently drop trailing context and the latest user message). \
             {reason}. Start a new conversation or shorten the prompt."
        )));
    }
    Ok(())
}

/// Warn when the request carries attachments the ACP agent cannot accept.
fn warn_unsupported_attachments(caps: &AgentCapabilities, messages: &[NormalizedMessage]) {
    let mut image_count = 0usize;
    let mut audio_count = 0usize;
    let mut file_count = 0usize;
    for msg in messages {
        if let NormalizedMessage::User { attachments, .. } = msg {
            for attachment in attachments {
                match attachment {
                    PromptAttachment::Image { .. } => image_count += 1,
                    PromptAttachment::Audio { .. } => audio_count += 1,
                    PromptAttachment::File { .. } => file_count += 1,
                    PromptAttachment::ResourceLink { .. } | PromptAttachment::FileRef { .. } => {}
                }
            }
        }
    }
    if image_count > 0 && !caps.prompt_image {
        tracing::warn!(
            count = image_count,
            "agent does not advertise promptImage capability; dropping image attachments"
        );
    }
    if audio_count > 0 && !caps.prompt_audio {
        tracing::warn!(
            count = audio_count,
            "agent does not advertise promptAudio capability; dropping audio attachments"
        );
    }
    if file_count > 0 && !caps.prompt_embedded_context {
        tracing::warn!(
            count = file_count,
            "agent does not advertise promptEmbeddedContext capability; dropping file attachments"
        );
    }
}

// ---------- Step Execution (Non-Streaming & Streaming Helpers) ----------

impl PreparedTurn {
    /// Collect a complete step (`StepResult::ToolCalls` or `StepResult::Finished`) for non-streaming endpoints.
    pub async fn collect_step(mut self) -> Result<StepResult, ApiError> {
        let mut text = String::new();
        let mut reasoning_text = String::new();
        let deadline = Instant::now() + self.step_timeout;

        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(ApiError::gateway_timeout(
                    "timed out waiting for ACP agent turn step",
                ));
            }

            let ev = tokio::time::timeout(remaining, self.turn.event_rx.recv())
                .await
                .map_err(|_| {
                    ApiError::gateway_timeout("timed out waiting for ACP agent turn step")
                })?;

            let Some(ev) = ev else {
                return Err(ApiError::server_error(
                    "ACP prompt channel closed unexpectedly",
                ));
            };

            match ev {
                PromptEvent::TextDelta(chunk) => {
                    text.push_str(&chunk);
                }
                PromptEvent::ReasoningDelta(chunk) => {
                    reasoning_text.push_str(&chunk);
                }
                PromptEvent::Usage(u) => {
                    self.turn.last_usage.merge(u);
                }
                PromptEvent::ToolCall(first_call) => {
                    let tool_calls = self.coalesce_tool_calls(first_call, &mut text).await;
                    let usage = self.turn.last_usage;
                    self.guard.disarm();
                    return Ok(StepResult::ToolCalls {
                        text,
                        tool_calls,
                        usage,
                    });
                }
                PromptEvent::Finished(Ok(stop_reason)) => {
                    if let Some(followup) = self.trailing_followup.take() {
                        spawn_prompt_on_session(&self.session, &mut self.turn, followup.blocks);
                        text.clear();
                        reasoning_text.clear();
                        continue;
                    }
                    if let Some(quota_err) = quota_error_for_text(&text) {
                        self.finish_prompt_cleanup(None, None).await;
                        return Err(quota_err);
                    }
                    let usage = self.turn.last_usage;
                    self.finish_prompt_cleanup(Some(&text), Some(&reasoning_text))
                        .await;
                    return Ok(StepResult::Finished {
                        text,
                        reasoning_text,
                        stop_reason,
                        usage,
                    });
                }
                PromptEvent::Finished(Err(err_msg)) => {
                    self.finish_prompt_cleanup(None, None).await;
                    return Err(classify_agent_error(&err_msg));
                }
            }
        }
    }

    /// Record a `PendingToolCall` and briefly coalesce any sibling parallel tool calls
    /// emitted by the ACP agent in the same generation step.
    pub async fn coalesce_tool_calls(
        &mut self,
        first_call: PendingToolCall,
        text_acc: &mut String,
    ) -> Vec<ToolCallItem> {
        let mut items = Vec::new();
        self.register_pending_call(first_call, &mut items);

        let max_deadline = Instant::now() + PARALLEL_TOOL_COALESCE_MAX;
        loop {
            let now = Instant::now();
            if now >= max_deadline {
                break;
            }
            let wait = PARALLEL_TOOL_COALESCE_WINDOW.min(max_deadline - now);
            match tokio::time::timeout(wait, self.turn.event_rx.recv()).await {
                Ok(Some(PromptEvent::ToolCall(next_call))) => {
                    self.register_pending_call(next_call, &mut items);
                }
                Ok(Some(PromptEvent::TextDelta(chunk))) => {
                    text_acc.push_str(&chunk);
                }
                Ok(Some(PromptEvent::ReasoningDelta(_))) => {}
                Ok(Some(PromptEvent::Usage(u))) => {
                    self.turn.last_usage.merge(u);
                }
                Ok(Some(PromptEvent::Finished(_))) | Ok(None) => {
                    self.turn.prompt_active = false;
                    break;
                }
                Err(_) => break,
            }
        }
        if !items.is_empty() && !self.turn.inflight_calls.is_empty() {
            self.turn.suspended_fingerprints = self.incoming_fingerprints.clone();
        }
        items
    }

    pub fn register_pending_call(&mut self, call: PendingToolCall, out: &mut Vec<ToolCallItem>) {
        self.sessions
            .register_inflight_call(&call.id, self.session.mcp_id());
        self.turn
            .inflight_calls
            .insert(call.id.clone(), call.responder);
        out.push(ToolCallItem {
            id: call.id,
            kind: "function".into(),
            function: ToolCallFunction {
                name: call.name,
                arguments: call.arguments,
            },
        });
    }

    pub async fn finish_prompt_cleanup(
        &mut self,
        final_assistant_text: Option<&str>,
        final_reasoning_text: Option<&str>,
    ) {
        self.turn.prompt_active = false;
        self.turn.prompt_task = None;
        self.turn.suspended_fingerprints.clear();
        self.guard.disarm();
        self.session.touch();
        self.session
            .worker
            .release_turn_slot(self.session.mcp_id())
            .await;

        if self.sessions.session_ttl().is_zero() || final_assistant_text.is_none() {
            let sessions = Arc::clone(&self.sessions);
            let mcp_id = self.session.mcp_id().to_string();
            let archive = !self.sessions.session_ttl().is_zero();
            tokio::spawn(async move {
                sessions
                    .close_and_remove_session_with_archive(&mcp_id, false, archive)
                    .await;
            });
        } else if let Some(reply_text) = final_assistant_text {
            let mut committed = self.incoming_fingerprints.clone();
            committed.push(fingerprint_assistant_reply(reply_text, &[]));
            self.turn.committed_fingerprints = committed;
            self.turn.committed_last_reasoning = final_reasoning_text
                .map(str::trim)
                .filter(|r| !r.is_empty())
                .map(str::to_string);

            let acp_sid = self.session.acp_session_id();
            if !acp_sid.is_empty() {
                let meta = ArchivedSessionMeta {
                    acp_session_id: acp_sid,
                    session_key: self.session.session_key.clone(),
                    tools: self
                        .session
                        .tools
                        .read()
                        .map(|g| g.clone())
                        .unwrap_or_default(),
                    committed_fingerprints: self.turn.committed_fingerprints.clone(),
                    last_assistant_reasoning: self.turn.committed_last_reasoning.clone(),
                    current_model: self.turn.current_model.clone(),
                    cwd: self.sessions.acp_config.workspace.clone(),
                    last_active_ms: self.session.last_active_ms(),
                    archived_at_ms: now_millis(),
                };
                let store = Arc::clone(&self.sessions.session_store);
                let worker_home = self.session.worker.effective_home();
                tokio::spawn(async move {
                    match tokio::task::spawn_blocking(move || {
                        store.archive_sync(meta, &worker_home)
                    })
                    .await
                    {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => tracing::warn!(error=%e, "failed to archive session"),
                        Err(e) => tracing::warn!(error=%e, "archive task failed"),
                    }
                });
            }
        }
    }

    pub fn spawn_followup(&mut self, followup: FollowupPrompt) {
        spawn_prompt_on_session(&self.session, &mut self.turn, followup.blocks);
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(err: anyhow::Error) -> Self {
        let _ = anyhow!("converted error");
        classify_agent_error(&err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acp::AcpUsage;

    #[test]
    fn prompt_usage_tracker_tracks_cumulative_antigravity_tool_turn_per_step() {
        let mut tracker = PromptUsageTracker::default();
        let mut last = Usage::default();

        // Initial session usage_update with used=0, size=1048576: sets context_size only.
        last.merge(tracker.on_usage_update(0, 1_048_576, None, None, None, None, None));
        assert!(!last.has_token_counts());
        assert_eq!(last.context_size, Some(1_048_576));

        // Step 1 (internal tool call): used=12564, uncached input=12313, output=251.
        last.merge(tracker.on_usage_update(
            12_564,
            1_048_576,
            Some(12_313),
            Some(251),
            Some(12_564),
            Some(0),
            Some(0),
        ));
        assert_eq!(last.prompt_tokens, 12_313);
        assert_eq!(last.completion_tokens, 251);
        assert_eq!(last.total_tokens, 12_564);
        assert_eq!(last.prompt_tokens_details, None);
        assert_eq!(last.context_used, Some(12_564));

        // Step 2 (MCP tool call): cumulative turnUsage across steps 1+2; per-step delta equals used=12700.
        last.merge(tracker.on_usage_update(
            12_700,
            1_048_576,
            Some(14_833),
            Some(321),
            Some(25_264),
            Some(10_110),
            Some(0),
        ));
        assert_eq!(last.prompt_tokens, 12_630); // (14833-12313) + 10110
        assert_eq!(last.completion_tokens, 70); // 321 - 251
        assert_eq!(last.total_tokens, 12_700);
        assert_eq!(
            last.prompt_tokens_details,
            Some(PromptTokensDetails {
                cached_tokens: Some(10_110),
                cache_write_tokens: None,
            })
        );
        assert_eq!(last.context_used, Some(12_700));

        // Step 3 (final answer): cumulative turnUsage across steps 1+2+3; per-step delta equals used=12755.
        last.merge(tracker.on_usage_update(
            12_755,
            1_048_576,
            Some(16_976),
            Some(352),
            Some(38_019),
            Some(20_691),
            Some(0),
        ));
        assert_eq!(last.prompt_tokens, 12_724); // (16976-14833) + (20691-10110)
        assert_eq!(last.completion_tokens, 31); // 352 - 321
        assert_eq!(last.total_tokens, 12_755);
        assert_eq!(
            last.prompt_tokens_details,
            Some(PromptTokensDetails {
                cached_tokens: Some(10_581),
                cache_write_tokens: None,
            })
        );

        // Trailing session/prompt result carries the same cumulative totals: must not clobber Step 3.
        assert_eq!(
            tracker.on_prompt_result(AcpUsage {
                input_tokens: 16_976,
                output_tokens: 352,
                total_tokens: 38_019,
                cached_read_tokens: 20_691,
                cached_write_tokens: 0,
                context_used: None,
                context_size: None,
            }),
            None
        );
        assert_eq!(last.prompt_tokens, 12_724);
        assert_eq!(last.completion_tokens, 31);
        assert_eq!(last.total_tokens, 12_755);
    }

    #[test]
    fn prompt_usage_tracker_includes_cached_read_tokens_in_prompt_tokens_without_double_counting() {
        // Antigravity-style Turn 2: inputTokens excludes cachedReadTokens.
        let mut tracker = PromptUsageTracker::default();
        let u = tracker.on_usage_update(
            12_047,
            1_048_576,
            Some(2_294),
            Some(20),
            Some(12_047),
            Some(9_733),
            Some(0),
        );
        assert_eq!(u.prompt_tokens, 12_027);
        assert_eq!(u.completion_tokens, 20);
        assert_eq!(u.total_tokens, 12_047);
        assert_eq!(
            u.prompt_tokens_details,
            Some(PromptTokensDetails {
                cached_tokens: Some(9_733),
                cache_write_tokens: None,
            })
        );

        // OpenAI-style source where input_tokens already includes cached_read_tokens.
        let mut tracker2 = PromptUsageTracker::default();
        let u2 = tracker2.on_usage_update(
            12_047,
            1_048_576,
            Some(12_027),
            Some(20),
            Some(12_047),
            Some(9_733),
            Some(0),
        );
        assert_eq!(u2.prompt_tokens, 12_027);
        assert_eq!(u2.completion_tokens, 20);
        assert_eq!(u2.total_tokens, 12_047);
    }

    #[test]
    fn prompt_usage_tracker_populates_prompt_tokens_from_used_and_preserves_non_cumulative_steps() {
        // Bare usage_update with used/size only populates prompt_tokens so OpenAI clients
        // summing prompt_tokens + completion_tokens do not see 0.
        let mut tracker = PromptUsageTracker::default();
        let mut last = Usage::default();
        last.merge(tracker.on_usage_update(155, 1_000_000, None, None, None, None, None));
        assert_eq!(last.prompt_tokens, 155);
        assert_eq!(last.completion_tokens, 0);
        assert_eq!(last.total_tokens, 155);
        assert_eq!(last.context_size, Some(1_000_000));
        assert_eq!(last.context_used, Some(155));

        // Subsequent prompt result with exact split replaces the fallback cleanly.
        if let Some(u) = tracker.on_prompt_result(AcpUsage {
            input_tokens: 120,
            output_tokens: 35,
            total_tokens: 155,
            ..Default::default()
        }) {
            last.merge(u);
        }
        assert_eq!(last.prompt_tokens, 120);
        assert_eq!(last.completion_tokens, 35);
        assert_eq!(last.total_tokens, 155);
        assert_eq!(last.context_size, Some(1_000_000));
        assert_eq!(last.context_used, Some(155));

        // Non-cumulative per-step agent: step 2 total == used, so step 1 is not subtracted.
        let mut nc = PromptUsageTracker::default();
        let s1 = nc.on_usage_update(
            1_000,
            128_000,
            Some(900),
            Some(100),
            Some(1_000),
            None,
            None,
        );
        assert_eq!(s1.prompt_tokens, 900);
        let s2 = nc.on_usage_update(
            1_500,
            128_000,
            Some(1_400),
            Some(100),
            Some(1_500),
            None,
            None,
        );
        assert_eq!(s2.prompt_tokens, 1_400);
        assert_eq!(s2.completion_tokens, 100);
        assert_eq!(s2.total_tokens, 1_500);
    }
}
