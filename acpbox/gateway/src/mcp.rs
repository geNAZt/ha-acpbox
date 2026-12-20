//! Temporary session-bound MCP (Model Context Protocol) HTTP/SSE proxy.
//!
//! Exposes caller-provided OpenAI `tools[]` to the ACP agent over MCP Streamable
//! HTTP (`/mcp/{session_id}`). When the ACP agent calls `tools/call`, the HTTP
//! request creates a `oneshot` channel, yields a `PendingToolCall` back to the
//! waiting OpenAI `/v1/chat/completions` (or `/v1/responses`) handler, and
//! remains suspended until the OpenAI client submits the matching `tool_call_id`
//! result on the follow-up HTTP request.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::oneshot;

use crate::openai::new_tool_call_id;
use crate::session::{SessionManager, SessionState};

pub const MCP_SERVER_NAME: &str = "client_tools";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolDef {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpToolResult {
    pub content: Vec<Value>,
    pub is_error: bool,
}

impl McpToolResult {
    pub fn text(text: impl Into<String>, is_error: bool) -> Self {
        Self {
            content: vec![json!({"type": "text", "text": text.into()})],
            is_error,
        }
    }

    pub fn from_openai_content(content: Option<&Value>, is_error: bool) -> Self {
        let blocks = match content {
            None | Some(Value::Null) => vec![json!({"type": "text", "text": ""})],
            Some(Value::String(s)) => vec![json!({"type": "text", "text": s})],
            Some(Value::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
                    match kind {
                        "text" | "input_text" | "output_text" => {
                            let t = item.get("text").and_then(Value::as_str).unwrap_or("");
                            out.push(json!({"type": "text", "text": t}));
                        }
                        "image_url" | "input_image" => {
                            let url = item
                                .get("image_url")
                                .and_then(|u| u.get("url").or(Some(u)))
                                .and_then(Value::as_str)
                                .or_else(|| item.get("image_url").and_then(Value::as_str));
                            if let Some((mime, data)) = url.and_then(parse_data_url) {
                                out.push(json!({
                                    "type": "image",
                                    "mimeType": mime,
                                    "data": data,
                                }));
                            } else if let Some(u) = url {
                                out.push(json!({"type": "text", "text": format!("[image: {u}]")}));
                            }
                        }
                        "file" | "input_file" => {
                            let file = item.get("file").filter(|v| v.is_object()).unwrap_or(item);
                            let filename = file.get("filename").and_then(Value::as_str);
                            let file_url = file.get("file_url").and_then(Value::as_str);
                            let file_id = file.get("file_id").and_then(Value::as_str);
                            let file_data = file.get("file_data").and_then(Value::as_str);

                            let fd = file_data.map(str::trim).filter(|s| !s.is_empty());
                            if let Some(fd) = fd {
                                let (mime, b64) = match parse_data_url(fd) {
                                    Some((mime, b64)) => {
                                        let mime = if mime == "application/octet-stream" {
                                            filename
                                                .map(infer_mime_type_from_filename)
                                                .unwrap_or(mime.as_str())
                                        } else {
                                            mime.as_str()
                                        };
                                        (mime.to_string(), b64)
                                    }
                                    None => (
                                        infer_mime_type_from_filename(filename.unwrap_or_default())
                                            .to_string(),
                                        fd.to_string(),
                                    ),
                                };
                                let uri = sanitize_resource_uri(filename.unwrap_or("attachment"));
                                out.push(json!({
                                    "type": "resource",
                                    "resource": {
                                        "uri": uri,
                                        "mimeType": mime,
                                        "blob": b64,
                                    }
                                }));
                            } else {
                                let label = filename.or(file_url).or(file_id).unwrap_or("file");
                                out.push(
                                    json!({"type": "text", "text": format!("[file: {label}]")}),
                                );
                            }
                        }
                        "input_audio" => {
                            let audio = item
                                .get("input_audio")
                                .filter(|v| v.is_object())
                                .unwrap_or(item);
                            if let (Some(data), Some(fmt)) = (
                                audio.get("data").and_then(Value::as_str),
                                audio.get("format").and_then(Value::as_str),
                            ) {
                                out.push(json!({
                                    "type": "audio",
                                    "mimeType": audio_format_to_mime(fmt),
                                    "data": data.trim(),
                                }));
                            }
                        }
                        _ => {
                            out.push(json!({"type": "text", "text": item.to_string()}));
                        }
                    }
                }
                if out.is_empty() {
                    out.push(json!({"type": "text", "text": ""}));
                }
                out
            }
            Some(other) => vec![json!({"type": "text", "text": other.to_string()})],
        };

        Self {
            content: blocks,
            is_error,
        }
    }
}

pub struct PendingToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
    pub responder: oneshot::Sender<McpToolResult>,
}

/// Parse `data:<mime>;base64,<payload>` into `(mime_type, base64_data)`.
pub fn parse_data_url(url: &str) -> Option<(String, String)> {
    let rest = url.trim().strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let mime_raw = meta.strip_suffix(";base64")?;
    let mime = mime_raw.split(';').next().unwrap_or("").trim();
    let mime = if mime.is_empty() {
        "application/octet-stream"
    } else {
        mime
    };
    Some((mime.to_string(), data.trim().to_string()))
}

/// Infer a MIME type from a filename's extension; falls back to
/// `application/octet-stream` for unknown or missing extensions.
pub fn infer_mime_type_from_filename(filename: &str) -> &'static str {
    let ext = filename.rsplit_once('.').map(|(_, e)| e.to_lowercase());
    match ext.as_deref() {
        Some("pdf") => "application/pdf",
        Some("txt") => "text/plain",
        Some("md") | Some("markdown") => "text/markdown",
        Some("json") => "application/json",
        Some("csv") => "text/csv",
        Some("html") | Some("htm") => "text/html",
        Some("xml") => "application/xml",
        Some("yaml") | Some("yml") => "application/yaml",
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("svg") => "image/svg+xml",
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("ogg") => "audio/ogg",
        Some("flac") => "audio/flac",
        Some("m4a") => "audio/mp4",
        Some("mp4") => "video/mp4",
        Some("docx") => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        Some("xlsx") => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        Some("pptx") => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        _ => "application/octet-stream",
    }
}

/// Build a clean `file:///...` URI from a filename, percent-encoding any byte
/// that is not ASCII alphanumeric or one of `-`, `_`, `.`, `/`, `~`.
pub fn sanitize_resource_uri(filename: &str) -> String {
    let cleaned: String = filename
        .trim()
        .replace('\\', "/")
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != "..")
        .collect::<Vec<_>>()
        .join("/");
    let cleaned = if cleaned.is_empty() {
        "attachment".to_string()
    } else {
        cleaned
    };

    let mut encoded = String::with_capacity(cleaned.len());
    for b in cleaned.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'/' | b'~' => {
                encoded.push(b as char)
            }
            _ => encoded.push_str(&format!("%{b:02X}")),
        }
    }
    format!("file:///{encoded}")
}

/// Map an audio `format` string (e.g. OpenAI's `input_audio.format`) to a MIME
/// type. Already-qualified values containing `/` pass through unchanged.
pub fn audio_format_to_mime(format: &str) -> String {
    let fmt = format.trim().to_lowercase();
    match fmt.as_str() {
        "wav" => "audio/wav".to_string(),
        "mp3" | "mpeg" => "audio/mpeg".to_string(),
        "ogg" => "audio/ogg".to_string(),
        "flac" => "audio/flac".to_string(),
        "m4a" | "mp4" => "audio/mp4".to_string(),
        "webm" => "audio/webm".to_string(),
        "" => "audio/wav".to_string(),
        other if other.contains('/') => other.to_string(),
        other => format!("audio/{other}"),
    }
}

/// Extract the forced function name if `tool_choice` specifies a single tool.
pub fn forced_tool_name(tool_choice: Option<&Value>) -> Option<&str> {
    let obj = tool_choice?.as_object()?;
    if obj.get("type").and_then(Value::as_str) != Some("function") {
        return None;
    }
    obj.get("function")
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        .or_else(|| obj.get("name").and_then(Value::as_str))
        .filter(|s| !s.is_empty())
}

pub fn is_tool_choice_none(tool_choice: Option<&Value>) -> bool {
    matches!(tool_choice, Some(Value::String(s)) if s == "none")
}

pub fn is_tool_choice_required(tool_choice: Option<&Value>) -> bool {
    matches!(tool_choice, Some(Value::String(s)) if s == "required")
}

/// Convert OpenAI `tools` (Chat Completions or Responses API format) into MCP
/// tool definitions, honoring `tool_choice`.
pub fn openai_tools_to_mcp(
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
) -> Vec<McpToolDef> {
    if is_tool_choice_none(tool_choice) {
        return Vec::new();
    }
    let Some(tools) = tools else {
        return Vec::new();
    };
    let forced = forced_tool_name(tool_choice);

    let mut defs = Vec::with_capacity(tools.len());
    for tool in tools {
        let fn_obj = tool.get("function").unwrap_or(tool);
        let Some(name) = fn_obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|n| !n.is_empty())
        else {
            continue;
        };
        if let Some(target) = forced {
            if name != target {
                continue;
            }
        }
        let description = fn_obj
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|d| !d.is_empty())
            .map(String::from);
        let raw_schema = fn_obj
            .get("parameters")
            .or_else(|| fn_obj.get("input_schema"))
            .or_else(|| fn_obj.get("inputSchema"));
        let input_schema = normalize_input_schema(raw_schema);

        defs.push(McpToolDef {
            name: name.to_string(),
            description,
            input_schema,
        });
    }
    defs
}

fn normalize_input_schema(schema: Option<&Value>) -> Value {
    let Some(Value::Object(map)) = schema else {
        return json!({
            "type": "object",
            "properties": {},
        });
    };
    let mut normalized = map.clone();
    if !normalized.contains_key("type") {
        normalized.insert("type".to_string(), Value::String("object".to_string()));
    }
    if normalized.get("type").and_then(Value::as_str) == Some("object")
        && !normalized.contains_key("properties")
    {
        normalized.insert("properties".to_string(), json!({}));
    }
    Value::Object(normalized)
}

/// Normalize MCP `tools/call` `arguments` into an OpenAI-compatible JSON string.
pub fn normalize_tool_arguments(args: Option<&Value>) -> String {
    match args {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                "{}".to_string()
            } else if serde_json::from_str::<Value>(trimmed).is_ok() {
                trimmed.to_string()
            } else {
                serde_json::to_string(&json!({"input": s})).unwrap_or_else(|_| "{}".to_string())
            }
        }
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
    }
}

// ---------- Shared tools/call handling ----------

async fn handle_tools_call(
    sessions: &Arc<SessionManager>,
    session: &Arc<SessionState>,
    id: Value,
    params: &Value,
) -> Value {
    let Some(name) = params
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
    else {
        return json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32602,
                "message": "tools/call requires a non-empty tool name",
            }
        });
    };

    let arguments = normalize_tool_arguments(params.get("arguments"));
    if !session.mcp_tools().iter().any(|t| t.name == name) {
        tracing::warn!(
            mcp_session = %session.mcp_id(),
            tool = %name,
            "rejecting MCP tool call for tool not exposed to active session"
        );
        return json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "content": [{
                    "type": "text",
                    "text": format!("Tool '{name}' is not available in the active session."),
                }],
                "isError": true,
            }
        });
    }
    let call_id = new_tool_call_id();
    let (tx, rx) = oneshot::channel::<McpToolResult>();

    tracing::debug!(
        mcp_session = %session.mcp_id(),
        call_id = %call_id,
        tool = %name,
        "MCP tool call intercepted; suspending until OpenAI client provides tool result"
    );

    if let Err(reason) = sessions.enqueue_tool_call(
        session,
        PendingToolCall {
            id: call_id.clone(),
            name,
            arguments,
            responder: tx,
        },
    ) {
        return json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "content": [{"type": "text", "text": reason}],
                "isError": true,
            }
        });
    }

    let tool_result = match rx.await {
        Ok(res) => res,
        Err(_) => McpToolResult::text(
            "Tool execution aborted because the client session ended.",
            true,
        ),
    };
    session.touch();

    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "content": tool_result.content,
            "isError": tool_result.is_error,
        }
    })
}

// ---------- Static Worker HTTP / SSE MCP Endpoint Handlers ----------

pub async fn mcp_worker_post_handler(
    State(sessions): State<Arc<SessionManager>>,
    Path(worker_id): Path<usize>,
    body: String,
) -> Response {
    let Some(worker) = sessions.get_worker(worker_id) else {
        return (StatusCode::NOT_FOUND, "unknown or expired worker").into_response();
    };

    let payload: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => {
            let err = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": {"code": -32700, "message": format!("Parse error: {e}")},
            });
            return worker_json_response(StatusCode::OK, worker_id, &err);
        }
    };

    match payload {
        Value::Array(items) => {
            if items.is_empty() {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": {"code": -32600, "message": "Invalid empty batch"},
                });
                return worker_json_response(StatusCode::OK, worker_id, &err);
            }
            let mut responses = Vec::new();
            for item in items {
                if let Some(resp) = dispatch_worker_rpc(&sessions, &worker, item).await {
                    responses.push(resp);
                }
            }
            if responses.is_empty() {
                worker_accepted_response(worker_id)
            } else {
                worker_json_response(StatusCode::OK, worker_id, &Value::Array(responses))
            }
        }
        single => match dispatch_worker_rpc(&sessions, &worker, single).await {
            Some(resp) => worker_json_response(StatusCode::OK, worker_id, &resp),
            None => worker_accepted_response(worker_id),
        },
    }
}

pub async fn mcp_worker_get_handler(
    State(sessions): State<Arc<SessionManager>>,
    Path(worker_id): Path<usize>,
    headers: HeaderMap,
) -> Response {
    let accepts_sse = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.contains("text/event-stream"));
    if !accepts_sse {
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    }

    let Some(worker) = sessions.get_worker(worker_id) else {
        return (StatusCode::NOT_FOUND, "unknown or expired worker").into_response();
    };

    let rx = worker.subscribe_mcp_notifications();
    let stream = futures::stream::unfold(rx, |mut receiver| async move {
        loop {
            match receiver.recv().await {
                Ok(msg) => {
                    if let Ok(data) = serde_json::to_string(&msg) {
                        let ev = Event::default().event("message").data(data);
                        return Some((Ok::<Event, Infallible>(ev), receiver));
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            }
        }
    });

    let mut resp = Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response();
    if let Ok(hv) = HeaderValue::from_str(&format!("worker-{worker_id}")) {
        resp.headers_mut().insert("mcp-session-id", hv);
    }
    resp
}

pub async fn mcp_worker_delete_handler(
    State(_sessions): State<Arc<SessionManager>>,
    Path(_worker_id): Path<usize>,
) -> Response {
    StatusCode::NO_CONTENT.into_response()
}

async fn dispatch_worker_rpc(
    sessions: &Arc<SessionManager>,
    worker: &std::sync::Arc<crate::session::Worker>,
    msg: Value,
) -> Option<Value> {
    let id = msg.get("id").cloned();
    let is_notification = id.as_ref().is_none_or(Value::is_null);
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").unwrap_or(&Value::Null);

    if is_notification {
        tracing::debug!(method, "MCP worker notification received");
        return None;
    }
    let id = id.unwrap_or(Value::Null);

    match method {
        "initialize" => {
            let requested_version = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or("2025-11-25");
            let negotiated = match requested_version {
                "2024-11-05" | "2025-03-26" | "2025-06-18" | "2025-11-25" => requested_version,
                _ => "2025-11-25",
            };
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {
                            "listChanged": true,
                        }
                    },
                    "serverInfo": {
                        "name": "acpbox-mcp-proxy",
                        "version": env!("CARGO_PKG_VERSION"),
                    }
                }
            }))
        }

        "ping" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {},
        })),

        "resources/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {"resources": []},
        })),

        "prompts/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {"prompts": []},
        })),

        "roots/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {"roots": []},
        })),

        "tools/list" => {
            let tools = worker
                .active_session()
                .map(|s| s.mcp_tools())
                .unwrap_or_default();
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "tools": tools,
                }
            }))
        }

        "tools/call" => match worker.active_session() {
            None => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": [{"type": "text", "text": "No active client session is bound to this worker."}],
                    "isError": true,
                }
            })),
            Some(session) => {
                session.touch();
                Some(handle_tools_call(sessions, &session, id, params).await)
            }
        },

        _ => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("Method not found: {method}"),
            }
        })),
    }
}

fn worker_mcp_session_id(worker_id: usize) -> String {
    format!("worker-{worker_id}")
}

fn worker_json_response(status: StatusCode, worker_id: usize, body: &Value) -> Response {
    let serialized = serde_json::to_string(body).unwrap_or_else(|_| "{}".to_string());
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    if let Ok(hv) = HeaderValue::from_str(&worker_mcp_session_id(worker_id)) {
        headers.insert("mcp-session-id", hv);
    }
    (status, headers, serialized).into_response()
}

fn worker_accepted_response(worker_id: usize) -> Response {
    let mut headers = HeaderMap::new();
    if let Ok(hv) = HeaderValue::from_str(&worker_mcp_session_id(worker_id)) {
        headers.insert("mcp-session-id", hv);
    }
    (StatusCode::ACCEPTED, headers).into_response()
}

// ---------- Worker MCP Config Generation ----------

#[derive(Debug, Clone)]
pub struct WorkerMcpConfig {
    pub effective_home: std::path::PathBuf,
    pub config_path: std::path::PathBuf,
}

/// Returns `true` when the symlink target already points at `src`: either the
/// raw target equals `src`, or a relative target equals `src` after being
/// resolved against `dst`'s parent directory, or both canonicalize to the same
/// location (when they exist). No check requires `src` to exist, so dangling
/// symlinks are recognized idempotently.
#[cfg(unix)]
fn symlink_points_to_src(
    src: &std::path::Path,
    target: &std::path::Path,
    dst: &std::path::Path,
) -> bool {
    if src == target {
        return true;
    }
    let resolved: std::path::PathBuf = if target.is_absolute() {
        target.to_path_buf()
    } else if let Some(parent) = dst.parent() {
        parent.join(target)
    } else {
        target.to_path_buf()
    };
    if src == resolved {
        return true;
    }
    matches!(
        (std::fs::canonicalize(src), std::fs::canonicalize(&resolved)),
        (Ok(a), Ok(b)) if a == b
    )
}

#[cfg(unix)]
fn ensure_symlink(src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
    use std::os::unix::fs::symlink;

    if let Ok(meta) = std::fs::symlink_metadata(dst) {
        if !meta.file_type().is_symlink() {
            // A real file or directory already occupies `dst`; leave it in place.
            return Ok(());
        }
        let target = std::fs::read_link(dst)?;
        if symlink_points_to_src(src, &target, dst) {
            return Ok(());
        }
        std::fs::remove_file(dst)?;
    }

    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed creating parent directory for symlink {dst:?}"))?;
    }
    symlink(src, dst).with_context(|| format!("failed creating symlink: {dst:?} -> {src:?}"))?;
    Ok(())
}

fn is_auth_or_config_file(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    if lower.ends_with(".db")
        || lower.ends_with(".db-wal")
        || lower.ends_with(".db-shm")
        || lower.ends_with(".pb")
        || lower.ends_with(".pbtxt")
        || lower.ends_with(".jsonl")
        || lower.ends_with(".log")
        || lower.ends_with(".timestamp")
    {
        return false;
    }
    matches!(
        lower.as_str(),
        "settings.json" | "keybindings.json" | "installation_id" | "mcp_oauth_tokens.json"
    ) || lower.ends_with(".json")
        || lower.contains("auth")
        || lower.contains("token")
        || lower.contains("cred")
        || lower.contains("account")
}

/// Atomically copy `src` to `dst` if `dst` is missing, is a symlink, or differs in size/mtime.
/// Returns `Ok(true)` if the destination file was written/updated.
fn copy_file_if_changed(src: &std::path::Path, dst: &std::path::Path) -> Result<bool> {
    let src_meta =
        std::fs::metadata(src).with_context(|| format!("failed reading metadata for {src:?}"))?;
    if !src_meta.is_file() {
        return Ok(false);
    }

    if let Ok(dst_sym_meta) = std::fs::symlink_metadata(dst) {
        if dst_sym_meta.file_type().is_symlink() {
            // Replace legacy symlinks so worker writes cannot mutate base_home.
            std::fs::remove_file(dst)?;
        } else if dst_sym_meta.is_file() {
            let src_is_newer = match (src_meta.modified(), dst_sym_meta.modified()) {
                (Ok(sm), Ok(dm)) => sm > dm,
                _ => dst_sym_meta.len() != src_meta.len(),
            };
            if !src_is_newer {
                return Ok(false);
            }
        }
    }

    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let tmp_name = format!(
        ".{}.tmp.{}",
        dst.file_name().and_then(|n| n.to_str()).unwrap_or("acpbox"),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = dst
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(tmp_name);

    std::fs::copy(src, &tmp_path)
        .with_context(|| format!("failed copying {src:?} to {tmp_path:?}"))?;
    let _ = std::fs::set_permissions(&tmp_path, src_meta.permissions());
    std::fs::rename(&tmp_path, dst)
        .with_context(|| format!("failed renaming {tmp_path:?} to {dst:?}"))?;
    Ok(true)
}

/// Copy files from `src_dir` to `dst_dir`, optionally recursing into subdirectories.
/// Returns `Ok(true)` if at least one file was created or updated.
fn copy_dir_files_if_changed(
    src_dir: &std::path::Path,
    dst_dir: &std::path::Path,
    recursive: bool,
    filter: Option<&dyn Fn(&str) -> bool>,
) -> Result<bool> {
    if !src_dir.is_dir() {
        return Ok(false);
    }
    // If dst_dir is a legacy symlink pointing back into base_home, replace it with a real dir.
    if let Ok(meta) = std::fs::symlink_metadata(dst_dir) {
        if meta.file_type().is_symlink() {
            std::fs::remove_file(dst_dir)?;
        }
    }
    std::fs::create_dir_all(dst_dir)?;

    let mut updated = false;
    for entry in std::fs::read_dir(src_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let src_path = entry.path();
        let dst_path = dst_dir.join(&name);

        let meta = match std::fs::metadata(&src_path) {
            Ok(m) => m,
            Err(_) => continue,
        };

        if meta.is_dir() {
            if recursive && copy_dir_files_if_changed(&src_path, &dst_path, true, filter)? {
                updated = true;
            }
        } else if meta.is_file() {
            if let Some(pred) = filter {
                if !pred(&name_str) {
                    continue;
                }
            }
            if copy_file_if_changed(&src_path, &dst_path)? {
                updated = true;
            }
        }
    }
    Ok(updated)
}

/// Copy authentication credentials, keyrings, and CLI settings from `base_home` (the real
/// user/add-on home where `agy acp --login` is run once) into a worker's isolated
/// `effective_home`. Keeps mutable per-worker runtime state (MCP tool schemas, SQLite DBs,
/// daemon sockets, logs) isolated per worker.
///
/// Returns `Ok(true)` if any auth or config file was newly copied or updated.
pub fn sync_worker_auth_from_base_home(
    base_home: &std::path::Path,
    effective_home: &std::path::Path,
) -> Result<bool> {
    if base_home == effective_home {
        return Ok(false);
    }

    let gemini_dir = effective_home.join(".gemini");
    let config_dir = gemini_dir.join("config");
    std::fs::create_dir_all(effective_home)?;
    std::fs::create_dir_all(&config_dir)?;

    let mut updated = false;

    // 1. Top-level files in `$base_home/.gemini/` (oauth_creds.json, google_accounts.json,
    //    settings.json, state.json, installation_id, trustedFolders.json, etc.).
    let base_gemini = base_home.join(".gemini");
    if copy_dir_files_if_changed(&base_gemini, &gemini_dir, false, None)? {
        updated = true;
    }

    // 2. `$base_home/.gemini/config/` (everything except worker-specific `mcp_config.json`).
    let base_gemini_config = base_gemini.join("config");
    let skip_mcp_cfg = |name: &str| name != "mcp_config.json";
    if copy_dir_files_if_changed(&base_gemini_config, &config_dir, false, Some(&skip_mcp_cfg))? {
        updated = true;
    }
    #[cfg(unix)]
    if base_gemini_config.is_dir() {
        for entry in std::fs::read_dir(&base_gemini_config)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                ensure_symlink(&path, &config_dir.join(entry.file_name()))?;
            }
        }
    }

    // 3. Antigravity app directories: isolate mutable runtime state per worker, copy
    //    settings and any auth/token/credential files from base_home.
    let auth_filter = |name: &str| is_auth_or_config_file(name);
    for app_subdir in ["antigravity-cli", "antigravity", "antigravity-acp"] {
        let src_app = base_gemini.join(app_subdir);
        if src_app.is_dir() {
            let dst_app = gemini_dir.join(app_subdir);
            if copy_dir_files_if_changed(&src_app, &dst_app, false, Some(&auth_filter))? {
                updated = true;
            }
            #[cfg(unix)]
            for shared_ro in ["builtin", "bin", "skills"] {
                let ro_src = src_app.join(shared_ro);
                if ro_src.is_dir() {
                    ensure_symlink(&ro_src, &dst_app.join(shared_ro))?;
                }
            }
        }
    }

    // 4. Headless GNOME Keyring files (`~/.local/share/keyrings`) and gcloud ADC (`~/.config/gcloud`).
    let base_keyrings = base_home.join(".local").join("share").join("keyrings");
    if base_keyrings.is_dir() {
        let dst_keyrings = effective_home.join(".local").join("share").join("keyrings");
        if copy_dir_files_if_changed(&base_keyrings, &dst_keyrings, true, None)? {
            updated = true;
        }
    }
    let base_gcloud = base_home.join(".config").join("gcloud");
    if base_gcloud.is_dir() {
        let dst_gcloud = effective_home.join(".config").join("gcloud");
        if copy_dir_files_if_changed(&base_gcloud, &dst_gcloud, true, None)? {
            updated = true;
        }
    }

    // 5. On macOS, symlink ~/Library/Keychains so Security.framework sees the user's login keychain.
    #[cfg(target_os = "macos")]
    {
        let base_keychains = base_home.join("Library").join("Keychains");
        if base_keychains.is_dir() {
            let dst_lib = effective_home.join("Library");
            std::fs::create_dir_all(&dst_lib)?;
            ensure_symlink(&base_keychains, &dst_lib.join("Keychains"))?;
        }
    }

    Ok(updated)
}

pub fn write_worker_mcp_config(
    worker_id: usize,
    _total_workers: usize,
    base_home: &std::path::Path,
    server_name: &str,
    mcp_url: &str,
    timeout_secs: i64,
) -> anyhow::Result<WorkerMcpConfig> {
    // Always isolate each worker under `.acpbox-workers/worker-{id}` so dynamic
    // scaling from 1 -> N workers never collides with `base_home/.gemini/config/mcp_config.json`.
    let effective_home = base_home
        .join(".acpbox-workers")
        .join(format!("worker-{worker_id}"));

    let config_dir = effective_home.join(".gemini").join("config");
    let _ = sync_worker_auth_from_base_home(base_home, &effective_home)?;

    // Read existing user config from the BASE home (not the worker's effective home) to preserve
    // user-defined servers across workers.
    let base_config_path = base_home
        .join(".gemini")
        .join("config")
        .join("mcp_config.json");
    let mut root: Value = match std::fs::read_to_string(&base_config_path) {
        Ok(raw) => serde_json::from_str::<Value>(&raw)
            .ok()
            .filter(|v| v.is_object())
            .unwrap_or_else(|| json!({})),
        Err(_) => json!({}),
    };

    if !root
        .get("mcpServers")
        .map(|v| v.is_object())
        .unwrap_or(false)
    {
        root["mcpServers"] = json!({});
    }
    let mcp_servers = root["mcpServers"]
        .as_object_mut()
        .expect("mcpServers is an object after normalization");
    mcp_servers.insert(
        server_name.to_string(),
        json!({
            "url": mcp_url,
            "timeoutSeconds": timeout_secs,
        }),
    );

    std::fs::create_dir_all(&config_dir)?;
    let config_path = config_dir.join("mcp_config.json");
    let serialized = serde_json::to_string_pretty(&root)?;
    std::fs::write(&config_path, serialized)?;

    Ok(WorkerMcpConfig {
        effective_home,
        config_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_openai_tools_and_normalizes_schemas() {
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "list_directory",
                    "description": "List entries in a directory",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "get_clock"
                }
            }),
        ];

        let mcp = openai_tools_to_mcp(Some(&tools), None);
        assert_eq!(mcp.len(), 2);
        assert_eq!(mcp[0].name, "list_directory");
        assert_eq!(
            mcp[0].description.as_deref(),
            Some("List entries in a directory")
        );
        assert_eq!(mcp[1].name, "get_clock");
        assert_eq!(mcp[1].input_schema["type"], "object");
        assert_eq!(mcp[1].input_schema["properties"], json!({}));

        // tool_choice: "none" hides all tools
        let none = openai_tools_to_mcp(Some(&tools), Some(&json!("none")));
        assert!(none.is_empty());

        // tool_choice forcing a single function filters the exposed MCP list
        let forced = openai_tools_to_mcp(
            Some(&tools),
            Some(&json!({"type": "function", "function": {"name": "get_clock"}})),
        );
        assert_eq!(forced.len(), 1);
        assert_eq!(forced[0].name, "get_clock");
    }

    #[test]
    fn parse_data_url_strips_mime_parameters() {
        let (mime, data) = parse_data_url("data:text/plain;charset=utf-8;base64,aGVsbG8=").unwrap();
        assert_eq!(mime, "text/plain");
        assert_eq!(data, "aGVsbG8=");

        let (mime, data) = parse_data_url("data:;base64,AAAA").unwrap();
        assert_eq!(mime, "application/octet-stream");
        assert_eq!(data, "AAAA");

        assert!(parse_data_url("not-a-data-url").is_none());
    }

    #[test]
    fn infers_mime_type_from_filename() {
        assert_eq!(
            infer_mime_type_from_filename("report.PDF"),
            "application/pdf"
        );
        assert_eq!(infer_mime_type_from_filename("notes.txt"), "text/plain");
        assert_eq!(infer_mime_type_from_filename("photo.JPG"), "image/jpeg");
        assert_eq!(infer_mime_type_from_filename("clip.mp3"), "audio/mpeg");
        assert_eq!(infer_mime_type_from_filename("deck.pptx"), {
            "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        });
        assert_eq!(
            infer_mime_type_from_filename("noext"),
            "application/octet-stream"
        );
        assert_eq!(
            infer_mime_type_from_filename("weird.unknownext"),
            "application/octet-stream"
        );
    }

    #[test]
    fn sanitizes_resource_uri() {
        assert_eq!(sanitize_resource_uri("report.pdf"), "file:///report.pdf");
        assert_eq!(sanitize_resource_uri("  "), "file:///attachment");
        assert_eq!(sanitize_resource_uri(""), "file:///attachment");
        // Windows-style separators are normalized; `..` segments are stripped.
        assert_eq!(sanitize_resource_uri("a\\..\\b.txt"), "file:///a/b.txt");
        assert_eq!(
            sanitize_resource_uri("../../etc/passwd"),
            "file:///etc/passwd"
        );
        // Non-safe bytes are percent-encoded with uppercase hex.
        assert_eq!(
            sanitize_resource_uri("my file (1).txt"),
            "file:///my%20file%20%281%29.txt"
        );
    }

    #[test]
    fn converts_file_and_audio_content_blocks() {
        let content = json!([
            {
                "type": "file",
                "file": {
                    "filename": "doc.pdf",
                    "file_data": "data:application/pdf;base64,JVBERi0x"
                }
            },
            {
                "type": "input_audio",
                "input_audio": {"data": "  AACgdHR0ICA=", "format": "mp3"}
            }
        ]);
        let res = McpToolResult::from_openai_content(Some(&content), false);
        assert_eq!(res.content[0]["type"], "resource");
        assert_eq!(res.content[0]["resource"]["uri"], "file:///doc.pdf");
        assert_eq!(res.content[0]["resource"]["mimeType"], "application/pdf");
        assert_eq!(res.content[0]["resource"]["blob"], "JVBERi0x");
        assert_eq!(res.content[1]["type"], "audio");
        assert_eq!(res.content[1]["mimeType"], "audio/mpeg");
        assert_eq!(res.content[1]["data"], "AACgdHR0ICA=");
    }

    #[test]
    fn normalizes_tool_arguments_and_results() {
        assert_eq!(normalize_tool_arguments(None), "{}");
        assert_eq!(normalize_tool_arguments(Some(&Value::Null)), "{}");
        assert_eq!(
            normalize_tool_arguments(Some(&json!({"path": "backend"}))),
            "{\"path\":\"backend\"}"
        );

        let res = McpToolResult::from_openai_content(Some(&json!("file1.rs\nfile2.rs")), false);
        assert!(!res.is_error);
        assert_eq!(
            res.content,
            vec![json!({"type": "text", "text": "file1.rs\nfile2.rs"})]
        );
    }

    #[test]
    fn copies_and_syncs_auth_from_base_home_without_sharing_runtime_dbs() {
        let tmp = std::env::temp_dir().join(format!(
            "acpbox-auth-sync-test-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let base_home = tmp.join("home");
        std::fs::create_dir_all(base_home.join(".gemini/antigravity-cli")).unwrap();
        std::fs::create_dir_all(base_home.join(".gemini/antigravity")).unwrap();
        std::fs::create_dir_all(base_home.join(".local/share/keyrings")).unwrap();
        std::fs::create_dir_all(base_home.join(".config/gcloud")).unwrap();

        std::fs::write(
            base_home.join(".gemini/oauth_creds.json"),
            r#"{"token":"initial"}"#,
        )
        .unwrap();
        std::fs::write(
            base_home.join(".gemini/antigravity-cli/settings.json"),
            r#"{"modelProvider":"antigravity"}"#,
        )
        .unwrap();
        std::fs::write(
            base_home.join(".gemini/antigravity-cli/conversation_summaries.db"),
            "sqlite-bytes",
        )
        .unwrap();
        std::fs::write(
            base_home.join(".gemini/antigravity/mcp_oauth_tokens.json"),
            r#"{"srv":"tok"}"#,
        )
        .unwrap();
        std::fs::write(
            base_home.join(".local/share/keyrings/login.keyring"),
            "keyring-data",
        )
        .unwrap();
        std::fs::write(
            base_home.join(".config/gcloud/application_default_credentials.json"),
            r#"{"type":"authorized_user"}"#,
        )
        .unwrap();

        let cfg = write_worker_mcp_config(
            0,
            2,
            &base_home,
            MCP_SERVER_NAME,
            "http://127.0.0.1:8080/mcp/worker/0",
            1800,
        )
        .unwrap();

        // Auth & settings files are copied as real files (not symlinks).
        let worker_oauth = cfg.effective_home.join(".gemini/oauth_creds.json");
        assert!(!std::fs::symlink_metadata(&worker_oauth)
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(
            std::fs::read_to_string(&worker_oauth).unwrap(),
            r#"{"token":"initial"}"#
        );
        assert_eq!(
            std::fs::read_to_string(
                cfg.effective_home
                    .join(".gemini/antigravity-cli/settings.json")
            )
            .unwrap(),
            r#"{"modelProvider":"antigravity"}"#
        );
        assert_eq!(
            std::fs::read_to_string(
                cfg.effective_home
                    .join(".gemini/antigravity/mcp_oauth_tokens.json")
            )
            .unwrap(),
            r#"{"srv":"tok"}"#
        );
        assert_eq!(
            std::fs::read_to_string(
                cfg.effective_home
                    .join(".local/share/keyrings/login.keyring")
            )
            .unwrap(),
            "keyring-data"
        );
        assert_eq!(
            std::fs::read_to_string(
                cfg.effective_home
                    .join(".config/gcloud/application_default_credentials.json")
            )
            .unwrap(),
            r#"{"type":"authorized_user"}"#
        );

        // Mutable runtime DBs are NOT copied/shared.
        assert!(!cfg
            .effective_home
            .join(".gemini/antigravity-cli/conversation_summaries.db")
            .exists());

        // Second sync with no changes reports false.
        assert!(!sync_worker_auth_from_base_home(&base_home, &cfg.effective_home).unwrap());

        // Simulate post-boot login adding a new auth file in base_home.
        std::fs::write(
            base_home.join(".gemini/google_accounts.json"),
            r#"{"active":"user@example.com"}"#,
        )
        .unwrap();
        assert!(sync_worker_auth_from_base_home(&base_home, &cfg.effective_home).unwrap());
        assert_eq!(
            std::fs::read_to_string(cfg.effective_home.join(".gemini/google_accounts.json"))
                .unwrap(),
            r#"{"active":"user@example.com"}"#
        );
        // Worker mcp_config.json stays intact.
        assert!(cfg.config_path.is_file());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[test]
    fn ensure_symlink_is_idempotent_for_dangling_and_existing_src() {
        use std::os::unix::fs::{symlink, MetadataExt};

        let tmp = std::env::temp_dir().join(format!(
            "acpbox-ensure-symlink-test-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&tmp).unwrap();

        // Dangling symlink (src does not exist yet): repeated calls must keep
        // the existing link instead of removing and recreating it.
        let dangling_src = tmp.join("not-created-yet");
        let dangling_dst = tmp.join("dangling-link");
        symlink(&dangling_src, &dangling_dst).unwrap();
        let ino_before = std::fs::symlink_metadata(&dangling_dst).unwrap().ino();
        let target_before = std::fs::read_link(&dangling_dst).unwrap();
        ensure_symlink(&dangling_src, &dangling_dst).unwrap();
        ensure_symlink(&dangling_src, &dangling_dst).unwrap();
        assert!(!dangling_src.exists());
        assert_eq!(std::fs::read_link(&dangling_dst).unwrap(), target_before);
        assert_eq!(
            std::fs::symlink_metadata(&dangling_dst).unwrap().ino(),
            ino_before,
            "dangling symlink must not be removed and recreated"
        );

        // Dangling symlink with a relative target resolved via dst's parent.
        let rel_src = tmp.join("nested").join("real-later");
        let rel_dst = tmp.join("nested").join("link");
        std::fs::create_dir_all(rel_dst.parent().unwrap()).unwrap();
        symlink("real-later", &rel_dst).unwrap();
        ensure_symlink(&rel_src, &rel_dst).unwrap();
        ensure_symlink(&rel_src, &rel_dst).unwrap();
        assert_eq!(
            std::fs::read_link(&rel_dst).unwrap(),
            std::path::PathBuf::from("real-later")
        );

        // Existing src: first call creates the symlink, second call is a no-op.
        let real_src = tmp.join("real-src");
        std::fs::create_dir_all(&real_src).unwrap();
        let real_dst = tmp.join("real-link");
        ensure_symlink(&real_src, &real_dst).unwrap();
        let ino_real = std::fs::symlink_metadata(&real_dst).unwrap().ino();
        ensure_symlink(&real_src, &real_dst).unwrap();
        assert!(std::fs::symlink_metadata(&real_dst)
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(
            std::fs::canonicalize(&real_dst).unwrap(),
            std::fs::canonicalize(&real_src).unwrap()
        );
        assert_eq!(
            std::fs::symlink_metadata(&real_dst).unwrap().ino(),
            ino_real
        );

        // Matching via canonicalize when both exist but the link target is an
        // alias (symlink to a symlink) of src.
        let alias = tmp.join("alias-link");
        symlink(&real_src, &alias).unwrap();
        let alias_dst = tmp.join("alias-dst");
        symlink(&alias, &alias_dst).unwrap();
        let ino_alias_dst = std::fs::symlink_metadata(&alias_dst).unwrap().ino();
        ensure_symlink(&real_src, &alias_dst).unwrap();
        assert_eq!(
            std::fs::canonicalize(&alias_dst).unwrap(),
            std::fs::canonicalize(&real_src).unwrap()
        );
        assert_eq!(
            std::fs::symlink_metadata(&alias_dst).unwrap().ino(),
            ino_alias_dst,
            "alias symlink must not be removed and recreated"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
