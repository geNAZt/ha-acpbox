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

use anyhow::{anyhow, Context, Result};
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::oneshot;

use crate::openai::new_tool_call_id;
use crate::session::{SessionManager, SessionState};

pub const MCP_SERVER_NAME: &str = "client_tools";

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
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
    let mime = meta.strip_suffix(";base64")?;
    let mime = if mime.is_empty() {
        "application/octet-stream"
    } else {
        mime
    };
    Some((mime.to_string(), data.trim().to_string()))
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

// ---------- Axum HTTP / SSE MCP Endpoint Handlers ----------

pub async fn mcp_post_handler(
    State(sessions): State<Arc<SessionManager>>,
    Path(session_id): Path<String>,
    body: String,
) -> Response {
    let Some(session) = sessions.get_session(&session_id) else {
        return (StatusCode::NOT_FOUND, "unknown or expired MCP session").into_response();
    };
    session.touch();

    let payload: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => {
            let err = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": {"code": -32700, "message": format!("Parse error: {e}")},
            });
            return json_response(StatusCode::OK, &session_id, &err);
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
                return json_response(StatusCode::OK, &session_id, &err);
            }
            let mut responses = Vec::new();
            for item in items {
                if let Some(resp) = dispatch_rpc(&sessions, &session, item).await {
                    responses.push(resp);
                }
            }
            if responses.is_empty() {
                accepted_response(&session_id)
            } else {
                json_response(StatusCode::OK, &session_id, &Value::Array(responses))
            }
        }
        single => match dispatch_rpc(&sessions, &session, single).await {
            Some(resp) => json_response(StatusCode::OK, &session_id, &resp),
            None => accepted_response(&session_id),
        },
    }
}

pub async fn mcp_get_handler(
    State(sessions): State<Arc<SessionManager>>,
    Path(session_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let Some(session) = sessions.get_session(&session_id) else {
        return (StatusCode::NOT_FOUND, "unknown or expired MCP session").into_response();
    };
    session.touch();

    let accepts_sse = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.contains("text/event-stream"));

    if !accepts_sse {
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    }

    let rx = session.subscribe_mcp_notifications();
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
    if let Ok(hv) = HeaderValue::from_str(&session_id) {
        resp.headers_mut().insert("mcp-session-id", hv);
    }
    resp
}

pub async fn mcp_delete_handler(
    State(sessions): State<Arc<SessionManager>>,
    Path(session_id): Path<String>,
) -> Response {
    if let Some(session) = sessions.get_session(&session_id) {
        session.touch();
    }
    StatusCode::NO_CONTENT.into_response()
}

async fn dispatch_rpc(
    sessions: &Arc<SessionManager>,
    session: &Arc<SessionState>,
    msg: Value,
) -> Option<Value> {
    let id = msg.get("id").cloned();
    let is_notification = id.as_ref().is_none_or(Value::is_null);
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").unwrap_or(&Value::Null);

    if is_notification {
        tracing::debug!(mcp_session = %session.mcp_id(), method, "MCP notification received");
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

        "tools/list" => {
            let tools = session.mcp_tools();
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "tools": tools,
                }
            }))
        }

        "tools/call" => {
            let Some(name) = params
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
            else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32602,
                        "message": "tools/call requires a non-empty tool name",
                    }
                }));
            };

            let arguments = normalize_tool_arguments(params.get("arguments"));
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
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{"type": "text", "text": reason}],
                        "isError": true,
                    }
                }));
            }

            let tool_result = match rx.await {
                Ok(res) => res,
                Err(_) => McpToolResult::text(
                    "Tool execution aborted because the client session ended.",
                    true,
                ),
            };
            session.touch();

            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": tool_result.content,
                    "isError": tool_result.is_error,
                }
            }))
        }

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

        // Includes `server/discover`: returning -32601 avoids OAuth discovery probes.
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

fn json_response(status: StatusCode, session_id: &str, body: &Value) -> Response {
    let serialized = serde_json::to_string(body).unwrap_or_else(|_| "{}".to_string());
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    if let Ok(hv) = HeaderValue::from_str(session_id) {
        headers.insert("mcp-session-id", hv);
    }
    (status, headers, serialized).into_response()
}

fn accepted_response(session_id: &str) -> Response {
    let mut headers = HeaderMap::new();
    if let Ok(hv) = HeaderValue::from_str(session_id) {
        headers.insert("mcp-session-id", hv);
    }
    (StatusCode::ACCEPTED, headers).into_response()
}

// ---------- Stdio-to-HTTP Bridge for Stdio-Only ACP Agents ----------

/// Bridges newline-delimited MCP JSON-RPC on stdin/stdout to `http_url` via HTTP POST.
pub async fn run_stdio_http_bridge(http_url: &str) -> Result<()> {
    let without_scheme = http_url
        .strip_prefix("http://")
        .ok_or_else(|| anyhow!("MCP bridge URL must start with http://: {http_url}"))?;
    let (host_port, path) = match without_scheme.split_once('/') {
        Some((hp, rest)) => (hp, format!("/{rest}")),
        None => (without_scheme, "/".to_string()),
    };

    let mut stdin = BufReader::new(tokio::io::stdin());
    let mut stdout = tokio::io::stdout();
    let mut line = String::new();

    loop {
        line.clear();
        let n = stdin.read_line(&mut line).await?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(resp_body) = post_http1_json(host_port, &path, trimmed).await? {
            let body_trimmed = resp_body.trim();
            if !body_trimmed.is_empty() {
                stdout.write_all(body_trimmed.as_bytes()).await?;
                stdout.write_all(b"\n").await?;
                stdout.flush().await?;
            }
        }
    }
    Ok(())
}

async fn post_http1_json(host_port: &str, path: &str, json_body: &str) -> Result<Option<String>> {
    let mut stream = TcpStream::connect(host_port)
        .await
        .with_context(|| format!("failed connecting to MCP endpoint {host_port}"))?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{json_body}",
        json_body.len()
    );
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
    let text = String::from_utf8_lossy(&raw);
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        return Ok(None);
    };
    let status_line = head.lines().next().unwrap_or("");
    if status_line.contains(" 202 ") || status_line.contains(" 204 ") {
        return Ok(None);
    }
    let is_chunked = head.lines().any(|l| {
        l.to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
    });
    let decoded = if is_chunked {
        decode_http_chunked(body)
    } else {
        body.to_string()
    };
    if decoded.trim().is_empty() {
        return Ok(None);
    }
    Ok(Some(decoded))
}

fn decode_http_chunked(mut input: &str) -> String {
    let mut out = String::new();
    loop {
        let Some((len_hex, rest)) = input.split_once("\r\n") else {
            break;
        };
        let hex = len_hex.split(';').next().unwrap_or("").trim();
        let Ok(len) = usize::from_str_radix(hex, 16) else {
            break;
        };
        if len == 0 || rest.len() < len {
            break;
        }
        out.push_str(&rest[..len]);
        input = rest.get(len + 2..).unwrap_or("");
    }
    out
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
}
