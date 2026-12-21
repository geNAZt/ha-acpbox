//! End-to-end integration tests for gateway feature behavior:
//! - Usage / context-size propagation in chat completions and responses APIs.
//! - Auto-update only runs when no sessions are active.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use acpbox_gateway::app::{build_router, loopback_mcp_base_url};
use acpbox_gateway::config::{AcpConfig, Config, GatewayConfig};
use acpbox_gateway::session::SessionManager;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const MOCK_USAGE_AGENT_PY: &str = r#"
import json
import sys

send_lock = __import__("threading").Lock()
sessions = {}
session_counter = 0

def send(obj):
    with send_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def result_for(sid):
    return {
        "sessionId": sid,
        "models": {"availableModels": [{"modelId": "mock-model"}], "currentModelId": "mock-model"},
        "modes": {"availableModes": [{"id": "default"}], "currentModeId": "default"},
    }

def handle(req):
    global session_counter
    method = req.get("method")
    params = req.get("params") or {}
    rid = req.get("id")

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "mcpCapabilities": {"http": True},
                    "sessionCapabilities": {"close": {}, "load": {}, "resume": {}},
                    "loadSession": True,
                },
            },
        })
        return

    if method == "session/new":
        session_counter += 1
        sid = f"usage-sess-{session_counter}"
        sessions[sid] = {"turn": 0}
        send({"jsonrpc": "2.0", "id": rid, "result": result_for(sid)})
        return

    if method == "session/prompt":
        sid = params.get("sessionId")
        sess = sessions.get(sid)
        if not sess:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "unknown session"}})
            return
        sess["turn"] += 1
        # Emit a usage_update notification with used=155 and size=1000000 before the result.
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "usage_update",
                    "used": 155,
                    "size": 1000000,
                },
            },
        })
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "stopReason": "end_turn",
                "usage": {"inputTokens": 120, "outputTokens": 35, "totalTokens": 155},
            },
        })
        return

    if method == "session/close":
        sessions.pop(params.get("sessionId"), None)
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
        return

    # Unknown method -> error
    send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {method}"}})

for raw_line in sys.stdin:
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    try:
        msg = json.loads(raw_line)
    except Exception:
        continue
    handle(msg)
"#;

const MOCK_AUTOUPDATE_AGENT_PY: &str = r#"
import json
import sys

send_lock = __import__("threading").Lock()
sessions = {}
session_counter = 0

def send(obj):
    with send_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def result_for(sid):
    return {
        "sessionId": sid,
        "models": {"availableModels": [{"modelId": "mock-model"}], "currentModelId": "mock-model"},
        "modes": {"availableModes": [{"id": "default"}], "currentModeId": "default"},
    }

def handle(req):
    global session_counter
    method = req.get("method")
    params = req.get("params") or {}
    rid = req.get("id")

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "mcpCapabilities": {"http": True},
                    "sessionCapabilities": {"close": {}, "load": {}, "resume": {}},
                    "loadSession": True,
                },
            },
        })
        return

    if method == "session/new":
        session_counter += 1
        sid = f"auto-sess-{session_counter}"
        sessions[sid] = {"turn": 0}
        send({"jsonrpc": "2.0", "id": rid, "result": result_for(sid)})
        return

    if method == "session/prompt":
        sid = params.get("sessionId")
        sess = sessions.get(sid)
        if not sess:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "unknown session"}})
            return
        sess["turn"] += 1
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"auto-update test reply turn={sess['turn']}"},
                },
            },
        })
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
        return

    if method == "session/close":
        sessions.pop(params.get("sessionId"), None)
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
        return

    # Unknown method -> error
    send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {method}"}})

for raw_line in sys.stdin:
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    try:
        msg = json.loads(raw_line)
    except Exception:
        continue
    handle(msg)
"#;

const MOCK_RESOURCE_AGENT_PY: &str = r#"
import json
import sys

send_lock = __import__("threading").Lock()
sessions = {}
session_counter = 0

def send(obj):
    with send_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def result_for(sid):
    return {
        "sessionId": sid,
        "models": {"availableModels": [{"modelId": "mock-model"}], "currentModelId": "mock-model"},
        "modes": {"availableModes": [{"id": "default"}], "currentModeId": "default"},
    }

def handle(req):
    global session_counter
    method = req.get("method")
    params = req.get("params") or {}
    rid = req.get("id")

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "mcpCapabilities": {"http": True},
                    "sessionCapabilities": {"close": {}, "load": {}, "resume": {}},
                    "loadSession": True,
                    "promptCapabilities": {
                        "image": True,
                        "audio": True,
                        "embeddedContext": True,
                    },
                },
            },
        })
        return

    if method == "session/new":
        session_counter += 1
        sid = f"res-sess-{session_counter}"
        sessions[sid] = {"turn": 0}
        send({"jsonrpc": "2.0", "id": rid, "result": result_for(sid)})
        return

    if method == "session/prompt":
        sid = params.get("sessionId")
        sess = sessions.get(sid)
        if not sess:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "unknown session"}})
            return
        sess["turn"] += 1
        # Inspect the prompt blocks for an embedded resource block and echo its
        # exact ACP payload back as the assistant text reply.
        reply = "no-resource-found"
        for block in params.get("prompt") or []:
            if block.get("type") == "resource":
                res = block.get("resource") or {}
                reply = f"uri={res.get('uri')};mime={res.get('mimeType')};blob={res.get('blob')}"
                break
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": reply},
                },
            },
        })
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
        return

    if method == "session/close":
        sessions.pop(params.get("sessionId"), None)
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
        return

    # Unknown method -> error
    send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {method}"}})

for raw_line in sys.stdin:
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    try:
        msg = json.loads(raw_line)
    except Exception:
        continue
    handle(msg)
"#;

const MOCK_RICH_FEATURES_AGENT_PY: &str = r#"
import json
import sys

send_lock = __import__("threading").Lock()
sessions = {}
session_counter = 0

def send(obj):
    with send_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def result_for(sid):
    return {
        "sessionId": sid,
        "models": {"availableModels": [{"modelId": "mock-model"}], "currentModelId": "mock-model"},
        "modes": {"availableModes": [{"id": "default"}], "currentModeId": "default"},
        "configOptions": [
            {
                "id": "thought_level",
                "category": "thought_level",
                "type": "select",
                "currentValue": "high",
                "options": [
                    {"value": "low"},
                    {"value": "medium"},
                    {"value": "high"},
                    {"value": "xhigh"},
                ],
            }
        ],
    }

def handle(req):
    global session_counter
    method = req.get("method")
    params = req.get("params") or {}
    rid = req.get("id")

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "promptCapabilities": {"image": True, "audio": True, "embeddedContext": True},
                    "sessionCapabilities": {"fork": {}, "close": {}, "list": {}},
                },
                "_meta": {"antigravity": {"systemPrompt": {"append": True}, "turnUsage": True}},
            },
        })
        return

    if method == "session/new":
        session_counter += 1
        sid = f"rich-sess-{session_counter}"
        sys_append = (
            (params.get("_meta") or {}).get("antigravity", {}).get("systemPrompt", {}).get("append")
        )
        sessions[sid] = {"turn": 0, "sys_append": sys_append, "config_options": {}}
        send({"jsonrpc": "2.0", "id": rid, "result": result_for(sid)})
        return

    if method == "session/set_config_option":
        sess = sessions.get(params.get("sessionId"))
        if sess is not None:
            sess["config_options"][params.get("configId")] = params.get("value")
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
        return

    if method == "session/prompt":
        sid = params.get("sessionId")
        sess = sessions.get(sid)
        if not sess:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "unknown session"}})
            return
        sess["turn"] += 1
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": sid,
            "update": {"sessionUpdate": "agent_thought_chunk",
                       "content": {"type": "text", "text": "thinking-step"}},
        }})
        thought = (sess.get("config_options") or {}).get("thought_level")
        has_sys_tag = False
        res = "none"
        for block in params.get("prompt") or []:
            btype = block.get("type")
            if btype == "resource":
                r = block.get("resource") or {}
                res = "{}|{}|{}".format(r.get("uri"), r.get("mimeType"), r.get("blob"))
            elif btype == "text":
                if "<system_instructions>" in (block.get("text") or ""):
                    has_sys_tag = True
        report = ("sys_append={sys_append} thought={thought} has_sys_tag={has_sys_tag} "
                  "res={res} TAIL_STOP_HERE_EXTRA").format(
            sys_append=sess.get("sys_append"),
            thought=thought,
            has_sys_tag=str(bool(has_sys_tag)).lower(),
            res=res,
        )
        # Emit the report as two separate message chunks so live streaming sees multiple deltas.
        mid = len(report) // 2
        for part in (report[:mid], report[mid:]):
            send({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": sid,
                "update": {"sessionUpdate": "agent_message_chunk",
                           "content": {"type": "text", "text": part}},
            }})
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "stopReason": "end_turn",
            "_meta": {"antigravity": {"turnUsage": {"inputTokens": 12, "outputTokens": 7, "totalTokens": 19}}},
        }})
        return

    if method == "session/close":
        sessions.pop(params.get("sessionId"), None)
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
        return

    # Unknown method -> error
    send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {method}"}})

for raw_line in sys.stdin:
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    try:
        msg = json.loads(raw_line)
    except Exception:
        continue
    handle(msg)
"#;

struct TestGateway {
    addr: SocketAddr,
    sessions: Arc<SessionManager>,
    _script_dir: PathBuf, // kept alive so cleanup removes it at the end of the test
}

async fn start_gateway(
    home: &PathBuf,
    mock_agent_py: &str,
    config_overrides: impl FnOnce(&mut Config),
) -> TestGateway {
    let script_dir = home.join(format!("../scripts-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&script_dir).expect("create script dir");
    let script_path = script_dir.join("mock_acp.py");
    std::fs::write(&script_path, mock_agent_py).expect("write mock agent");

    let workspace = script_dir.join("workspace");
    std::fs::create_dir_all(&workspace).expect("create workspace");

    let mut acp_env = HashMap::new();
    acp_env.insert("HOME".into(), home.to_string_lossy().into_owned());

    let mut config = Config {
        acp: AcpConfig {
            command: vec![
                "python3".into(),
                "-u".into(),
                script_path.to_string_lossy().into_owned(),
            ],
            env: acp_env,
            workspace: workspace.to_string_lossy().into_owned(),
            stderr: "inherit".into(),
            stderr_pipe_split: false,
        },
        gateway: GatewayConfig {
            host: "127.0.0.1".into(),
            port: 0,
            workers: 1,
            max_workers: 1,
            threads: 1,
            session_ttl_secs: 60,
            turn_timeout_secs: 15,
            mcp_timeout_secs: 1800,
            max_sessions: 32,
            auto_update: false,
            auto_update_interval_secs: 3600,
            auto_update_command: Vec::new(),
        },
    };
    config_overrides(&mut config);

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let sessions = SessionManager::new_unstarted(&config);
    sessions.set_mcp_base_url(loopback_mcp_base_url(addr));
    let router = build_router(Arc::clone(&sessions));

    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    sessions.start_workers().await.expect("start workers");

    TestGateway {
        addr,
        sessions,
        _script_dir: script_dir,
    }
}

async fn post_json(gw: &TestGateway, path: &str, session_key: &str, body: &Value) -> (u16, String) {
    let payload = serde_json::to_string(body).expect("serialize");
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\nX-Session-Id: {}\r\n\r\n{}",
        path, gw.addr, payload.len(), session_key, payload
    );
    let mut stream = TcpStream::connect(gw.addr).await.expect("connect");
    stream.write_all(req.as_bytes()).await.expect("write req");
    stream.flush().await.expect("flush");

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read resp");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body_raw) = text.split_once("\r\n\r\n").expect("http split");
    let status_line = head.lines().next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("status code");
    let is_chunked = head.lines().any(|l| {
        l.to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
    });
    let decoded = if is_chunked {
        decode_chunked(body_raw)
    } else {
        body_raw.to_string()
    };
    (status, decoded)
}

async fn post_chat(gw: &TestGateway, session_key: &str, body: &Value) -> (u16, String) {
    post_json(gw, "/v1/chat/completions", session_key, body).await
}

async fn post_responses(gw: &TestGateway, session_key: &str, body: &Value) -> (u16, String) {
    post_json(gw, "/v1/responses", session_key, body).await
}

fn decode_chunked(mut input: &str) -> String {
    let mut out = String::new();
    loop {
        let Some((len_hex, rest)) = input.split_once("\r\n") else {
            break;
        };
        let Ok(len) = usize::from_str_radix(len_hex.trim(), 16) else {
            break;
        };
        if len == 0 {
            break;
        }
        out.push_str(&rest[..len]);
        input = &rest[len + 2..];
    }
    out
}

/// Raw HTTP request helper supporting arbitrary methods, content types, and bodies
/// (needed for multipart uploads and non-POST file/responses CRUD endpoints).
async fn raw_req(
    gw: &TestGateway,
    method: &str,
    path: &str,
    session_key: &str,
    content_type: &str,
    body: &str,
) -> (u16, String) {
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: {content_type}\r\nConnection: close\r\nContent-Length: {}\r\nX-Session-Id: {session_key}\r\n\r\n{body}",
        gw.addr,
        body.len()
    );
    let mut stream = TcpStream::connect(gw.addr).await.expect("connect");
    stream.write_all(req.as_bytes()).await.expect("write req");
    stream.flush().await.expect("flush");

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read resp");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body_raw) = text.split_once("\r\n\r\n").expect("http split");
    let status: u16 = head
        .lines()
        .next()
        .unwrap_or("")
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("status code");
    let is_chunked = head.lines().any(|l| {
        l.to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
    });
    let decoded = if is_chunked {
        decode_chunked(body_raw)
    } else {
        body_raw.to_string()
    };
    (status, decoded)
}

/// Parse the `data:` JSON payloads out of an SSE body.
fn sse_data(raw: &str) -> Vec<Value> {
    raw.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect()
}

/// Parse the usage object from a chat completions response body or an SSE frame set.
fn extract_usage_chat(raw: &str) -> Option<Value> {
    // Try to parse raw as a full JSON doc first (non-streaming responses are plain JSON).
    if let Ok(v) = serde_json::from_str::<Value>(raw) {
        return v.get("usage").cloned();
    }
    // Otherwise scan SSE frames for the last `data:` chunk that has a "usage" field.
    let mut found = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("data:") {
            continue;
        }
        let payload = trimmed.trim_start_matches("data:").trim();
        if payload == "[DONE]" {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(payload) {
            if let Some(u) = v.get("usage").cloned() {
                if u.is_object() && !u.as_object().unwrap().is_empty() {
                    found = Some(u);
                }
            }
        }
    }
    found
}

/// Parse the usage object from an /v1/responses response body or SSE frames.
fn extract_usage_responses(raw: &str) -> Option<Value> {
    // Non-streaming: plain JSON doc with a top-level `usage` field.
    if let Ok(v) = serde_json::from_str::<Value>(raw) {
        return v.get("usage").cloned();
    }
    // Streaming: scan all events for one containing "response"."usage" (created + completed both carry it).
    let mut found = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("data:") {
            continue;
        }
        let payload = trimmed.trim_start_matches("data:").trim();
        if payload == "[DONE]" {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(payload) {
            if let Some(resp) = v.get("response") {
                if let Some(u) = resp.get("usage").cloned() {
                    if u.is_object() && !u.as_object().unwrap().is_empty() {
                        found = Some(u);
                    }
                }
            } else if let Some(u) = v.get("usage").cloned() {
                if u.is_object() && !u.as_object().unwrap().is_empty() {
                    found = Some(u);
                }
            }
        }
    }
    found
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_usage_and_context_size_returned_to_callers() {
    // Shared temp root for the whole test so cleanup removes everything.
    let root = std::env::temp_dir().join(format!(
        "acpbox-e2e-features-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let home = root.join("home");
    std::fs::create_dir_all(&home).expect("create shared home dir");

    let gw = start_gateway(&home, MOCK_USAGE_AGENT_PY, |_| {}).await;

    // Non-streaming chat completions: usage should contain all five fields.
    let body = json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "hello"}],
    });
    let (status1, raw1) = post_chat(&gw, "usage-test-1", &body).await;
    assert_eq!(status1, 200, "non-streaming chat failed: {raw1}");
    let usage1 = extract_usage_chat(&raw1)
        .unwrap_or_else(|| panic!("missing usage in non-streaming response: {raw1}"));
    assert_eq!(
        usage1["prompt_tokens"],
        json!(120),
        "unexpected prompt_tokens: {raw1}"
    );
    assert_eq!(
        usage1["completion_tokens"],
        json!(35),
        "unexpected completion_tokens: {raw1}"
    );
    assert_eq!(
        usage1["total_tokens"],
        json!(155),
        "unexpected total_tokens: {raw1}"
    );
    assert_eq!(
        usage1["context_size"],
        json!(1000000),
        "unexpected context_size: {raw1}"
    );
    assert_eq!(
        usage1["context_used"],
        json!(155),
        "unexpected context_used: {raw1}"
    );

    // Streaming chat completions with include_usage: trailing SSE chunk carries all five fields.
    let body = json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "hello stream"}],
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    let (status2, raw2) = post_chat(&gw, "usage-test-2", &body).await;
    assert_eq!(status2, 200, "streaming chat failed: {raw2}");
    let usage2 = extract_usage_chat(&raw2)
        .unwrap_or_else(|| panic!("missing usage in streaming response: {raw2}"));
    assert_eq!(
        usage2["prompt_tokens"],
        json!(120),
        "unexpected prompt_tokens: {raw2}"
    );
    assert_eq!(
        usage2["completion_tokens"],
        json!(35),
        "unexpected completion_tokens: {raw2}"
    );
    assert_eq!(
        usage2["total_tokens"],
        json!(155),
        "unexpected total_tokens: {raw2}"
    );
    assert_eq!(
        usage2["context_size"],
        json!(1000000),
        "unexpected context_size: {raw2}"
    );
    assert_eq!(
        usage2["context_used"],
        json!(155),
        "unexpected context_used: {raw2}"
    );

    // Non-streaming /v1/responses
    let body = json!({
        "model": "mock-model",
        "input": "hello responses",
    });
    let (status3, raw3) = post_responses(&gw, "usage-test-3", &body).await;
    assert_eq!(status3, 200, "non-streaming responses failed: {raw3}");
    let usage3 = extract_usage_responses(&raw3)
        .unwrap_or_else(|| panic!("missing usage in non-streaming response: {raw3}"));
    assert_eq!(
        usage3["input_tokens"],
        json!(120),
        "unexpected input_tokens: {raw3}"
    );
    assert_eq!(
        usage3["output_tokens"],
        json!(35),
        "unexpected output_tokens: {raw3}"
    );
    assert_eq!(
        usage3["total_tokens"],
        json!(155),
        "unexpected total_tokens: {raw3}"
    );
    assert_eq!(
        usage3["context_size"],
        json!(1000000),
        "unexpected context_size: {raw3}"
    );
    assert_eq!(
        usage3["context_used"],
        json!(155),
        "unexpected context_used: {raw3}"
    );

    // Streaming /v1/responses
    let body = json!({
        "model": "mock-model",
        "input": "hello responses stream",
        "stream": true,
    });
    let (status4, raw4) = post_responses(&gw, "usage-test-4", &body).await;
    assert_eq!(status4, 200, "streaming responses failed: {raw4}");
    let usage4 = extract_usage_responses(&raw4)
        .unwrap_or_else(|| panic!("missing usage in streaming response: {raw4}"));
    assert_eq!(
        usage4["input_tokens"],
        json!(120),
        "unexpected input_tokens: {raw4}"
    );
    assert_eq!(
        usage4["output_tokens"],
        json!(35),
        "unexpected output_tokens: {raw4}"
    );
    assert_eq!(
        usage4["total_tokens"],
        json!(155),
        "unexpected total_tokens: {raw4}"
    );
    assert_eq!(
        usage4["context_size"],
        json!(1000000),
        "unexpected context_size: {raw4}"
    );
    assert_eq!(
        usage4["context_used"],
        json!(155),
        "unexpected context_used: {raw4}"
    );

    gw.sessions.shutdown_all().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_auto_update_only_runs_when_no_session_active() {
    let root = std::env::temp_dir().join(format!(
        "acpbox-e2e-features-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let home = root.join("home");
    std::fs::create_dir_all(&home).expect("create shared home dir");
    let marker_path = root.join("updated.marker");

    // Auto-update command writes a marker file when executed.
    let update_cmd = vec![
        "python3".to_string(),
        "-c".to_string(),
        "open(__import__('sys').argv[1], 'a').write('updated\\n')".to_string(),
        marker_path.to_string_lossy().into_owned(),
    ];

    let gw = start_gateway(&home, MOCK_AUTOUPDATE_AGENT_PY, |config| {
        config.gateway.auto_update = true;
        config.gateway.auto_update_interval_secs = 1;
        config.gateway.session_ttl_secs = 2;
        config.gateway.auto_update_command = update_cmd;
    })
    .await;

    // Send a request so a live session stays active in SessionManager.
    let body = json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "hello"}],
    });
    let (status, raw) = post_chat(&gw, "auto-update-key", &body).await;
    assert_eq!(status, 200, "initial request failed: {raw}");

    // A live session is active right now -> auto-update must refuse to run.
    assert!(
        gw.sessions.has_active_sessions(),
        "expected active sessions after request"
    );
    let ran = gw.sessions.try_auto_update_if_idle().await;
    assert!(!ran, "auto-update should not run while sessions are active");
    assert!(
        !marker_path.exists(),
        "marker file appeared while a session was active"
    );

    // Wait ~0.5s more (still within TTL=2s) and verify the marker still does not exist.
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    assert!(
        !marker_path.exists(),
        "marker file appeared during active window even though auto-update interval elapsed"
    );

    // The background reaper ticks at most every `min(15s, max(interval, 200ms))` = 1s for an
    // interval of 1s and expires sessions whose last activity is older than TTL=2s. Poll up to
    // 5 seconds waiting for the marker file so we prove the reaper automatically runs the update
    // once no session is active.
    let mut marker_appeared = false;
    for _ in 0..50 {
        if marker_path.exists() {
            marker_appeared = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert!(
        marker_appeared,
        "background reaper did not run auto-update after the idle session expired"
    );

    // Workers should have been restarted cleanly: a fresh request still succeeds.
    let (status2, raw2) = post_chat(&gw, "auto-update-key-2", &body).await;
    assert_eq!(status2, 200, "post-update request failed: {raw2}");

    gw.sessions.shutdown_all().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_chat_completions_forwards_file_attachment_as_acp_resource() {
    let root = std::env::temp_dir().join(format!(
        "acpbox-e2e-features-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let home = root.join("home");
    std::fs::create_dir_all(&home).expect("create shared home dir");

    let gw = start_gateway(&home, MOCK_RESOURCE_AGENT_PY, |_| {}).await;

    // An OpenAI-style `file` content block with an inline data URL must be
    // translated into an ACP `resource` block and reach the agent intact.
    let body = json!({
        "model": "default",
        "stream": false,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "file", "file": {"filename": "label.pdf", "file_data": "data:application/pdf;base64,JVBERi0xLjQK"}},
                {"type": "text", "text": "Read this PDF"}
            ]
        }]
    });
    let (status, raw) = post_chat(&gw, "resource-test-1", &body).await;
    assert_eq!(
        status, 200,
        "chat completions with file attachment failed: {raw}"
    );
    assert!(
        raw.contains("uri=file:///label.pdf;mime=application/pdf;blob=JVBERi0xLjQK"),
        "expected the ACP resource echo in the response body: {raw}"
    );

    gw.sessions.shutdown_all().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_reasoning_effort_thought_chunks_native_system_prompt_and_response_format() {
    let root = std::env::temp_dir().join(format!(
        "acpbox-e2e-features-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let home = root.join("home");
    std::fs::create_dir_all(&home).expect("create shared home dir");

    let gw = start_gateway(&home, MOCK_RICH_FEATURES_AGENT_PY, |_| {}).await;

    // reasoning_effort LOW must select the `low` thought_level config option; the system
    // message and the json_object response_format directive must arrive via the native
    // system-prompt append channel (no <system_instructions> block); the stop sequence
    // must truncate the agent output; turn usage must come from the prompt result _meta.
    let body = json!({
        "model": "mock-model",
        "stream": false,
        "stop": ["STOP_HERE"],
        "reasoning_effort": "LOW",
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"}
        ]
    });
    let (status, raw) = post_chat(&gw, "rich-chat-1", &body).await;
    assert_eq!(status, 200, "chat completions failed: {raw}");

    let resp: Value = serde_json::from_str(&raw).expect("chat json");
    let message = &resp["choices"][0]["message"];
    assert_eq!(
        message["reasoning_content"],
        json!("thinking-step"),
        "expected the thought chunk as reasoning_content: {raw}"
    );
    let content = message["content"].as_str().unwrap_or("").to_string();
    assert!(
        content.contains("sys_append="),
        "expected sys_append report in content: {content}"
    );
    assert!(
        content.contains("thought=low"),
        "expected reasoning_effort LOW mapped to thought=low: {content}"
    );
    assert!(
        content.contains("has_sys_tag=false"),
        "expected no <system_instructions> block with native system prompt: {content}"
    );
    assert!(
        content.contains("Be brief."),
        "expected the system message in the appended native system prompt: {content}"
    );
    assert!(
        content.contains("JSON"),
        "expected the json_object response_format directive: {content}"
    );
    assert!(
        !content.contains("STOP_HERE"),
        "stop sequence did not truncate output: {content}"
    );
    assert!(
        !content.contains("EXTRA"),
        "tail after the stop sequence was not truncated: {content}"
    );
    assert_eq!(
        resp["usage"]["total_tokens"],
        json!(19),
        "expected turn usage from prompt result _meta: {raw}"
    );

    gw.sessions.shutdown_all().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_files_api_upload_and_file_id_reference() {
    let root = std::env::temp_dir().join(format!(
        "acpbox-e2e-features-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let home = root.join("home");
    std::fs::create_dir_all(&home).expect("create shared home dir");

    let gw = start_gateway(&home, MOCK_RICH_FEATURES_AGENT_PY, |_| {}).await;

    // Upload via multipart/form-data without a part Content-Type so the gateway must
    // infer application/pdf from the .pdf filename.
    let boundary = "acpbox-rich-features-boundary";
    let multipart = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"spec.pdf\"\r\n\r\n%PDF-1.4\n\r\n--{boundary}--\r\n"
    );
    let (status, raw) = raw_req(
        &gw,
        "POST",
        "/v1/files",
        "rich-files-1",
        &format!("multipart/form-data; boundary={boundary}"),
        &multipart,
    )
    .await;
    assert_eq!(status, 200, "file upload failed: {raw}");
    let up: Value = serde_json::from_str(&raw).expect("upload json");
    assert_eq!(
        up["filename"],
        json!("spec.pdf"),
        "unexpected upload metadata: {raw}"
    );
    assert_eq!(up["bytes"], json!(9), "unexpected byte count: {raw}");
    let fid = up["id"].as_str().expect("file id").to_string();

    let (status, raw) = raw_req(&gw, "GET", "/v1/files", "rich-files-1", "", "").await;
    assert_eq!(status, 200, "list files failed: {raw}");
    let list: Value = serde_json::from_str(&raw).expect("list json");
    assert!(
        list["data"]
            .as_array()
            .is_some_and(|a| a.iter().any(|f| f["id"] == json!(fid))),
        "uploaded file missing from list: {raw}"
    );

    let (status, raw) = raw_req(
        &gw,
        "GET",
        &format!("/v1/files/{fid}"),
        "rich-files-1",
        "",
        "",
    )
    .await;
    assert_eq!(status, 200, "get file by id failed: {raw}");
    let fetched: Value = serde_json::from_str(&raw).expect("file json");
    assert_eq!(fetched["id"], json!(fid), "unexpected file metadata: {raw}");

    let (status, raw) = raw_req(
        &gw,
        "GET",
        &format!("/v1/files/{fid}/content"),
        "rich-files-1",
        "",
        "",
    )
    .await;
    assert_eq!(status, 200, "file content fetch failed: {raw}");
    assert_eq!(raw, "%PDF-1.4\n", "unexpected file content bytes: {raw:?}");

    // Referencing the file by id in a chat request must forward it to the agent as an
    // ACP resource block with the inferred mime type and stored blob.
    let body = json!({
        "model": "mock-model",
        "stream": false,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "file", "file": {"file_id": fid}}
            ]
        }]
    });
    let (status, raw) = post_chat(&gw, "rich-files-1", &body).await;
    assert_eq!(status, 200, "chat with file_id failed: {raw}");
    assert!(
        raw.contains("res=file:///spec.pdf|application/pdf|JVBERi0xLjQK"),
        "expected resource echo with inferred mime and blob: {raw}"
    );

    let (status, raw) = raw_req(
        &gw,
        "DELETE",
        &format!("/v1/files/{fid}"),
        "rich-files-1",
        "",
        "",
    )
    .await;
    assert_eq!(status, 200, "delete file failed: {raw}");
    let del: Value = serde_json::from_str(&raw).expect("delete json");
    assert_eq!(
        del["deleted"],
        json!(true),
        "unexpected delete response: {raw}"
    );

    let (status, _) = raw_req(
        &gw,
        "GET",
        &format!("/v1/files/{fid}"),
        "rich-files-1",
        "",
        "",
    )
    .await;
    assert_eq!(status, 404, "deleted file is still retrievable");

    gw.sessions.shutdown_all().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_responses_live_streaming_and_crud() {
    let root = std::env::temp_dir().join(format!(
        "acpbox-e2e-features-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let home = root.join("home");
    std::fs::create_dir_all(&home).expect("create shared home dir");

    let gw = start_gateway(&home, MOCK_RICH_FEATURES_AGENT_PY, |_| {}).await;

    let body = json!({
        "model": "mock-model",
        "stream": true,
        "reasoning": {"effort": "medium"},
        "input": "hello"
    });
    let (status, raw) = post_responses(&gw, "rich-resp-1", &body).await;
    assert_eq!(status, 200, "responses stream failed: {raw}");

    let events = sse_data(&raw);
    assert!(
        events.iter().any(|e| e["type"] == "response.created"),
        "no response.created event: {raw}"
    );
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "response.reasoning_summary_text.delta"
                && e["delta"]
                    .as_str()
                    .is_some_and(|d| d.contains("thinking-step"))),
        "no reasoning delta carrying the thought text: {raw}"
    );
    let text_deltas: Vec<&Value> = events
        .iter()
        .filter(|e| e["type"] == "response.output_text.delta")
        .collect();
    assert!(
        text_deltas.len() >= 2,
        "expected at least two output_text.delta events, got {}: {raw}",
        text_deltas.len()
    );
    let completed = events
        .iter()
        .find(|e| e["type"] == "response.completed")
        .expect("no response.completed event");
    let response = &completed["response"];
    assert!(
        response["output_text"]
            .as_str()
            .is_some_and(|t| t.contains("thought=medium")),
        "completed output_text missing thought=medium: {raw}"
    );
    assert!(
        response["output"]
            .as_array()
            .is_some_and(|a| a.iter().any(|o| o["type"] == "reasoning")),
        "completed response missing a reasoning output item: {raw}"
    );
    let rid = response["id"].as_str().expect("response id").to_string();

    let (status, raw) = raw_req(
        &gw,
        "GET",
        &format!("/v1/responses/{rid}"),
        "rich-resp-1",
        "",
        "",
    )
    .await;
    assert_eq!(status, 200, "get response by id failed: {raw}");
    let fetched: Value = serde_json::from_str(&raw).expect("response json");
    assert_eq!(
        fetched["id"],
        json!(rid),
        "unexpected stored response: {raw}"
    );

    let (status, raw) = raw_req(
        &gw,
        "DELETE",
        &format!("/v1/responses/{rid}"),
        "rich-resp-1",
        "",
        "",
    )
    .await;
    assert_eq!(status, 200, "delete response failed: {raw}");
    let del: Value = serde_json::from_str(&raw).expect("delete json");
    assert_eq!(
        del["deleted"],
        json!(true),
        "unexpected delete response: {raw}"
    );

    let (status, _) = raw_req(
        &gw,
        "GET",
        &format!("/v1/responses/{rid}"),
        "rich-resp-1",
        "",
        "",
    )
    .await;
    assert_eq!(status, 404, "deleted response is still retrievable");

    gw.sessions.shutdown_all().await;
    std::fs::remove_dir_all(&root).ok();
}

const MOCK_AGY_NESTED_META_AGENT_PY: &str = r#"
import json
import sys

send_lock = __import__("threading").Lock()
sessions = {}
session_counter = 0

def send(obj):
    with send_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def result_for(sid):
    return {
        "sessionId": sid,
        "models": {"availableModels": [{"modelId": "mock-model"}], "currentModelId": "mock-model"},
        "modes": {"availableModes": [{"id": "default"}], "currentModeId": "default"},
    }

def handle(req):
    global session_counter
    method = req.get("method")
    params = req.get("params") or {}
    rid = req.get("id")

    if method == "initialize":
        # Mirror real AGY: `_meta.antigravity` is nested inside `agentCapabilities`.
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "mcpCapabilities": {"http": True},
                    "sessionCapabilities": {"close": {}, "load": {}, "resume": {}, "fork": {}},
                    "loadSession": True,
                    "_meta": {
                        "antigravity": {
                            "tier": True,
                            "systemPrompt": {"append": True},
                            "autoReview": True,
                            "turnUsage": True,
                        }
                    },
                },
            },
        })
        return

    if method == "session/new":
        session_counter += 1
        sid = f"nested-sess-{session_counter}"
        sys_append = (
            (params.get("_meta") or {}).get("antigravity", {}).get("systemPrompt", {}).get("append")
        )
        sessions[sid] = {"turn": 0, "sys_append": sys_append}
        send({"jsonrpc": "2.0", "id": rid, "result": result_for(sid)})
        return

    if method == "session/prompt":
        sid = params.get("sessionId")
        sess = sessions.get(sid)
        if not sess:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "unknown session"}})
            return
        sess["turn"] += 1
        turn = sess["turn"]
        has_sys_tag = any(
            b.get("type") == "text" and "<system_instructions>" in (b.get("text") or "")
            for b in (params.get("prompt") or [])
        )
        # Emit two reasoning chunks like real AGY (multi-step thinking within a single turn).
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": sid,
            "update": {"sessionUpdate": "agent_thought_chunk",
                       "content": {"type": "text", "text": f"Thought A for turn {turn}.\n\n"}},
        }})
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": sid,
            "update": {"sessionUpdate": "agent_thought_chunk",
                       "content": {"type": "text", "text": f"Thought B for turn {turn}.\n\n"}},
        }})
        reply = f"sid={sid} turn={turn} sys_append={sess.get('sys_append')} has_sys_tag={str(has_sys_tag).lower()}"
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": sid,
            "update": {"sessionUpdate": "agent_message_chunk",
                       "content": {"type": "text", "text": reply}},
        }})
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
        return

    if method == "session/close":
        sessions.pop(params.get("sessionId"), None)
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
        return

    send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {method}"}})

for raw_line in sys.stdin:
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    try:
        msg = json.loads(raw_line)
    except Exception:
        continue
    handle(msg)
"#;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_nested_meta_system_prompt_reasoning_session_reuse_and_oversized_400() {
    let root = std::env::temp_dir().join(format!(
        "acpbox-e2e-nested-reasoning-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let home = root.join("home");
    std::fs::create_dir_all(&home).expect("create shared home dir");

    let gw = start_gateway(&home, MOCK_AGY_NESTED_META_AGENT_PY, |_| {}).await;

    // Turn 1 (streaming): verify nested `agentCapabilities._meta.antigravity.systemPrompt.append`
    // is detected and used instead of `<system_instructions>`, and capture streamed reasoning + content.
    let turn1_body = json!({
        "model": "mock-model",
        "stream": true,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "First question"},
        ],
    });
    let (status1, raw1) = post_chat(&gw, "", &turn1_body).await;
    assert_eq!(status1, 200, "turn 1 failed: {raw1}");

    let frames1 = sse_data(&raw1);
    let mut reasoning1 = String::new();
    let mut content1 = String::new();
    for frame in &frames1 {
        if let Some(delta) = frame
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("delta"))
        {
            if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                reasoning1.push_str(r);
            }
            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                content1.push_str(c);
            }
        }
    }
    assert!(
        content1.contains(
            "sid=nested-sess-1 turn=1 sys_append=You are a helpful assistant. has_sys_tag=false"
        ),
        "expected native systemPrompt.append from nested agentCapabilities._meta, got: {content1}"
    );
    assert!(
        reasoning1.contains("Thought A for turn 1") && reasoning1.contains("Thought B for turn 1"),
        "missing streamed reasoning: {reasoning1}"
    );

    // Turn 2 (Zed-style): client prepends `reasoning1` + blank lines to assistant `content`.
    // Must reuse `nested-sess-1` (`turn=2`) instead of spawning a fresh session!
    let zed_assistant_1 = format!("{reasoning1}\n\n\n{content1}");
    let turn2_body = json!({
        "model": "mock-model",
        "stream": true,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": zed_assistant_1},
            {"role": "user", "content": "Second question"},
        ],
    });
    let (status2, raw2) = post_chat(&gw, "", &turn2_body).await;
    assert_eq!(status2, 200, "turn 2 failed: {raw2}");
    let mut reasoning2 = String::new();
    let mut content2 = String::new();
    for frame in &sse_data(&raw2) {
        if let Some(delta) = frame
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("delta"))
        {
            if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                reasoning2.push_str(r);
            }
            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                content2.push_str(c);
            }
        }
    }
    assert!(
        content2.contains("sid=nested-sess-1 turn=2"),
        "expected turn 2 to reuse nested-sess-1 despite prepended reasoning, got: {content2}"
    );

    // Oversized follow-up (> 190,000 bytes) must return HTTP 400 with `context_length_exceeded`
    // and leave the live session intact for a subsequent normal turn.
    let zed_assistant_2 = format!("{reasoning2}\n\n\n{content2}");
    let huge_msg = "x".repeat(acpbox_gateway::prompt::MAX_ACP_PROMPT_TEXT_BYTES + 1024);
    let oversized_delta_body = json!({
        "model": "mock-model",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": zed_assistant_1},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": zed_assistant_2},
            {"role": "user", "content": huge_msg},
        ],
    });
    let (status_big, raw_big) = post_chat(&gw, "", &oversized_delta_body).await;
    assert_eq!(
        status_big, 400,
        "expected 400 for oversized delta prompt: {raw_big}"
    );
    let err_big: Value = serde_json::from_str(&raw_big).expect("error json");
    assert_eq!(err_big["error"]["code"], json!("context_length_exceeded"));
    assert_eq!(err_big["error"]["type"], json!("invalid_request_error"));
    assert!(
        err_big["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("192,000")),
        "error message should explain AGY truncation limit: {raw_big}"
    );

    // Turn 3 (normal size): the live session must STILL be intact and continue at turn=3!
    let turn3_body = json!({
        "model": "mock-model",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": zed_assistant_1},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": zed_assistant_2},
            {"role": "user", "content": "Third question"},
        ],
    });
    let (status3, raw3) = post_chat(&gw, "", &turn3_body).await;
    assert_eq!(status3, 200, "turn 3 failed after 400 rejection: {raw3}");
    assert!(
        raw3.contains("sid=nested-sess-1 turn=3"),
        "expected turn 3 to still reuse nested-sess-1, got: {raw3}"
    );

    // Turn 4 (Zed profile switch Write -> Ask): different system prompt AND tools changed
    // (from 0 -> 1 tool, then back to 0 tools) must STILL reuse nested-sess-1!
    let parsed3: Value = serde_json::from_str(&raw3).expect("turn 3 json");
    let content3 = parsed3["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    let reasoning3 = parsed3["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap_or_default();
    let zed_assistant_3 = format!("{reasoning3}\n\n\n{content3}");
    let turn4_body = json!({
        "model": "mock-model",
        "tools": [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {}}
            }
        }],
        "messages": [
            {"role": "system", "content": "You are a helpful assistant (Write profile, Date: 2026-12-22)."},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": zed_assistant_1},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": zed_assistant_2},
            {"role": "user", "content": "Third question"},
            {"role": "assistant", "content": zed_assistant_3},
            {"role": "user", "content": "Fourth question with tools enabled"},
        ],
    });
    let (status4, raw4) = post_chat(&gw, "", &turn4_body).await;
    assert_eq!(
        status4, 200,
        "turn 4 (tools enabled + sys changed) failed: {raw4}"
    );
    let parsed4: Value = serde_json::from_str(&raw4).expect("turn 4 json");
    let content4 = parsed4["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    assert!(
        content4.contains("sid=nested-sess-1 turn=4") && content4.contains("has_sys_tag=true"),
        "expected turn 4 to reuse nested-sess-1 and emit MCP directive on 0->1 tool transition, got: {raw4}"
    );

    // Turn 5 (Write -> Ask: tools dropped back to 0 + shorter system prompt): still reuses nested-sess-1!
    let reasoning4 = parsed4["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap_or_default();
    let zed_assistant_4 = format!("{reasoning4}\n\n\n{content4}");
    let turn5_body = json!({
        "model": "mock-model",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant (Ask profile)."},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": zed_assistant_1},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": zed_assistant_2},
            {"role": "user", "content": "Third question"},
            {"role": "assistant", "content": zed_assistant_3},
            {"role": "user", "content": "Fourth question with tools enabled"},
            {"role": "assistant", "content": zed_assistant_4},
            {"role": "user", "content": "Fifth question in Ask mode"},
        ],
    });
    let (status5, raw5) = post_chat(&gw, "", &turn5_body).await;
    assert_eq!(
        status5, 200,
        "turn 5 (tools disabled + sys changed) failed: {raw5}"
    );
    let parsed5: Value = serde_json::from_str(&raw5).expect("turn 5 json");
    let content5 = parsed5["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    assert!(
        content5.contains("sid=nested-sess-1 turn=5") && content5.contains("has_sys_tag=true"),
        "expected turn 5 to reuse nested-sess-1 and emit tool-none directive on 1->0 tool transition, got: {raw5}"
    );

    // Oversized fresh-session replay (mismatched history > 190,000 bytes) must also return 400
    // with an error explaining that history replay would be truncated.
    let huge_history = "h".repeat(acpbox_gateway::prompt::MAX_ACP_PROMPT_TEXT_BYTES + 1024);
    let oversized_replay_body = json!({
        "model": "mock-model",
        "messages": [
            {"role": "user", "content": huge_history},
            {"role": "assistant", "content": "old reply"},
            {"role": "user", "content": "latest question"},
        ],
    });
    let (status_replay, raw_replay) = post_chat(&gw, "", &oversized_replay_body).await;
    assert_eq!(
        status_replay, 400,
        "expected 400 for oversized fresh replay: {raw_replay}"
    );
    let err_replay: Value = serde_json::from_str(&raw_replay).expect("replay error json");
    assert_eq!(
        err_replay["error"]["code"],
        json!("context_length_exceeded")
    );
    assert!(
        err_replay["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("replayed into a fresh session")),
        "expected replay explanation in error message: {raw_replay}"
    );

    gw.sessions.shutdown_all().await;
    std::fs::remove_dir_all(&root).ok();
}

const MOCK_TOOL_TURN_USAGE_AGENT_PY: &str = r#"
import json
import os
import sys
import threading
import urllib.request

send_lock = threading.Lock()
sessions = {}
session_counter = 0
mcp_url = os.environ.get("ACPBOX_MCP_URL", "")
mcp_session_id = None

def send(obj):
    with send_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def mcp_post(payload):
    global mcp_session_id
    headers = {"Content-Type": "application/json"}
    if mcp_session_id:
        headers["mcp-session-id"] = mcp_session_id
    req = urllib.request.Request(
        mcp_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        sid_hdr = resp.headers.get("mcp-session-id")
        if sid_hdr:
            mcp_session_id = sid_hdr
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

def handle_prompt(rid, sid, text):
    # Initial zero usage_update emitted at prompt start (matches real agy acp)
    send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": sid,
            "update": {"sessionUpdate": "usage_update", "used": 0, "size": 1048576},
        },
    })

    if "NO_USAGE_TOOL" in text:
        # Tool call with no non-zero usage emitted yet: gateway must not send a 0-token usage chunk.
        mcp_post({
            "jsonrpc": "2.0",
            "id": 901,
            "method": "tools/call",
            "params": {"name": "get_magic", "arguments": {}},
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "done"},
                },
            },
        })
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
        return

    # Step 1 (internal step) + Step 2 (MCP tool call) with cumulative _meta.antigravity.turnUsage
    send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": sid,
            "update": {
                "sessionUpdate": "usage_update",
                "used": 12564,
                "size": 1048576,
                "_meta": {
                    "antigravity": {
                        "turnUsage": {
                            "inputTokens": 12313,
                            "outputTokens": 251,
                            "cachedReadTokens": 0,
                            "cachedWriteTokens": 0,
                            "totalTokens": 12564,
                        }
                    }
                },
            },
        },
    })
    send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": sid,
            "update": {
                "sessionUpdate": "usage_update",
                "used": 12700,
                "size": 1048576,
                "_meta": {
                    "antigravity": {
                        "turnUsage": {
                            "inputTokens": 14833,
                            "outputTokens": 321,
                            "cachedReadTokens": 10110,
                            "cachedWriteTokens": 0,
                            "totalTokens": 25264,
                        }
                    }
                },
            },
        },
    })
    res = mcp_post({
        "jsonrpc": "2.0",
        "id": 902,
        "method": "tools/call",
        "params": {"name": "get_magic", "arguments": {}},
    })
    val = res.get("result", {}).get("content", [{}])[0].get("text", "")

    # Step 3 (final answer) with cumulative turnUsage + matching prompt result usage
    send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": sid,
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": f"magic={val}"},
            },
        },
    })
    send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": sid,
            "update": {
                "sessionUpdate": "usage_update",
                "used": 12755,
                "size": 1048576,
                "_meta": {
                    "antigravity": {
                        "turnUsage": {
                            "inputTokens": 16976,
                            "outputTokens": 352,
                            "cachedReadTokens": 20691,
                            "cachedWriteTokens": 0,
                            "totalTokens": 38019,
                        }
                    }
                },
            },
        },
    })
    send({
        "jsonrpc": "2.0",
        "id": rid,
        "result": {
            "stopReason": "end_turn",
            "usage": {
                "inputTokens": 16976,
                "outputTokens": 352,
                "cachedReadTokens": 20691,
                "cachedWriteTokens": 0,
                "totalTokens": 38019,
            },
        },
    })

def handle(msg):
    global session_counter
    method = msg.get("method")
    rid = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        if mcp_url:
            mcp_post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "mcpCapabilities": {"http": True},
                    "sessionCapabilities": {"close": {}},
                },
            },
        })
        return

    if method == "session/new":
        session_counter += 1
        sid = f"tool-usage-sess-{session_counter}"
        sessions[sid] = True
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "sessionId": sid,
                "models": {"availableModels": [{"modelId": "mock-model"}]},
            },
        })
        return

    if method == "session/prompt":
        sid = params.get("sessionId")
        blocks = params.get("prompt") or []
        text = "\n".join(b.get("text", "") for b in blocks if isinstance(b, dict))
        threading.Thread(target=handle_prompt, args=(rid, sid, text), daemon=True).start()
        return

    if method == "session/close":
        sessions.pop(params.get("sessionId"), None)
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
        return

    send({"jsonrpc": "2.0", "id": rid, "result": {}})

for raw_line in sys.stdin:
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    try:
        msg = json.loads(raw_line)
    except Exception:
        continue
    handle(msg)
"#;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_tool_turn_usage_and_cache_tokens_never_zero_out_context_window() {
    let root = std::env::temp_dir().join(format!(
        "acpbox-e2e-tool-usage-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let home = root.join("home");
    std::fs::create_dir_all(&home).expect("create shared home dir");

    let gw = start_gateway(&home, MOCK_TOOL_TURN_USAGE_AGENT_PY, |_| {}).await;
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "get_magic",
            "description": "Return a magic number",
            "parameters": {"type": "object", "properties": {}}
        }
    }]);

    // 1. Streaming /v1/chat/completions tool-call step must carry non-zero per-step prompt_tokens
    //    and cached_tokens from _meta.antigravity.turnUsage (not 0 and not cumulative 25264).
    let req1 = json!({
        "model": "mock-model",
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": [{"role": "user", "content": "call get_magic"}],
        "tools": tools,
    });
    let (status1, raw1) = post_chat(&gw, "tool-usage-chat", &req1).await;
    assert_eq!(status1, 200, "chat step 1 failed: {raw1}");
    let usage1 = extract_usage_chat(&raw1)
        .unwrap_or_else(|| panic!("missing usage chunk on tool-call step: {raw1}"));
    assert_eq!(
        usage1["prompt_tokens"],
        json!(12_630),
        "step 1 usage: {raw1}"
    );
    assert_eq!(
        usage1["completion_tokens"],
        json!(70),
        "step 1 usage: {raw1}"
    );
    assert_eq!(
        usage1["total_tokens"],
        json!(12_700),
        "step 1 usage: {raw1}"
    );
    assert_eq!(
        usage1["prompt_tokens_details"]["cached_tokens"],
        json!(10_110),
        "step 1 cached_tokens: {raw1}"
    );

    // Extract tool_call_id from SSE stream and send the tool result.
    let call_id = raw1
        .lines()
        .filter_map(|l| l.trim().strip_prefix("data:"))
        .filter_map(|p| serde_json::from_str::<Value>(p.trim()).ok())
        .find_map(|v| {
            v["choices"][0]["delta"]["tool_calls"][0]["id"]
                .as_str()
                .map(str::to_string)
        })
        .unwrap_or_else(|| panic!("missing tool_call id in SSE: {raw1}"));

    let req2 = json!({
        "model": "mock-model",
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": [
            {"role": "user", "content": "call get_magic"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "get_magic", "arguments": "{}"}
                }]
            },
            {"role": "tool", "tool_call_id": call_id, "content": "42"}
        ],
        "tools": tools,
    });
    let (status2, raw2) = post_chat(&gw, "tool-usage-chat", &req2).await;
    assert_eq!(status2, 200, "chat step 2 failed: {raw2}");
    let usage2 = extract_usage_chat(&raw2)
        .unwrap_or_else(|| panic!("missing usage chunk on final step: {raw2}"));
    assert_eq!(
        usage2["prompt_tokens"],
        json!(12_724),
        "step 2 usage: {raw2}"
    );
    assert_eq!(
        usage2["completion_tokens"],
        json!(31),
        "step 2 usage: {raw2}"
    );
    assert_eq!(
        usage2["total_tokens"],
        json!(12_755),
        "step 2 usage: {raw2}"
    );
    assert_eq!(
        usage2["prompt_tokens_details"]["cached_tokens"],
        json!(10_581),
        "step 2 cached_tokens: {raw2}"
    );

    // 2. Streaming /v1/responses pre-flight tool-call step (no text before tool call) completes
    //    immediately with response.tool_call + response.completed carrying per-step input_tokens
    //    and input_tokens_details.cached_tokens.
    let resp_tools = json!([{
        "type": "function",
        "name": "get_magic",
        "description": "Return a magic number",
        "parameters": {"type": "object", "properties": {}}
    }]);
    let resp_req1 = json!({
        "model": "mock-model",
        "stream": true,
        "input": "call get_magic via responses",
        "tools": resp_tools,
    });
    let (rstatus1, rraw1) = post_responses(&gw, "tool-usage-resp", &resp_req1).await;
    assert_eq!(rstatus1, 200, "responses step 1 failed: {rraw1}");
    let rusage1 = extract_usage_responses(&rraw1)
        .unwrap_or_else(|| panic!("missing usage in streaming responses tool step: {rraw1}"));
    assert_eq!(
        rusage1["input_tokens"],
        json!(12_630),
        "resp step 1: {rraw1}"
    );
    assert_eq!(rusage1["output_tokens"], json!(70), "resp step 1: {rraw1}");
    assert_eq!(
        rusage1["input_tokens_details"]["cached_tokens"],
        json!(10_110),
        "resp step 1 cached_tokens: {rraw1}"
    );

    // Complete the suspended /v1/responses tool call so the worker slot is released cleanly.
    let resp_call_id = rraw1
        .lines()
        .filter_map(|l| l.trim().strip_prefix("data:"))
        .filter_map(|p| serde_json::from_str::<Value>(p.trim()).ok())
        .find_map(|v| {
            (v.get("type").and_then(Value::as_str) == Some("response.tool_call"))
                .then(|| v.get("call_id").and_then(Value::as_str).map(str::to_string))
                .flatten()
        })
        .unwrap_or_else(|| panic!("missing response.tool_call call_id: {rraw1}"));
    let resp_req2 = json!({
        "model": "mock-model",
        "stream": true,
        "input": [
            {"type": "function_call_output", "call_id": resp_call_id, "output": "42"}
        ],
        "tools": resp_tools,
    });
    let (rstatus2, rraw2) = post_responses(&gw, "tool-usage-resp", &resp_req2).await;
    assert_eq!(rstatus2, 200, "responses step 2 failed: {rraw2}");
    let rusage2 = extract_usage_responses(&rraw2)
        .unwrap_or_else(|| panic!("missing usage in streaming responses final step: {rraw2}"));
    assert_eq!(
        rusage2["input_tokens"],
        json!(12_724),
        "resp step 2: {rraw2}"
    );
    assert_eq!(rusage2["output_tokens"], json!(31), "resp step 2: {rraw2}");
    assert_eq!(
        rusage2["input_tokens_details"]["cached_tokens"],
        json!(10_581),
        "resp step 2 cached_tokens: {rraw2}"
    );

    // 3. When no non-zero usage has been reported yet (only {used: 0, size: 1048576}), streaming
    //    SSE omits the usage chunk instead of sending prompt_tokens: 0 (which would reset Zed's meter).
    let no_usage_req = json!({
        "model": "mock-model",
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": [{"role": "user", "content": "NO_USAGE_TOOL"}],
        "tools": tools,
    });
    let (status_zero, raw_zero) = post_chat(&gw, "tool-usage-zero", &no_usage_req).await;
    assert_eq!(status_zero, 200, "zero-usage step failed: {raw_zero}");
    assert!(
        extract_usage_chat(&raw_zero).is_none(),
        "expected no all-zero usage chunk in SSE stream: {raw_zero}"
    );

    gw.sessions.shutdown_all().await;
    std::fs::remove_dir_all(&root).ok();
}
