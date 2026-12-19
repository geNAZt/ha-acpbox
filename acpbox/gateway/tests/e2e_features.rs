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
