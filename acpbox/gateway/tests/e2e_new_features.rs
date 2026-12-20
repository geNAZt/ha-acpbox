//! End-to-end tests for the newer gateway features: Antigravity native system
//! prompt append, thought-level config options, turn usage, reasoning chunks,
//! live `/v1/responses` streaming + CRUD, and `/v1/files` CRUD with `file_id`
//! forwarding. Reuses the lightweight TCP + Python-mock pattern from
//! `e2e_features.rs`.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use acpbox_gateway::app::{build_router, loopback_mcp_base_url};
use acpbox_gateway::config::{AcpConfig, Config, GatewayConfig};
use acpbox_gateway::session::SessionManager;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const MOCK_AGENT_PY: &str = r#"
import json
import sys

send_lock = __import__("threading").Lock()
sessions = {}
counters = {"sess": 0, "fork": 0}

def send(obj):
    with send_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def update(sid, kind, text):
    send({"jsonrpc": "2.0", "method": "session/update", "params": {
        "sessionId": sid,
        "update": {"sessionUpdate": kind, "content": {"type": "text", "text": text}},
    }})

def handle(req):
    method = req.get("method")
    params = req.get("params") or {}
    rid = req.get("id")

    if method == "initialize":
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": 1,
            "agentCapabilities": {
                "mcpCapabilities": {"http": True},
                "promptCapabilities": {"image": True, "audio": True, "embeddedContext": True},
                "sessionCapabilities": {"fork": {}, "close": {}},
            },
            "_meta": {"antigravity": {"systemPrompt": {"append": True}, "turnUsage": True}},
        }})
        return

    if method == "session/new":
        counters["sess"] += 1
        sid = f"nf-sess-{counters['sess']}"
        append = (((params.get("_meta") or {}).get("antigravity") or {}).get("systemPrompt") or {}).get("append", "")
        sessions[sid] = {"sys": append or "", "config": {}, "forked": False}
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "sessionId": sid,
            "models": {"availableModels": [{"modelId": "mock-model"}], "currentModelId": "mock-model"},
            "modes": {"availableModes": [{"id": "default"}], "currentModeId": "default"},
            "configOptions": [{"id": "thought_level", "category": "thought_level",
                               "options": [{"value": v} for v in ("low", "medium", "high", "xhigh")]}],
        }})
        return

    if method == "session/set_config_option":
        sess = sessions.get(params.get("sessionId"))
        if sess:
            sess["config"][params.get("configId")] = params.get("value")
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
        return

    if method == "session/fork":
        counters["fork"] += 1
        sid = f"fork-{counters['fork']}"
        parent = sessions.get(params.get("sessionId")) or {}
        sessions[sid] = {"sys": parent.get("sys", ""), "config": dict(parent.get("config") or {}), "forked": True}
        send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": sid}})
        return

    if method == "session/prompt":
        sid = params.get("sessionId")
        sess = sessions.get(sid)
        if not sess:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "unknown session"}})
            return
        res_uri = ""
        for block in params.get("prompt") or []:
            if block.get("type") == "resource":
                res_uri = (block.get("resource") or {}).get("uri", "")
                break
        lvl = sess["config"].get("thought_level", "none")
        echo = f"sys={sess['sys']};lvl={lvl};fork={'true' if sess['forked'] else 'false'};res={res_uri};STOP_HERE tail"
        update(sid, "agent_thought_chunk", "plan")
        update(sid, "agent_message_chunk", "part1 ")
        update(sid, "agent_message_chunk", echo)
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "stopReason": "end_turn",
            "_meta": {"antigravity": {"turnUsage": {"inputTokens": 11, "outputTokens": 7, "totalTokens": 18}}},
        }})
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

struct TestGateway {
    addr: SocketAddr,
    sessions: Arc<SessionManager>,
    _script_dir: PathBuf,
}

async fn start_gateway(
    home: &Path,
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

async fn post_json(gw: &TestGateway, path: &str, session_key: &str, body: &Value) -> (u16, String) {
    let payload = serde_json::to_string(body).expect("serialize");
    raw_req(gw, "POST", path, session_key, "application/json", &payload).await
}

async fn post_chat(gw: &TestGateway, session_key: &str, body: &Value) -> (u16, String) {
    post_json(gw, "/v1/chat/completions", session_key, body).await
}

fn decode_chunked(mut input: &str) -> String {
    let mut out = String::new();
    while let Some((len_hex, rest)) = input.split_once("\r\n") {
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

fn sse_data(raw: &str) -> Vec<Value> {
    raw.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect()
}

fn new_test_root(tag: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "acpbox-e2e-nf-{tag}-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let home = root.join("home");
    std::fs::create_dir_all(&home).expect("create shared home dir");
    root
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_chat_reasoning_sys_prompt_stop_and_turn_usage() {
    let root = new_test_root("chat");
    let gw = start_gateway(&root.join("home"), MOCK_AGENT_PY, |_| {}).await;

    let body = json!({
        "model": "default",
        "stream": false,
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "go"}
        ],
        "reasoning_effort": "LOW",
        "response_format": {"type": "json_object"},
        "stop": "STOP_HERE",
    });
    let (status, raw) = post_chat(&gw, "nf-test-1", &body).await;
    assert_eq!(status, 200, "chat completions failed: {raw}");
    let val: Value = serde_json::from_str(&raw).expect("json response");
    let msg = &val["choices"][0]["message"];
    assert_eq!(
        msg["reasoning_content"], "plan",
        "expected thought chunk as reasoning: {raw}"
    );
    let content = msg["content"].as_str().unwrap_or("");
    assert!(
        content.contains("sys=Be terse."),
        "system prompt not forwarded natively: {content}"
    );
    assert!(
        content.contains("valid JSON object"),
        "response_format directive missing: {content}"
    );
    assert!(
        content.contains("lvl=low"),
        "thought level not applied: {content}"
    );
    assert!(
        content.contains("fork=false"),
        "session should not be forked: {content}"
    );
    assert!(
        !content.contains("STOP_HERE"),
        "content not truncated at stop sequence: {content}"
    );
    assert_eq!(
        val["usage"]["prompt_tokens"], 11,
        "turn usage not propagated: {raw}"
    );

    gw.sessions.shutdown_all().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_responses_live_stream_and_crud() {
    let root = new_test_root("resp");
    let gw = start_gateway(&root.join("home"), MOCK_AGENT_PY, |_| {}).await;

    let body = json!({
        "model": "default",
        "stream": true,
        "input": "stream me",
        "reasoning": {"effort": "high"},
    });
    let (status, raw) = post_json(&gw, "/v1/responses", "nf-test-2", &body).await;
    assert_eq!(status, 200, "streaming responses failed: {raw}");
    let events = sse_data(&raw);
    let created = events
        .iter()
        .find(|e| e["type"] == "response.created")
        .expect("response.created event");
    let rid = created["response"]["id"]
        .as_str()
        .expect("response id")
        .to_string();
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "response.reasoning_summary_text.delta"),
        "no reasoning delta streamed: {raw}"
    );
    let text_deltas = events
        .iter()
        .filter(|e| e["type"] == "response.output_text.delta")
        .count();
    assert!(
        text_deltas >= 2,
        "expected >=2 output_text.delta, got {text_deltas}: {raw}"
    );
    assert!(
        events.iter().any(|e| e["type"] == "response.completed"),
        "no response.completed event: {raw}"
    );

    let (status, _) = raw_req(
        &gw,
        "GET",
        &format!("/v1/responses/{rid}"),
        "nf-test-2",
        "",
        "",
    )
    .await;
    assert_eq!(status, 200, "GET stored response failed");
    let (status, _) = raw_req(
        &gw,
        "DELETE",
        &format!("/v1/responses/{rid}"),
        "nf-test-2",
        "",
        "",
    )
    .await;
    assert_eq!(status, 200, "DELETE response failed");
    let (status, _) = raw_req(
        &gw,
        "GET",
        &format!("/v1/responses/{rid}"),
        "nf-test-2",
        "",
        "",
    )
    .await;
    assert_eq!(status, 404, "GET after delete should 404");

    gw.sessions.shutdown_all().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_files_crud_and_file_id_forwarding() {
    let root = new_test_root("files");
    let gw = start_gateway(&root.join("home"), MOCK_AGENT_PY, |_| {}).await;

    let boundary = "acpbox-e2e-boundary";
    let multipart = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"label.pdf\"\r\nContent-Type: application/pdf\r\n\r\n%PDF-1.4\n\r\n--{boundary}--\r\n"
    );
    let (status, raw) = raw_req(
        &gw,
        "POST",
        "/v1/files",
        "nf-test-3",
        &format!("multipart/form-data; boundary={boundary}"),
        &multipart,
    )
    .await;
    assert_eq!(status, 200, "file upload failed: {raw}");
    let up: Value = serde_json::from_str(&raw).expect("upload json");
    let fid = up["id"].as_str().expect("file id").to_string();

    let (status, raw) = raw_req(&gw, "GET", "/v1/files", "nf-test-3", "", "").await;
    assert_eq!(status, 200, "list files failed: {raw}");
    let list: Value = serde_json::from_str(&raw).expect("list json");
    assert!(
        list["data"]
            .as_array()
            .is_some_and(|a| a.iter().any(|f| f["id"] == fid)),
        "uploaded file missing from list: {raw}"
    );

    let (status, _) = raw_req(
        &gw,
        "GET",
        &format!("/v1/files/{fid}/content"),
        "nf-test-3",
        "",
        "",
    )
    .await;
    assert_eq!(status, 200, "file content fetch failed");

    let body = json!({
        "model": "default",
        "stream": false,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "file", "file": {"file_id": fid, "filename": "label.pdf"}},
                {"type": "text", "text": "Read this PDF"}
            ]
        }]
    });
    let (status, raw) = post_chat(&gw, "nf-test-3", &body).await;
    assert_eq!(status, 200, "chat with file_id failed: {raw}");
    assert!(
        raw.contains("res=file:///label.pdf"),
        "file_id not forwarded as resource: {raw}"
    );

    let (status, _) = raw_req(
        &gw,
        "DELETE",
        &format!("/v1/files/{fid}"),
        "nf-test-3",
        "",
        "",
    )
    .await;
    assert_eq!(status, 200, "delete file failed");

    gw.sessions.shutdown_all().await;
    std::fs::remove_dir_all(&root).ok();
}
