//! End-to-end integration tests for archived-session restore across worker
//! deletion (resume / load fallback without replay leakage).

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

const MOCK_ACP_AGENT_PY: &str = r#"
import json
import sys
import os
import threading

send_lock = threading.Lock()
sessions = {}
session_counter = 0

def send(obj):
    with send_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def conv_dir():
    base = os.path.join(os.environ["HOME"], ".gemini", "antigravity-cli", "conversations")
    os.makedirs(base, exist_ok=True)
    return base

def db_path(sid):
    return os.path.join(conv_dir(), f"{sid}.db")

def persist(sid, sess):
    try:
        with open(db_path(sid), "w") as f:
            json.dump({"turn": sess["turn"], "history": sess["history"], "model": sess["model"]}, f)
    except Exception:
        pass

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
        no_resume = os.environ.get("MOCK_NO_RESUME") == "1"
        caps = {"close": {}, "load": {}}
        if not no_resume:
            caps["resume"] = {}
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "mcpCapabilities": {"http": True},
                    "sessionCapabilities": caps,
                    "loadSession": True,
                },
            },
        })
        return

    if method == "session/new":
        session_counter += 1
        sid = f"acp-sess-{session_counter}"
        sessions[sid] = {"turn": 0, "history": [], "model": "mock-model"}
        persist(sid, sessions[sid])
        send({"jsonrpc": "2.0", "id": rid, "result": result_for(sid)})
        return

    if method == "session/prompt":
        sid = params.get("sessionId")
        sess = sessions.get(sid)
        if not sess:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "unknown session"}})
            return
        prompt_blocks = params.get("prompt") or []
        parts = []
        for b in prompt_blocks:
            if isinstance(b, dict) and b.get("type") == "text":
                parts.append(str(b.get("text", "")))
        text = " ".join(p for p in parts if p)
        sess["turn"] += 1
        if text:
            sess["history"].append(text)
        persist(sid, sess)
        mode = sess.get("restored_via", "new")
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"sid={sid} turn={sess['turn']} hist={len(sess['history'])} mode={mode}"},
                },
            },
        })
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
        return

    if method == "session/close":
        sid = params.get("sessionId")
        sess = sessions.pop(sid, None)
        if sess is not None:
            persist(sid, sess)
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
        return

    if method in ("session/resume", "session/load"):
        sid = params.get("sessionId")
        is_load = method == "session/load"
        try:
            with open(db_path(sid)) as f:
                meta = json.load(f)
        except Exception:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "archived session missing"}})
            return
        restored = {
            "turn": int(meta.get("turn", 0)),
            "history": list(meta.get("history", [])),
            "model": str(meta.get("model", "mock-model")),
            "restored_via": "load" if is_load else "resume",
        }
        sessions[sid] = restored
        if is_load:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "REPLAY_SHOULD_NOT_LEAK"},
                    },
                },
            })
        send({"jsonrpc": "2.0", "id": rid, "result": result_for(sid)})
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

async fn start_gateway(home: &PathBuf, mock_no_resume: bool) -> TestGateway {
    let script_dir = home.join(format!("../scripts-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&script_dir).expect("create script dir");
    let script_path = script_dir.join("mock_acp.py");
    std::fs::write(&script_path, MOCK_ACP_AGENT_PY).expect("write mock agent");

    let workspace = script_dir.join("workspace");
    std::fs::create_dir_all(&workspace).expect("create workspace");

    let mut acp_env = HashMap::new();
    acp_env.insert("HOME".into(), home.to_string_lossy().into_owned());
    if mock_no_resume {
        acp_env.insert("MOCK_NO_RESUME".into(), "1".into());
    }

    let config = Config {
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

async fn post_chat(gw: &TestGateway, session_key: &str, body: &Value) -> (u16, String) {
    let payload = serde_json::to_string(body).expect("serialize");
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\nX-Session-Id: {}\r\n\r\n{}",
        gw.addr,
        payload.len(),
        session_key,
        payload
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

async fn run_restore_flow(mock_no_resume: bool) -> (String, PathBuf) {
    // Shared temp root for the test; HOME lives underneath it so cleanup removes everything.
    let root = std::env::temp_dir().join(format!(
        "acpbox-e2e-session-restore-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let home = root.join("home");
    std::fs::create_dir_all(&home).expect("create shared home dir");

    // --- Gateway #1 (fresh) ---
    let gw1 = start_gateway(&home, false).await;

    let turn1_body = json!({
        "model": "gemini-4-carbon-medium",
        "messages": [{"role": "user", "content": "Hello alpha"}],
    });
    let (status1, raw1) = post_chat(&gw1, "restore-resume-1", &turn1_body).await;
    assert_eq!(status1, 200, "turn 1 failed: {raw1}");
    assert!(
        raw1.contains("sid=acp-sess-1 turn=1 hist=1 mode=new"),
        "unexpected turn 1 body: {raw1}"
    );

    // Extract the assistant reply text from turn 1 for reuse in Turn 2 messages.
    let parsed1: Value = serde_json::from_str(&raw1).expect("parse turn 1 response");
    let turn1_reply = parsed1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(
        !turn1_reply.is_empty(),
        "turn 1 produced empty reply: {raw1}"
    );

    gw1.sessions.shutdown_all().await;

    // Delete all worker homes; only `.acpbox-sessions/` should remain on disk.
    let workers_dir = home.join(".acpbox-workers");
    if workers_dir.exists() {
        std::fs::remove_dir_all(&workers_dir).expect("delete worker dirs");
    }
    assert!(
        home.join(".acpbox-sessions").exists(),
        "archive store missing"
    );

    // --- Gateway #2 (fresh SessionManager + fresh worker), same HOME ---
    let gw2 = start_gateway(&home, mock_no_resume).await;

    let turn2_body = json!({
        "model": "gemini-4-carbon-medium",
        "messages": [
            {"role": "user", "content": "Hello alpha"},
            {"role": "assistant", "content": turn1_reply},
            {"role": "user", "content": "Followup beta"},
        ],
    });
    let (status2, raw2) = post_chat(&gw2, "restore-resume-1", &turn2_body).await;
    assert_eq!(status2, 200, "turn 2 failed: {raw2}");

    // Clean shutdown of Gateway #2 and then remove the whole temp root.
    gw2.sessions.shutdown_all().await;
    std::fs::remove_dir_all(&root).ok();

    (raw2, home)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restores_archived_session_across_worker_deletion_via_session_resume() {
    let (raw2, _home) = run_restore_flow(false).await;
    assert!(
        raw2.contains("sid=acp-sess-1 turn=2 hist=2 mode=resume"),
        "expected resume restore in turn 2 body: {raw2}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restores_archived_session_via_session_load_without_leaking_replay() {
    let (raw2, _home) = run_restore_flow(true).await;
    assert!(
        raw2.contains("sid=acp-sess-1 turn=2 hist=2 mode=load"),
        "expected load restore in turn 2 body: {raw2}"
    );
    assert!(
        !raw2.contains("REPLAY_SHOULD_NOT_LEAK"),
        "load replay leaked into turn 2 response: {raw2}"
    );
}
