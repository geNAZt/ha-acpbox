//! End-to-end integration tests for the ACP <-> OpenAI translation proxy and
//! its temporary session-bound MCP tool proxy.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use acpbox_gateway::app::{build_router, loopback_mcp_base_url};
use acpbox_gateway::config::{AcpConfig, Config, GatewayConfig};
use acpbox_gateway::session::SessionManager;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const MOCK_ACP_AGENT_PY: &str = r#"
import json
import sys
import threading
import os
import subprocess
import time
import urllib.request
import urllib.error

send_lock = threading.Lock()
sessions = {}
session_counter = 0
perm_req_counter = 10000
set_model_calls = []
closed_sessions = []
cancelled_sessions = []

def send(obj):
    with send_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

def mcp_post(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8").strip()
            return resp.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8").strip()
        return e.code, (json.loads(raw) if raw else None)

pending_perms = {}
perm_cond = threading.Condition()

def request_permission(sid):
    global perm_req_counter
    with send_lock:
        perm_req_counter += 1
        pid = perm_req_counter
    send({
        "jsonrpc": "2.0",
        "id": pid,
        "method": "session/request_permission",
        "params": {
            "sessionId": sid,
            "options": [
                {"optionId": "reject_once", "kind": "reject_once", "name": "Reject"},
                {"optionId": "allow_once_opt", "kind": "allow_once", "name": "Allow once"},
            ]
        }
    })
    with perm_cond:
        perm_cond.wait_for(lambda: pid in pending_perms, timeout=10)
        return pending_perms.pop(pid, None)

def handle_session_new(req_id, params):
    global session_counter
    session_counter += 1
    sid = f"acp-sess-{session_counter}"
    mcp_url = None
    discovered_tools = []

    # Antigravity reads static MCP servers from `$HOME/.gemini/config/mcp_config.json`.
    cfg_path = os.path.join(os.environ.get("HOME", ""), ".gemini", "config", "mcp_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        entry = (cfg.get("mcpServers") or {}).get("client_tools") or {}
        mcp_url = entry.get("url") or entry.get("serverUrl")

    if mcp_url:
        # Mirror Antigravity's exact MCP discovery + handshake sequence
        status, disc = mcp_post(mcp_url, {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {}})
        assert disc and "error" in disc and disc["error"]["code"] == -32601, f"unexpected discover: {disc}"
        status, init_res = mcp_post(mcp_url, {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": {"protocolVersion": "2025-11-25", "clientInfo": {"name": "mock-agy", "version": "1.0"}}
        })
        assert status == 200 and "result" in init_res
        status, _ = mcp_post(mcp_url, {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        assert status == 202
        status, tools_res = mcp_post(mcp_url, {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}})
        assert status == 200
        discovered_tools = tools_res["result"]["tools"]

    sessions[sid] = {
        "mcp_url": mcp_url,
        "tools": discovered_tools,
        "prompt_count": 0,
        "model": "gemini-4-carbon-medium",
    }

    send({
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "sessionId": sid,
            "models": {
                "availableModels": [
                    {"modelId": "gemini-4-carbon-medium", "name": "Gemini 4 Carbon"},
                    {"modelId": "claude-sonnet-5-5-high", "name": "Claude Sonnet 5.5"},
                ]
            },
            "modes": {"availableModes": [{"id": "default"}]},
        }
    })

def handle_prompt(req_id, params):
    sid = params["sessionId"]
    sess = sessions[sid]
    sess["prompt_count"] += 1
    prompt_num = sess["prompt_count"]
    mcp_url = sess["mcp_url"]
    prompt_text = "\n".join(b.get("text", "") for b in params.get("prompt", []))

    if "TRIGGER_QUOTA_ERROR" in prompt_text:
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "\n\u26a0 Your AI credits balance is too low to continue.\n"},
                }
            }
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        return

    if "CHAIN_TOOLS" in prompt_text and mcp_url:
        # Ask permission before calling MCP tool (just like real agy acp)
        perm = request_permission(sid)
        assert perm and perm.get("result", {}).get("outcome", {}).get("optionId") == "allow_once_opt", f"bad perm: {perm}"

        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Checking backend..."},
                }
            }
        })

        _, res1 = mcp_post(mcp_url, {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "list_directory", "arguments": {"path": "backend"}}
        })
        if sid in cancelled_sessions:
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}})
            return
        listing = res1["result"]["content"][0]["text"]

        _, res2 = mcp_post(mcp_url, {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "read_file", "arguments": {"path": f"backend/{listing.splitlines()[0]}"}}
        })
        if sid in cancelled_sessions:
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}})
            return
        file_content = res2["result"]["content"][0]["text"]

        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {"sessionUpdate": "usage_update", "used": 42, "size": 1000}
            }
        })
        for part in [f"Listed: {listing.strip()} | ", f"Content: {file_content.strip()}"]:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": part},
                    }
                }
            })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        return

    if "PARALLEL_TOOLS" in prompt_text and mcp_url:
        results = [None, None]
        def call_one(idx, fname):
            _, r = mcp_post(mcp_url, {
                "jsonrpc": "2.0",
                "id": 20 + idx,
                "method": "tools/call",
                "params": {"name": "read_file", "arguments": {"path": fname}}
            })
            results[idx] = r["result"]["content"][0]["text"]

        t1 = threading.Thread(target=call_one, args=(0, "a.rs"))
        t2 = threading.Thread(target=call_one, args=(1, "b.rs"))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"Parallel results: {results[0]} + {results[1]}"},
                }
            }
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        return

    if "SLOW_WAIT" in prompt_text:
        for _ in range(50):
            if sid in cancelled_sessions:
                send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}})
                return
            time.sleep(0.05)
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        return

    if "SINGLE_TOOL" in prompt_text and mcp_url:
        tool_names = [t["name"] for t in sess["tools"]]
        _, r = mcp_post(mcp_url, {
            "jsonrpc": "2.0",
            "id": 30,
            "method": "tools/call",
            "params": {"name": tool_names[0], "arguments": {"query": "status"}}
        })
        if sid in cancelled_sessions:
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}})
            return
        ans = r["result"]["content"][0]["text"]
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"Tool returned: {ans}"},
                }
            }
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        return

    # Plain echo reporting session id, prompt count, model, and whether conversation_history was injected
    has_hist = "<conversation_history>" in prompt_text
    reply = f"sid={sid} turn={prompt_num} model={sess['model']} hist={has_hist} closed={len(closed_sessions)} cancelled={len(cancelled_sessions)}"
    send({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": sid,
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": reply},
            }
        }
    })
    send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method is None and msg_id is not None:
        with perm_cond:
            pending_perms[msg_id] = msg
            perm_cond.notify_all()
        continue

    if method == "initialize":
        mcp_caps = {"http": True}
        send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "mcpCapabilities": mcp_caps,
                    "sessionCapabilities": {"close": {}},
                },
                "agentInfo": {"name": "mock-agy", "version": "1.0.0"},
            }
        })
    elif method == "session/new":
        threading.Thread(target=handle_session_new, args=(msg_id, params), daemon=True).start()
    elif method == "session/set_model":
        sid = params["sessionId"]
        if sid in sessions:
            sessions[sid]["model"] = params["modelId"]
        set_model_calls.append(params)
        send({"jsonrpc": "2.0", "id": msg_id, "result": {}})
    elif method == "session/prompt":
        threading.Thread(target=handle_prompt, args=(msg_id, params), daemon=True).start()
    elif method == "session/close":
        closed_sessions.append(params.get("sessionId"))
        send({"jsonrpc": "2.0", "id": msg_id, "result": {}})
    elif method == "session/cancel":
        cancelled_sessions.append(params.get("sessionId"))
    elif msg_id is not None:
        send({"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": "Not found"}})
"#;

struct TestHarness {
    addr: SocketAddr,
    sessions: Arc<SessionManager>,
    script_dir: PathBuf,
}

impl TestHarness {
    async fn start(session_ttl_secs: u64) -> Self {
        Self::start_with_options(session_ttl_secs, 1, 8, 1800).await
    }

    async fn start_with_options(
        session_ttl_secs: u64,
        workers: usize,
        max_workers: usize,
        mcp_timeout_secs: i64,
    ) -> Self {
        let dir = std::env::temp_dir().join(format!("acpbox-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        let script_path = dir.join("mock_acp.py");
        std::fs::write(&script_path, MOCK_ACP_AGENT_PY).expect("write mock_acp.py");
        let workspace = dir.join("workspace");
        let home_dir = dir.join("home");
        std::fs::create_dir_all(&home_dir).expect("create temp home dir");

        let mut acp_env = std::collections::HashMap::new();
        acp_env.insert("HOME".into(), home_dir.to_string_lossy().into_owned());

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
                workers,
                max_workers,
                threads: 1,
                session_ttl_secs,
                turn_timeout_secs: 15,
                mcp_timeout_secs,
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

        Self {
            addr,
            sessions,
            script_dir: dir,
        }
    }

    async fn request(&self, method: &str, path: &str, body: Option<&Value>) -> (u16, String) {
        let mut stream = TcpStream::connect(self.addr).await.expect("connect");
        let payload = body
            .map(|v| serde_json::to_string(v).expect("serialize"))
            .unwrap_or_default();
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{payload}",
            self.addr,
            payload.len()
        );
        stream.write_all(req.as_bytes()).await.expect("write req");
        stream.flush().await.expect("flush");

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.expect("read resp");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let (head, raw_body) = text.split_once("\r\n\r\n").expect("http split");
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
            decode_chunked(raw_body)
        } else {
            raw_body.to_string()
        };
        (status, decoded)
    }

    async fn post_json(&self, path: &str, body: Value) -> (u16, Value) {
        let (status, raw) = self.request("POST", path, Some(&body)).await;
        let parsed = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("invalid JSON ({status}): {e}: {raw}"));
        (status, parsed)
    }
}

impl Drop for TestHarness {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.script_dir);
    }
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

fn sample_tools() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "list_directory",
                "description": "List files in a directory",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }
        }
    ])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chained_mcp_tool_calls_suspend_and_resume_across_openai_turns() {
    let h = TestHarness::start(300).await;

    // 1. Initial turn triggers MCP discovery, permission approval, and first suspended tool call.
    let mut messages = vec![
        json!({"role": "system", "content": "You are a coding assistant."}),
        json!({"role": "user", "content": "CHAIN_TOOLS please"}),
    ];

    let (status, r1) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(r1["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        r1["choices"][0]["message"]["content"],
        "Checking backend..."
    );
    let tc1 = &r1["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc1["function"]["name"], "list_directory");
    assert_eq!(tc1["function"]["arguments"], "{\"path\":\"backend\"}");
    let call_id_1 = tc1["id"].as_str().unwrap().to_string();

    // While Session 1 is suspended mid-prompt waiting for tool result, concurrent /v1/models
    // and an independent Session 2 chat request must NOT block!
    let (m_status, models_raw) = h.request("GET", "/v1/models", None).await;
    assert_eq!(m_status, 200);
    let models_json: Value = serde_json::from_str(&models_raw).unwrap();
    let model_ids: Vec<String> = models_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["id"].as_str().map(String::from))
        .collect();
    assert!(
        model_ids.contains(&"claude-sonnet-5-5".to_string()),
        "expected stripped model 'claude-sonnet-5-5' in /v1/models, got: {:?}",
        model_ids
    );
    assert!(
        !model_ids.contains(&"claude-sonnet-5-5-high".to_string()),
        "tiered model 'claude-sonnet-5-5-high' should NOT appear in /v1/models, got: {:?}",
        model_ids
    );

    let (c2_status, c2) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": [{"role": "user", "content": "concurrent ping"}],
            }),
        )
        .await;
    assert_eq!(c2_status, 200);
    assert!(c2["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("turn=1"));

    // 2. Client returns first tool result -> unblocks list_directory -> agent calls read_file!
    messages.push(r1["choices"][0]["message"].clone());
    messages.push(json!({
        "role": "tool",
        "tool_call_id": call_id_1,
        "content": "api.rs\ndb.rs"
    }));

    let (status, r2) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(r2["choices"][0]["finish_reason"], "tool_calls");
    assert!(r2["choices"][0]["message"]["content"].is_null());
    let tc2 = &r2["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc2["function"]["name"], "read_file");
    assert_eq!(
        tc2["function"]["arguments"],
        "{\"path\":\"backend/api.rs\"}"
    );
    let call_id_2 = tc2["id"].as_str().unwrap().to_string();

    // 3. Client returns second tool result -> prompt finishes cleanly!
    messages.push(r2["choices"][0]["message"].clone());
    messages.push(json!({
        "role": "tool",
        "tool_call_id": call_id_2,
        "content": "fn router() {}"
    }));

    let (status, r3) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(r3["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        r3["choices"][0]["message"]["content"],
        "Listed: api.rs\ndb.rs | Content: fn router() {}"
    );
    assert_eq!(r3["usage"]["total_tokens"], 42);

    h.sessions.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streaming_sse_emits_live_deltas_tool_calls_and_usage() {
    let h = TestHarness::start(300).await;

    let mut messages = vec![json!({"role": "user", "content": "CHAIN_TOOLS stream"})];

    // Step 1 (stream: true) -> SSE with content chunk + tool_call chunk + finish_reason="tool_calls"
    let (status, sse1) = h
        .request(
            "POST",
            "/v1/chat/completions",
            Some(&json!({
                "model": "gemini-4-carbon-medium",
                "stream": true,
                "stream_options": {"include_usage": true},
                "messages": messages,
                "tools": sample_tools(),
            })),
        )
        .await;
    assert_eq!(status, 200);
    assert!(sse1.contains("data: [DONE]"), "missing DONE in: {sse1}");

    let events1 = parse_sse_json_frames(&sse1);
    let tc_chunk = events1
        .iter()
        .find(|e| e["choices"][0]["delta"].get("tool_calls").is_some())
        .expect("expected tool_calls SSE delta");
    let call_id_1 = tc_chunk["choices"][0]["delta"]["tool_calls"][0]["id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        tc_chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
        "list_directory"
    );
    assert!(events1
        .iter()
        .any(|e| e["choices"][0]["finish_reason"] == "tool_calls"));

    // Step 2 (stream: true) -> send tool result 1 -> receive tool_call 2 over SSE
    messages.push(json!({
        "role": "assistant",
        "content": "Checking backend...",
        "tool_calls": [{
            "id": call_id_1,
            "type": "function",
            "function": {"name": "list_directory", "arguments": "{\"path\":\"backend\"}"}
        }]
    }));
    messages.push(json!({
        "role": "tool",
        "tool_call_id": call_id_1,
        "content": "mod.rs"
    }));

    let (status, sse2) = h
        .request(
            "POST",
            "/v1/chat/completions",
            Some(&json!({
                "model": "gemini-4-carbon-medium",
                "stream": true,
                "messages": messages,
                "tools": sample_tools(),
            })),
        )
        .await;
    assert_eq!(status, 200);
    let events2 = parse_sse_json_frames(&sse2);
    let tc_chunk2 = events2
        .iter()
        .find(|e| e["choices"][0]["delta"].get("tool_calls").is_some())
        .expect("expected second tool_calls SSE delta");
    let call_id_2 = tc_chunk2["choices"][0]["delta"]["tool_calls"][0]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // Step 3 (stream: true) -> send tool result 2 -> live text deltas + usage + finish_reason="stop"
    messages.push(json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": call_id_2,
            "type": "function",
            "function": {"name": "read_file", "arguments": "{\"path\":\"backend/mod.rs\"}"}
        }]
    }));
    messages.push(json!({
        "role": "tool",
        "tool_call_id": call_id_2,
        "content": "pub mod api;"
    }));

    let (status, sse3) = h
        .request(
            "POST",
            "/v1/chat/completions",
            Some(&json!({
                "model": "gemini-4-carbon-medium",
                "stream": true,
                "stream_options": {"include_usage": true},
                "messages": messages,
                "tools": sample_tools(),
            })),
        )
        .await;
    assert_eq!(status, 200);
    let events3 = parse_sse_json_frames(&sse3);
    let assembled: String = events3
        .iter()
        .filter_map(|e| {
            e["choices"]
                .get(0)
                .and_then(|c| c["delta"].get("content"))
                .and_then(Value::as_str)
        })
        .collect();
    assert_eq!(assembled, "Listed: mod.rs | Content: pub mod api;");
    assert!(events3.iter().any(|e| e["choices"]
        .get(0)
        .is_some_and(|c| c["finish_reason"] == "stop")));
    assert!(events3.iter().any(|e| e["usage"]["total_tokens"] == 42));

    h.sessions.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parallel_mcp_tool_calls_coalesce_into_single_openai_turn() {
    let h = TestHarness::start(300).await;

    let mut messages = vec![json!({"role": "user", "content": "PARALLEL_TOOLS now"})];
    let (status, r1) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(r1["choices"][0]["finish_reason"], "tool_calls");
    let tcs = r1["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(
        tcs.len(),
        2,
        "expected both parallel calls coalesced: {tcs:?}"
    );

    messages.push(r1["choices"][0]["message"].clone());
    for tc in tcs {
        let args = tc["function"]["arguments"].as_str().unwrap();
        let val = if args.contains("a.rs") { "AAA" } else { "BBB" };
        messages.push(json!({
            "role": "tool",
            "tool_call_id": tc["id"],
            "content": val,
        }));
    }

    let (status, r2) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(r2["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        r2["choices"][0]["message"]["content"],
        "Parallel results: AAA + BBB"
    );

    h.sessions.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_turn_followup_reuses_live_acp_session_with_delta_prompt() {
    let h = TestHarness::start(300).await;

    let (_, r1) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": [{"role": "user", "content": "hello turn 1"}],
            }),
        )
        .await;
    let text1 = r1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(text1.contains("sid=acp-sess-1 turn=1"), "got: {text1}");
    assert!(text1.contains("hist=False"), "got: {text1}");

    // Turn 2 appends assistant reply + new user message (no explicit session header needed!)
    let (_, r2) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": [
                    {"role": "user", "content": "hello turn 1"},
                    {"role": "assistant", "content": text1},
                    {"role": "user", "content": "hello turn 2"}
                ],
            }),
        )
        .await;
    let text2 = r2["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(
        text2.contains("sid=acp-sess-1 turn=2 model=claude-sonnet-5-5-high hist=False"),
        "expected reuse of acp-sess-1 with delta prompt and switched model, got: {text2}"
    );

    h.sessions.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn responses_endpoint_supports_mcp_tools_and_previous_response_id() {
    let h = TestHarness::start(300).await;

    let (status, r1) = h
        .post_json(
            "/v1/responses",
            json!({
                "model": "gemini-4-carbon-medium",
                "input": "SINGLE_TOOL check",
                "tools": [{
                    "type": "function",
                    "name": "check_health",
                    "description": "Check health",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
                }]
            }),
        )
        .await;
    assert_eq!(status, 200);
    let resp_id = r1["id"].as_str().unwrap().to_string();
    let fc = r1["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "function_call")
        .expect("expected function_call item in /v1/responses output");
    assert_eq!(fc["name"], "check_health");
    let call_id = fc["call_id"].as_str().unwrap().to_string();

    let (status, r2) = h
        .post_json(
            "/v1/responses",
            json!({
                "model": "gemini-4-carbon-medium",
                "previous_response_id": resp_id,
                "input": [{
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": "ALL_GREEN"
                }],
                "tools": [{
                    "type": "function",
                    "name": "check_health",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
                }]
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(r2["output_text"], "Tool returned: ALL_GREEN");

    h.sessions.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn quota_exhaustion_returns_429_in_both_regular_and_streaming_modes() {
    let h = TestHarness::start(300).await;

    let (status1, err1) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": [{"role": "user", "content": "TRIGGER_QUOTA_ERROR"}],
            }),
        )
        .await;
    assert_eq!(status1, 429);
    assert_eq!(err1["error"]["code"], "quota_exceeded");

    let (status2, raw2) = h
        .request(
            "POST",
            "/v1/chat/completions",
            Some(&json!({
                "model": "gemini-4-carbon-medium",
                "stream": true,
                "messages": [{"role": "user", "content": "TRIGGER_QUOTA_ERROR"}],
            })),
        )
        .await;
    assert_eq!(status2, 429, "streaming mode must also return 429: {raw2}");

    h.sessions.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn temporary_mcp_session_stays_alive_during_tool_call_and_closes_when_ttl_zero() {
    let h = TestHarness::start(0).await;

    let mut messages = vec![json!({"role": "user", "content": "SINGLE_TOOL ephemeral"})];
    let (status, r1) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": messages,
                "tools": [{
                    "type": "function",
                    "function": {"name": "ping_tool", "parameters": {"type": "object"}}
                }]
            }),
        )
        .await;
    assert_eq!(status, 200);
    let tc = &r1["choices"][0]["message"]["tool_calls"][0];
    let call_id = tc["id"].as_str().unwrap();

    // Even with session_ttl_secs = 0, the temporary MCP session remains alive while suspended on tool_calls!
    messages.push(r1["choices"][0]["message"].clone());
    messages.push(json!({"role": "tool", "tool_call_id": call_id, "content": "PONG"}));

    let (status, r2) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": messages,
                "tools": [{
                    "type": "function",
                    "function": {"name": "ping_tool", "parameters": {"type": "object"}}
                }]
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(
        r2["choices"][0]["message"]["content"],
        "Tool returned: PONG"
    );

    // Wait briefly for async post-turn close task to send `session/close`
    tokio::time::sleep(Duration::from_millis(50)).await;

    let (_, r3) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": [{"role": "user", "content": "check closed count"}],
            }),
        )
        .await;
    let text3 = r3["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        text3.contains("closed=1"),
        "expected completed ephemeral session to be closed on ACP agent, got: {text3}"
    );

    h.sessions.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn client_disconnect_mid_turn_cancels_acp_prompt_and_closes_session() {
    let h = TestHarness::start(300).await;

    // Open a raw TCP stream, send a slow request, then drop the socket after 100ms.
    {
        let mut stream = TcpStream::connect(h.addr).await.expect("connect");
        let payload = serde_json::to_string(&json!({
            "model": "gemini-4-carbon-medium",
            "messages": [{"role": "user", "content": "SLOW_WAIT"}],
        }))
        .unwrap();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
            h.addr,
            payload.len()
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
        tokio::time::sleep(Duration::from_millis(120)).await;
    } // TCP socket dropped mid-flight!

    tokio::time::sleep(Duration::from_millis(150)).await;

    let (_, check) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": [{"role": "user", "content": "verify cancel"}],
            }),
        )
        .await;
    let text = check["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        text.contains("cancelled=1") && text.contains("closed=1"),
        "expected dropped client connection to cancel & close orphaned ACP session, got: {text}"
    );

    h.sessions.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn static_mcp_config_writes_timeout_and_preserves_existing_servers() {
    // 1. Default TestHarness writes 1800s (30 min) timeout to home/.gemini/config/mcp_config.json.
    let h = TestHarness::start(300).await;
    let cfg_path = h
        .script_dir
        .join("home/.acpbox-workers/worker-0/.gemini/config/mcp_config.json");
    let raw = std::fs::read_to_string(&cfg_path).expect("read generated mcp_config.json");
    let cfg: Value = serde_json::from_str(&raw).expect("parse mcp_config.json");
    let entry = &cfg["mcpServers"]["client_tools"];
    assert_eq!(
        entry["url"],
        json!(format!("http://{}/mcp/worker/0", h.addr))
    );
    assert_eq!(entry["timeoutSeconds"], json!(1800));
    h.sessions.shutdown_all().await;

    // 2. Custom negative timeout (-1 = disabled) preserves existing user MCP servers.
    let tmp = std::env::temp_dir().join(format!("acpbox-mcp-cfg-{}", uuid::Uuid::new_v4()));
    let cfg_dir = tmp.join(".gemini/config");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    std::fs::write(
        cfg_dir.join("mcp_config.json"),
        serde_json::to_string_pretty(&json!({
            "mcpServers": {
                "custom-server": {
                    "url": "https://example.com/mcp",
                    "timeoutSeconds": 600
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let out = acpbox_gateway::mcp::write_worker_mcp_config(
        0,
        1,
        &tmp,
        "client_tools",
        "http://127.0.0.1:8080/mcp/worker/0",
        -1,
    )
    .expect("write_worker_mcp_config");
    let merged: Value =
        serde_json::from_str(&std::fs::read_to_string(&out.config_path).unwrap()).unwrap();
    assert_eq!(
        merged["mcpServers"]["custom-server"]["url"],
        json!("https://example.com/mcp")
    );
    assert_eq!(
        merged["mcpServers"]["client_tools"]["url"],
        json!("http://127.0.0.1:8080/mcp/worker/0")
    );
    assert_eq!(
        merged["mcpServers"]["client_tools"]["timeoutSeconds"],
        json!(-1)
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_worker_static_mcp_isolates_concurrent_tool_sessions() {
    let h = TestHarness::start_with_options(300, 2, 8, 2400).await;

    // Verify both workers received isolated HOME dirs and static mcp_config.json files.
    for worker_id in 0..2 {
        let cfg_path = h.script_dir.join(format!(
            "home/.acpbox-workers/worker-{worker_id}/.gemini/config/mcp_config.json"
        ));
        let cfg: Value = serde_json::from_str(
            &std::fs::read_to_string(&cfg_path).expect("read worker mcp_config.json"),
        )
        .unwrap();
        assert_eq!(
            cfg["mcpServers"]["client_tools"]["url"],
            json!(format!("http://{}/mcp/worker/{worker_id}", h.addr))
        );
        assert_eq!(
            cfg["mcpServers"]["client_tools"]["timeoutSeconds"],
            json!(2400)
        );
    }

    // Session 1 suspends mid-tool-call on one worker.
    let mut s1_messages = vec![json!({"role": "user", "content": "CHAIN_TOOLS session 1"})];
    let (status1, r1) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": s1_messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status1, 200);
    assert_eq!(r1["choices"][0]["finish_reason"], "tool_calls");
    let s1_call_id = r1["choices"][0]["message"]["tool_calls"][0]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // While Session 1 is suspended, Session 2 (ALSO with tools) runs on the second worker without blocking!
    let mut s2_messages = vec![json!({"role": "user", "content": "PARALLEL_TOOLS session 2"})];
    let (status2, r2) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": s2_messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status2, 200);
    assert_eq!(r2["choices"][0]["finish_reason"], "tool_calls");
    let s2_tcs = r2["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(s2_tcs.len(), 2);

    // Finish Session 2 first.
    s2_messages.push(r2["choices"][0]["message"].clone());
    for tc in s2_tcs {
        s2_messages.push(json!({
            "role": "tool",
            "tool_call_id": tc["id"],
            "content": "ok"
        }));
    }
    let (status2_end, r2_end) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": s2_messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status2_end, 200);
    assert_eq!(r2_end["choices"][0]["finish_reason"], "stop");

    // Resume Session 1 through its chained tool calls to completion.
    s1_messages.push(r1["choices"][0]["message"].clone());
    s1_messages.push(json!({
        "role": "tool",
        "tool_call_id": s1_call_id,
        "content": "api.rs"
    }));
    let (status1_mid, r1_mid) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": s1_messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status1_mid, 200);
    assert_eq!(r1_mid["choices"][0]["finish_reason"], "tool_calls");
    let s1_call_id_2 = r1_mid["choices"][0]["message"]["tool_calls"][0]["id"]
        .as_str()
        .unwrap()
        .to_string();

    s1_messages.push(r1_mid["choices"][0]["message"].clone());
    s1_messages.push(json!({
        "role": "tool",
        "tool_call_id": s1_call_id_2,
        "content": "fn main() {}"
    }));
    let (status1_end, r1_end) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": s1_messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status1_end, 200);
    assert_eq!(r1_end["choices"][0]["finish_reason"], "stop");

    h.sessions.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dynamic_worker_scales_up_on_concurrent_tool_sessions() {
    // Start with 1 warm worker and max_workers = 8.
    let h = TestHarness::start_with_options(300, 1, 8, 1800).await;
    assert_eq!(h.sessions.workers().len(), 1);

    // Session 1 suspends mid-tool-call on worker 0.
    let mut s1_messages = vec![json!({"role": "user", "content": "CHAIN_TOOLS dynamic 1"})];
    let (status1, r1) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": s1_messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status1, 200);
    assert_eq!(r1["choices"][0]["finish_reason"], "tool_calls");
    let s1_call_id = r1["choices"][0]["message"]["tool_calls"][0]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // While worker 0 is busy with Session 1, Session 2 (with tools) triggers dynamic scale-up to worker 1!
    let mut s2_messages = vec![json!({"role": "user", "content": "PARALLEL_TOOLS dynamic 2"})];
    let (status2, r2) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": s2_messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status2, 200);
    assert_eq!(r2["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        h.sessions.workers().len(),
        2,
        "expected dynamic scale-up to 2 workers"
    );

    let w1_cfg_path = h
        .script_dir
        .join("home/.acpbox-workers/worker-1/.gemini/config/mcp_config.json");
    let w1_cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(&w1_cfg_path).unwrap()).unwrap();
    assert_eq!(
        w1_cfg["mcpServers"]["client_tools"]["url"],
        json!(format!("http://{}/mcp/worker/1", h.addr))
    );
    assert_eq!(
        w1_cfg["mcpServers"]["client_tools"]["timeoutSeconds"],
        json!(1800)
    );

    // Complete Session 2.
    s2_messages.push(r2["choices"][0]["message"].clone());
    for tc in r2["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap()
    {
        s2_messages.push(json!({"role": "tool", "tool_call_id": tc["id"], "content": "ok"}));
    }
    let (s2_end_status, s2_end) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": s2_messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(s2_end_status, 200);
    assert_eq!(s2_end["choices"][0]["finish_reason"], "stop");

    // Complete Session 1.
    s1_messages.push(r1["choices"][0]["message"].clone());
    s1_messages.push(json!({"role": "tool", "tool_call_id": s1_call_id, "content": "api.rs"}));
    let (_, r1_mid) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": s1_messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    let s1_call_id_2 = r1_mid["choices"][0]["message"]["tool_calls"][0]["id"]
        .as_str()
        .unwrap()
        .to_string();
    s1_messages.push(r1_mid["choices"][0]["message"].clone());
    s1_messages
        .push(json!({"role": "tool", "tool_call_id": s1_call_id_2, "content": "fn main() {}"}));
    let (s1_end_status, s1_end) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": s1_messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(s1_end_status, 200);
    assert_eq!(s1_end["choices"][0]["finish_reason"], "stop");

    h.sessions.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rejects_unknown_or_leaked_tool_name_in_tools_call() {
    let h = TestHarness::start(300).await;

    // Suspend a session on worker 0 that only exposes `list_directory` and `read_file`.
    let (status, r1) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": [{"role": "user", "content": "CHAIN_TOOLS check allowlist"}],
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(r1["choices"][0]["finish_reason"], "tool_calls");

    // Calling a tool not in the active session's allowlist must be rejected immediately.
    let (mcp_status, mcp_resp) = h
        .post_json(
            "/mcp/worker/0",
            json!({
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "leaked_tool_from_other_session",
                    "arguments": {}
                }
            }),
        )
        .await;
    assert_eq!(mcp_status, 200);
    assert_eq!(mcp_resp["result"]["isError"], json!(true));
    assert!(mcp_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("not available in the active session"));

    h.sessions.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recovers_abandoned_tool_session_on_same_acp_session_after_client_crash() {
    let h = TestHarness::start_with_options(300, 1, 2, 1800).await;

    // Step 1: Start a chained tool session -> returns tool_call #1 (`list_directory`).
    let mut messages = vec![
        json!({"role": "system", "content": "Be concise."}),
        json!({"role": "user", "content": "CHAIN_TOOLS inspect backend"}),
    ];
    let (s1, r1) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(s1, 200);
    assert_eq!(r1["choices"][0]["finish_reason"], "tool_calls");
    let call_id_1 = r1["choices"][0]["message"]["tool_calls"][0]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // Step 2: Return tool result #1 -> session advances and suspends on tool_call #2 (`read_file`).
    messages.push(r1["choices"][0]["message"].clone());
    messages.push(json!({
        "role": "tool",
        "tool_call_id": call_id_1,
        "content": "main.rs\n",
    }));
    let (s2, r2) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(s2, 200);
    assert_eq!(r2["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        r2["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "read_file"
    );

    // Step 3: Simulate client crash! Client restarts and sends a follow-up ("c") with
    // the exact prefix up through tool result #1, WITHOUT tool_call #2 or its result.
    messages.push(json!({"role": "user", "content": "c"}));
    let (s3, r3) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(s3, 200, "crash recovery failed: {r3}");
    assert_eq!(r3["choices"][0]["finish_reason"], "stop");
    let reply3 = r3["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        reply3.contains("sid=acp-sess-1")
            && reply3.contains("turn=2")
            && reply3.contains("hist=False")
            && reply3.contains("cancelled=1"),
        "expected in-place cancel + delta recovery on acp-sess-1 without history replay, got: {reply3}"
    );
    assert_eq!(
        h.sessions.workers().len(),
        1,
        "must reuse worker-0 instead of spawning a dynamic worker"
    );

    // Step 4: Subsequent normal turn must continue seamlessly on the same acp-sess-1 (turn=3).
    messages.push(json!({"role": "assistant", "content": reply3}));
    messages.push(json!({"role": "user", "content": "follow up after recovery"}));
    let (s4, r4) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(s4, 200);
    let reply4 = r4["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        reply4.contains("sid=acp-sess-1")
            && reply4.contains("turn=3")
            && reply4.contains("hist=False"),
        "expected turn 3 on same acp-sess-1 after recovery, got: {reply4}"
    );

    h.sessions.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recovers_abandoned_tool_session_on_exact_client_retry() {
    let h = TestHarness::start_with_options(300, 1, 2, 1800).await;

    // Suspend on SINGLE_TOOL.
    let messages = vec![json!({"role": "user", "content": "SINGLE_TOOL check"})];
    let (s1, r1) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(s1, 200);
    assert_eq!(r1["choices"][0]["finish_reason"], "tool_calls");

    // Client retries the exact same request without appending any new user message.
    let (s2, r2) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "claude-sonnet-5-5-high",
                "messages": messages,
                "tools": sample_tools(),
            }),
        )
        .await;
    assert_eq!(s2, 200, "exact retry recovery failed: {r2}");
    assert_eq!(r2["choices"][0]["finish_reason"], "stop");
    let reply2 = r2["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        reply2.contains("sid=acp-sess-1")
            && reply2.contains("turn=2")
            && reply2.contains("hist=False")
            && reply2.contains("cancelled=1"),
        "expected exact retry to cancel and continue acp-sess-1, got: {reply2}"
    );
    assert_eq!(h.sessions.workers().len(), 1);

    h.sessions.shutdown_all().await;
}

fn parse_sse_json_frames(sse: &str) -> Vec<Value> {
    sse.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str(d).ok())
        .collect()
}
