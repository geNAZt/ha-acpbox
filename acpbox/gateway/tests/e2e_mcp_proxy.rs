//! End-to-end integration tests for the ACP <-> OpenAI translation proxy and
//! its temporary session-bound MCP tool proxy.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use acpbox_gateway::app::{build_router, loopback_mcp_base_url, start_workers_and_sessions};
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
STDIO_ONLY = os.environ.get("MOCK_STDIO_ONLY") == "1"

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
    mcp_servers = params.get("mcpServers") or []
    mcp_url = None
    mcp_stdio_cmd = None
    discovered_tools = []

    if mcp_servers:
        srv = mcp_servers[0]
        if srv.get("type") == "http":
            mcp_url = srv["url"]
        elif "command" in srv:
            mcp_stdio_cmd = [srv["command"]] + list(srv.get("args") or [])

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
    elif mcp_stdio_cmd:
        proc = subprocess.Popen(mcp_stdio_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n")
        proc.stdin.flush()
        init_line = json.loads(proc.stdout.readline())
        assert "result" in init_line
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n")
        proc.stdin.flush()
        tools_line = json.loads(proc.stdout.readline())
        discovered_tools = tools_line["result"]["tools"]
        proc.stdin.close()
        proc.wait(timeout=5)

    sessions[sid] = {
        "mcp_url": mcp_url,
        "mcp_stdio_cmd": mcp_stdio_cmd,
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
        listing = res1["result"]["content"][0]["text"]

        _, res2 = mcp_post(mcp_url, {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "read_file", "arguments": {"path": f"backend/{listing.splitlines()[0]}"}}
        })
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

    if "SINGLE_TOOL" in prompt_text and (mcp_url or sess.get("mcp_stdio_cmd")):
        tool_names = [t["name"] for t in sess["tools"]]
        if mcp_url:
            _, r = mcp_post(mcp_url, {
                "jsonrpc": "2.0",
                "id": 30,
                "method": "tools/call",
                "params": {"name": tool_names[0], "arguments": {"query": "status"}}
            })
        else:
            proc = subprocess.Popen(sess["mcp_stdio_cmd"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            proc.stdin.write(json.dumps({
                "jsonrpc": "2.0",
                "id": 30,
                "method": "tools/call",
                "params": {"name": tool_names[0], "arguments": {"query": "status"}}
            }) + "\n")
            proc.stdin.flush()
            r = json.loads(proc.stdout.readline())
            proc.stdin.close()
            proc.wait(timeout=5)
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
        mcp_caps = {} if STDIO_ONLY else {"http": True}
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
        Self::start_with_opts(session_ttl_secs, false).await
    }

    async fn start_with_opts(session_ttl_secs: u64, stdio_only: bool) -> Self {
        std::env::set_var("ACPBOX_GATEWAY_BIN", env!("CARGO_BIN_EXE_acpbox-gateway"));
        let dir = std::env::temp_dir().join(format!("acpbox-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        let script_path = dir.join("mock_acp.py");
        std::fs::write(&script_path, MOCK_ACP_AGENT_PY).expect("write mock_acp.py");
        let workspace = dir.join("workspace");

        let mut acp_env = std::collections::HashMap::new();
        if stdio_only {
            acp_env.insert("MOCK_STDIO_ONLY".into(), "1".into());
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
                threads: 1,
                session_ttl_secs,
                turn_timeout_secs: 15,
                max_sessions: 32,
            },
        };

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let sessions = start_workers_and_sessions(&config)
            .await
            .expect("start workers");
        sessions.set_mcp_base_url(loopback_mcp_base_url(addr));
        let router = build_router(Arc::clone(&sessions));

        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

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
    assert!(models_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["id"] == "claude-sonnet-5-5-high"));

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
async fn stdio_mcp_bridge_fallback_works_for_stdio_only_acp_agents() {
    let h = TestHarness::start_with_opts(300, true).await;

    let mut messages = vec![json!({"role": "user", "content": "SINGLE_TOOL via stdio bridge"})];
    let (status, r1) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": messages,
                "tools": [{
                    "type": "function",
                    "function": {"name": "stdio_bridged_tool", "parameters": {"type": "object"}}
                }]
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(r1["choices"][0]["finish_reason"], "tool_calls");
    let tc = &r1["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc["function"]["name"], "stdio_bridged_tool");

    messages.push(r1["choices"][0]["message"].clone());
    messages.push(json!({
        "role": "tool",
        "tool_call_id": tc["id"],
        "content": "BRIDGED_OK"
    }));

    let (status, r2) = h
        .post_json(
            "/v1/chat/completions",
            json!({
                "model": "gemini-4-carbon-medium",
                "messages": messages,
                "tools": [{
                    "type": "function",
                    "function": {"name": "stdio_bridged_tool", "parameters": {"type": "object"}}
                }]
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(
        r2["choices"][0]["message"]["content"],
        "Tool returned: BRIDGED_OK"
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

fn parse_sse_json_frames(sse: &str) -> Vec<Value> {
    sse.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str(d).ok())
        .collect()
}
