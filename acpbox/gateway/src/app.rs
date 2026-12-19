//! Axum HTTP server wiring OpenAI endpoints (`/v1/models`, `/v1/chat/completions`,
//! `/v1/responses`) and the session-bound MCP proxy (`/mcp/{session_id}`).

use std::collections::HashSet;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use axum::body::{Body, Bytes};
use axum::extract::{FromRef, Path, State};
use axum::http::{header, HeaderMap, HeaderValue};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

use crate::config::Config;
use crate::error::{quota_error_for_text, ApiError};
use crate::mcp::{
    mcp_worker_delete_handler, mcp_worker_get_handler, mcp_worker_post_handler, openai_tools_to_mcp,
};
use crate::openai::{
    new_chat_completion, new_chat_id, new_response_id, new_response_with_id, now_unix,
    ChatCompletionRequest, ModelItem, ModelsResponse, ResponseRequest, ToolCallFunction,
    ToolCallItem, Usage,
};
use crate::prompt::{normalize_chat_messages, normalize_responses_input, NormalizedMessage};
use crate::session::{
    classify_agent_error, PreparedTurn, PromptEvent, SessionManager, StepResult, TurnInput,
};

#[derive(Clone)]
pub struct AppState {
    pub sessions: Arc<SessionManager>,
}

impl FromRef<AppState> for Arc<SessionManager> {
    fn from_ref(state: &AppState) -> Self {
        Arc::clone(&state.sessions)
    }
}

pub fn build_router(sessions: Arc<SessionManager>) -> Router {
    let state = AppState { sessions };
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/models", get(models_handler))
        .route("/v1/models/{model_id}", get(model_detail_handler))
        .route("/models/{model_id}", get(model_detail_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/chat/completions", post(chat_completions_handler))
        .route("/v1/responses", post(responses_handler))
        .route("/responses", post(responses_handler))
        .route(
            "/mcp/worker/{worker_id}",
            post(mcp_worker_post_handler)
                .get(mcp_worker_get_handler)
                .delete(mcp_worker_delete_handler),
        )
        .with_state(state)
}

pub fn loopback_mcp_base_url(bound_addr: SocketAddr) -> String {
    let ip = bound_addr.ip();
    if ip.is_unspecified() {
        if ip.is_ipv6() {
            format!("http://[::1]:{}", bound_addr.port())
        } else {
            format!("http://127.0.0.1:{}", bound_addr.port())
        }
    } else if ip.is_ipv6() {
        format!("http://[{ip}]:{}", bound_addr.port())
    } else {
        format!("http://{ip}:{}", bound_addr.port())
    }
}

pub async fn start_workers_and_sessions(config: &Config) -> Result<Arc<SessionManager>> {
    let sessions = SessionManager::new_unstarted(config);
    sessions.start_workers().await?;
    Ok(sessions)
}

pub async fn run(config: Config) -> Result<()> {
    tracing::info!(
        workers = config.gateway.workers,
        max_workers = config.gateway.max_workers,
        mcp_timeout_secs = config.gateway.mcp_timeout_secs,
        "starting acpbox gateway"
    );

    let listener = TcpListener::bind((config.gateway.host.as_str(), config.gateway.port))
        .await
        .map_err(|e| {
            anyhow::anyhow!(
                "failed to bind {}:{}: {e}",
                config.gateway.host,
                config.gateway.port
            )
        })?;
    let local_addr = listener.local_addr()?;

    let sessions = SessionManager::new_unstarted(&config);
    sessions.set_mcp_base_url(loopback_mcp_base_url(local_addr));

    let app = build_router(Arc::clone(&sessions));
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let shutdown_sessions = Arc::clone(&sessions);
    let server_task = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
                shutdown_sessions.shutdown_all().await;
            })
            .await
    });

    tracing::info!(
        listen = %local_addr,
        mcp_base = %sessions.mcp_base_url(),
        "acpbox gateway listening"
    );

    if let Err(err) = sessions.start_workers().await {
        let _ = shutdown_tx.send(());
        let _ = server_task.await;
        sessions.shutdown_all().await;
        return Err(err);
    }

    shutdown_signal().await;
    let _ = shutdown_tx.send(());
    match server_task.await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(e.into()),
        Err(e) => return Err(anyhow::anyhow!("gateway HTTP server task panicked: {e}")),
    }

    sessions.shutdown_all().await;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            futures::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = futures::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
    tracing::info!("shutdown signal received");
}

// ---------- Health & Models Handlers ----------

async fn health_handler() -> impl IntoResponse {
    Json(json!({"status": "ok"}))
}

async fn models_handler(State(state): State<AppState>) -> Result<Json<ModelsResponse>, ApiError> {
    let mut models = Vec::new();
    let mut seen = HashSet::new();

    for w in state.sessions.workers() {
        let meta = w.meta().await;
        for m in meta.catalog_models() {
            if seen.insert(m.clone()) {
                models.push(m.clone());
            }
        }
    }
    if models.is_empty() {
        models.push("default".to_string());
    }

    let created = now_unix();
    let data = models
        .into_iter()
        .map(|id| ModelItem {
            id,
            kind: "model".into(),
            created,
            owned_by: "acpbox".into(),
        })
        .collect();

    Ok(Json(ModelsResponse {
        kind: "list".into(),
        data,
    }))
}

async fn model_detail_handler(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Result<Json<ModelItem>, ApiError> {
    let list = models_handler(State(state)).await?.0;
    if let Some(found) = list.data.into_iter().find(|m| m.id == model_id) {
        return Ok(Json(found));
    }
    if model_id == "default" || model_id == "auto" {
        return Ok(Json(ModelItem {
            id: model_id,
            kind: "model".into(),
            created: now_unix(),
            owned_by: "acpbox".into(),
        }));
    }
    Err(ApiError::not_found(format!(
        "The model '{model_id}' does not exist"
    )))
}

// ---------- Session Key Extraction ----------

fn extract_session_key(
    headers: &HeaderMap,
    explicit_ids: &[Option<&str>],
    metadata: Option<&Value>,
    user: Option<&str>,
) -> Option<String> {
    for hdr in [
        "x-session-id",
        "x-conversation-id",
        "x-litellm-session-id",
        "openai-conversation-id",
    ] {
        if let Some(val) = headers
            .get(hdr)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(format!("hdr:{val}"));
        }
    }

    for id in explicit_ids.iter().flatten() {
        let trimmed = id.trim();
        if !trimmed.is_empty() {
            return Some(format!("id:{trimmed}"));
        }
    }

    if let Some(meta) = metadata.and_then(Value::as_object) {
        for key in ["session_id", "conversation_id", "thread_id", "chat_id"] {
            if let Some(val) = meta
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(format!("meta:{val}"));
            }
        }
    }

    if let Some(u) = user.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(format!("user:{u}"));
    }

    None
}

// ---------- /v1/chat/completions ----------

async fn chat_completions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }

    let normalized = normalize_chat_messages(&req.messages);
    if normalized.is_empty() {
        return Err(ApiError::bad_request("messages contained no valid entries"));
    }

    let mcp_tools = openai_tools_to_mcp(req.tools.as_deref(), req.tool_choice.as_ref());
    let session_key = extract_session_key(
        &headers,
        &[req.prompt_cache_key.as_deref()],
        req.metadata.as_ref(),
        req.user.as_deref(),
    );

    let prepared = state
        .sessions
        .prepare_turn(TurnInput {
            session_key,
            model: &req.model,
            messages: normalized,
            mcp_tools,
            tool_choice: req.tool_choice.as_ref(),
            parallel_tool_calls: req.parallel_tool_calls,
        })
        .await?;

    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);

    if req.stream {
        stream_chat_completion(prepared, req.model, include_usage).await
    } else {
        let step = prepared.collect_step().await?;
        Ok(Json(step_to_chat_completion(&req.model, step)).into_response())
    }
}

fn step_to_chat_completion(model: &str, step: StepResult) -> crate::openai::ChatCompletionResponse {
    match step {
        StepResult::ToolCalls {
            text,
            tool_calls,
            usage,
        } => {
            let content = if text.trim().is_empty() {
                None
            } else {
                Some(text)
            };
            new_chat_completion(model, content, Some(tool_calls), "tool_calls", usage, None)
        }
        StepResult::Finished {
            text,
            stop_reason: _,
            usage,
        } => new_chat_completion(model, Some(text), None, "stop", usage, None),
    }
}

async fn stream_chat_completion(
    mut prepared: PreparedTurn,
    model: String,
    include_usage: bool,
) -> Result<Response, ApiError> {
    let chat_id = new_chat_id();
    let created = now_unix();

    // Pre-flight: wait for the first substantive event before committing HTTP 200 OK
    // so immediate agent failures and quota-exhaustion errors return proper HTTP 429/5xx.
    let mut buffered_text = String::new();
    let mut suspecting_quota = false;

    loop {
        let wait_dur = if suspecting_quota {
            Duration::from_secs(2)
        } else {
            prepared.step_timeout
        };

        let next_ev = match tokio::time::timeout(wait_dur, prepared.turn.event_rx.recv()).await {
            Ok(Some(ev)) => ev,
            Ok(None) => {
                prepared.finish_prompt_cleanup(None).await;
                return Err(ApiError::server_error(
                    "ACP prompt channel closed unexpectedly",
                ));
            }
            Err(_) if suspecting_quota => {
                // Timed out waiting for a quick finish after suspicious banner; stream what we have.
                break;
            }
            Err(_) => {
                return Err(ApiError::gateway_timeout(
                    "timed out waiting for ACP agent response",
                ));
            }
        };

        match next_ev {
            PromptEvent::Usage(u) => {
                prepared.turn.last_usage.merge(u);
            }
            PromptEvent::Finished(Err(err_msg)) => {
                prepared.finish_prompt_cleanup(None).await;
                return Err(classify_agent_error(&err_msg));
            }
            PromptEvent::Finished(Ok(_stop_reason)) => {
                if let Some(followup) = prepared.trailing_followup.take() {
                    prepared.spawn_followup(followup);
                    buffered_text.clear();
                    suspecting_quota = false;
                    continue;
                }
                if let Some(quota_err) = quota_error_for_text(&buffered_text) {
                    prepared.finish_prompt_cleanup(None).await;
                    return Err(quota_err);
                }
                let usage = prepared.turn.last_usage;
                prepared.finish_prompt_cleanup(Some(&buffered_text)).await;
                return Ok(static_sse_response(build_complete_sse_payload(
                    &chat_id,
                    created,
                    &model,
                    &buffered_text,
                    &[],
                    "stop",
                    include_usage.then_some(usage),
                )));
            }
            PromptEvent::ToolCall(first_call) => {
                let tool_calls = prepared
                    .coalesce_tool_calls(first_call, &mut buffered_text)
                    .await;
                let usage = prepared.turn.last_usage;
                prepared.guard.disarm();
                return Ok(static_sse_response(build_complete_sse_payload(
                    &chat_id,
                    created,
                    &model,
                    &buffered_text,
                    &tool_calls,
                    "tool_calls",
                    include_usage.then_some(usage),
                )));
            }
            PromptEvent::TextDelta(chunk) => {
                buffered_text.push_str(&chunk);
                let trimmed_start = buffered_text.trim_start();
                if buffered_text.len() <= 600
                    && (trimmed_start.starts_with('⚠')
                        || quota_error_for_text(&buffered_text).is_some())
                {
                    suspecting_quota = true;
                    continue;
                }
                break;
            }
        }
    }

    // Stream live deltas token-by-token while holding `PreparedTurn` inside the producer task.
    let (tx, rx) = mpsc::channel::<Bytes>(64);

    tokio::spawn(async move {
        let mut full_text = buffered_text;

        if send_sse_chunk(
            &tx,
            &format_chat_chunk(
                &chat_id,
                created,
                &model,
                json!({"role": "assistant"}),
                None,
            ),
        )
        .await
        .is_err()
        {
            return;
        }

        if !full_text.is_empty()
            && send_sse_chunk(
                &tx,
                &format_chat_chunk(
                    &chat_id,
                    created,
                    &model,
                    json!({"content": full_text}),
                    None,
                ),
            )
            .await
            .is_err()
        {
            return;
        }

        loop {
            let step_timeout = prepared.step_timeout;
            let recv_res = tokio::select! {
                () = tx.closed() => {
                    // Client disconnected mid-stream: drop `prepared` so `ActiveStepGuard` cancels ACP.
                    return;
                }
                res = tokio::time::timeout(step_timeout, prepared.turn.event_rx.recv()) => res,
            };

            match recv_res {
                Ok(Some(PromptEvent::TextDelta(chunk))) => {
                    if chunk.is_empty() {
                        continue;
                    }
                    full_text.push_str(&chunk);
                    if send_sse_chunk(
                        &tx,
                        &format_chat_chunk(
                            &chat_id,
                            created,
                            &model,
                            json!({"content": chunk}),
                            None,
                        ),
                    )
                    .await
                    .is_err()
                    {
                        return;
                    }
                }
                Ok(Some(PromptEvent::Usage(u))) => {
                    prepared.turn.last_usage.merge(u);
                }
                Ok(Some(PromptEvent::ToolCall(first_call))) => {
                    let mut extra_text = String::new();
                    let tool_calls = prepared
                        .coalesce_tool_calls(first_call, &mut extra_text)
                        .await;
                    if !extra_text.is_empty() {
                        full_text.push_str(&extra_text);
                        if send_sse_chunk(
                            &tx,
                            &format_chat_chunk(
                                &chat_id,
                                created,
                                &model,
                                json!({"content": extra_text}),
                                None,
                            ),
                        )
                        .await
                        .is_err()
                        {
                            return;
                        }
                    }

                    for (idx, tc) in tool_calls.iter().enumerate() {
                        let delta = json!({
                            "tool_calls": [{
                                "index": idx,
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                }
                            }]
                        });
                        if send_sse_chunk(
                            &tx,
                            &format_chat_chunk(&chat_id, created, &model, delta, None),
                        )
                        .await
                        .is_err()
                        {
                            return;
                        }
                    }

                    // Disarm guard BEFORE final chunks so the suspended session survives after stream EOF.
                    prepared.guard.disarm();
                    let _ = send_sse_chunk(
                        &tx,
                        &format_chat_chunk(
                            &chat_id,
                            created,
                            &model,
                            json!({}),
                            Some("tool_calls"),
                        ),
                    )
                    .await;
                    if include_usage {
                        let _ = send_sse_chunk(
                            &tx,
                            &format_usage_chunk(
                                &chat_id,
                                created,
                                &model,
                                prepared.turn.last_usage,
                            ),
                        )
                        .await;
                    }
                    let _ = send_sse_chunk(&tx, "data: [DONE]\n\n").await;
                    return;
                }
                Ok(Some(PromptEvent::Finished(Ok(_stop_reason)))) => {
                    if let Some(followup) = prepared.trailing_followup.take() {
                        prepared.spawn_followup(followup);
                        continue;
                    }
                    let usage = prepared.turn.last_usage;
                    prepared.finish_prompt_cleanup(Some(&full_text)).await;
                    let _ = send_sse_chunk(
                        &tx,
                        &format_chat_chunk(&chat_id, created, &model, json!({}), Some("stop")),
                    )
                    .await;
                    if include_usage {
                        let _ = send_sse_chunk(
                            &tx,
                            &format_usage_chunk(&chat_id, created, &model, usage),
                        )
                        .await;
                    }
                    let _ = send_sse_chunk(&tx, "data: [DONE]\n\n").await;
                    return;
                }
                Ok(Some(PromptEvent::Finished(Err(err_msg)))) => {
                    prepared.finish_prompt_cleanup(None).await;
                    let err_frame = format!(
                        "data: {}\n\ndata: [DONE]\n\n",
                        json!({"error": {"message": err_msg, "type": "server_error"}})
                    );
                    let _ = send_sse_chunk(&tx, &err_frame).await;
                    return;
                }
                Ok(None) | Err(_) => {
                    prepared.finish_prompt_cleanup(None).await;
                    let _ = send_sse_chunk(&tx, "data: [DONE]\n\n").await;
                    return;
                }
            }
        }
    });

    Ok(streaming_sse_response(rx))
}

async fn send_sse_chunk(tx: &mpsc::Sender<Bytes>, frame: &str) -> Result<(), ()> {
    tx.send(Bytes::from(frame.to_owned())).await.map_err(|_| ())
}

fn format_chat_chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> String {
    let payload = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    });
    format!("data: {payload}\n\n")
}

fn format_usage_chunk(id: &str, created: u64, model: &str, usage: Usage) -> String {
    let payload = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage,
    });
    format!("data: {payload}\n\n")
}

fn build_complete_sse_payload(
    id: &str,
    created: u64,
    model: &str,
    text: &str,
    tool_calls: &[ToolCallItem],
    finish_reason: &str,
    usage: Option<Usage>,
) -> String {
    let mut out = String::new();
    out.push_str(&format_chat_chunk(
        id,
        created,
        model,
        json!({"role": "assistant"}),
        None,
    ));
    if !text.is_empty() && (tool_calls.is_empty() || !text.trim().is_empty()) {
        out.push_str(&format_chat_chunk(
            id,
            created,
            model,
            json!({"content": text}),
            None,
        ));
    }
    for (idx, tc) in tool_calls.iter().enumerate() {
        out.push_str(&format_chat_chunk(
            id,
            created,
            model,
            json!({
                "tool_calls": [{
                    "index": idx,
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }]
            }),
            None,
        ));
    }
    out.push_str(&format_chat_chunk(
        id,
        created,
        model,
        json!({}),
        Some(finish_reason),
    ));
    if let Some(u) = usage {
        out.push_str(&format_usage_chunk(id, created, model, u));
    }
    out.push_str("data: [DONE]\n\n");
    out
}

fn sse_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    headers
}

fn static_sse_response(payload: String) -> Response {
    (sse_headers(), payload).into_response()
}

fn streaming_sse_response(rx: mpsc::Receiver<Bytes>) -> Response {
    let stream = futures::stream::unfold(rx, |mut receiver| async move {
        let bytes = receiver.recv().await?;
        Some((Ok::<Bytes, Infallible>(bytes), receiver))
    });
    (sse_headers(), Body::from_stream(stream)).into_response()
}

// ---------- /v1/responses ----------

async fn responses_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ResponseRequest>,
) -> Result<Response, ApiError> {
    if req.input.is_none() {
        return Err(ApiError::bad_request("input must not be empty"));
    }

    let delta_messages = normalize_responses_input(req.instructions.as_deref(), req.input.as_ref());
    if delta_messages.is_empty() {
        return Err(ApiError::bad_request("input contained no valid content"));
    }

    let mut full_messages = Vec::new();
    let mut prev_session_hint: Option<String> = None;
    if let Some(ref prev_id) = req.previous_response_id {
        if let Some((prev_mcp_id, mut history)) = state.sessions.lookup_response_history(prev_id) {
            prev_session_hint = prev_mcp_id;
            full_messages.append(&mut history);
        }
    }
    full_messages.extend(delta_messages);

    let mcp_tools = openai_tools_to_mcp(req.tools.as_deref(), req.tool_choice.as_ref());
    let session_key = extract_session_key(
        &headers,
        &[req.chat_id.as_deref(), prev_session_hint.as_deref()],
        req.metadata.as_ref(),
        req.user.as_deref(),
    );

    let prepared = state
        .sessions
        .prepare_turn(TurnInput {
            session_key,
            model: &req.model,
            messages: full_messages.clone(),
            mcp_tools,
            tool_choice: req.tool_choice.as_ref(),
            parallel_tool_calls: req.parallel_tool_calls,
        })
        .await?;

    let mcp_session_id = prepared.session.mcp_id().to_string();
    let step = prepared.collect_step().await?;

    let (text, tool_calls, usage) = match step {
        StepResult::ToolCalls {
            text,
            tool_calls,
            usage,
        } => (text, tool_calls, usage),
        StepResult::Finished { text, usage, .. } => (text, Vec::new(), usage),
    };

    let response_id = new_response_id();
    let mut recorded_transcript = full_messages;
    recorded_transcript.push(NormalizedMessage::Assistant {
        text: text.clone(),
        tool_calls: tool_calls
            .iter()
            .map(|tc| ToolCallItem {
                id: tc.id.clone(),
                kind: "function".into(),
                function: ToolCallFunction {
                    name: tc.function.name.clone(),
                    arguments: tc.function.arguments.clone(),
                },
            })
            .collect(),
    });
    state.sessions.remember_response_history(
        response_id.clone(),
        Some(mcp_session_id),
        recorded_transcript,
    );

    let body = new_response_with_id(
        response_id,
        &req.model,
        &text,
        &tool_calls,
        req.chat_id.as_deref().unwrap_or(""),
        usage,
        None,
    );

    if req.stream {
        let created_ev = json!({
            "type": "response.created",
            "response": &body,
        });
        let mut sse = format!("event: response.created\ndata: {created_ev}\n\n");
        if !text.is_empty() {
            let delta_ev = json!({
                "type": "response.output_text.delta",
                "delta": &text,
            });
            sse.push_str(&format!(
                "event: response.output_text.delta\ndata: {delta_ev}\n\n"
            ));
        }
        let completed_ev = json!({
            "type": "response.completed",
            "response": &body,
        });
        sse.push_str(&format!(
            "event: response.completed\ndata: {completed_ev}\n\n"
        ));
        Ok(static_sse_response(sse))
    } else {
        Ok(Json(body).into_response())
    }
}
