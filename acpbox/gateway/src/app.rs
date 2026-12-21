//! Axum HTTP server wiring OpenAI endpoints (`/v1/models`, `/v1/chat/completions`,
//! `/v1/responses`) and the session-bound MCP proxy (`/mcp/{session_id}`).

use std::collections::HashSet;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, FromRef, Path, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

use crate::config::Config;
use crate::error::{quota_error_for_text, ApiError};
use crate::files::{decode_base64, parse_multipart_file};
use crate::mcp::{
    mcp_worker_delete_handler, mcp_worker_get_handler, mcp_worker_post_handler, openai_tools_to_mcp,
};
use crate::openai::{
    attach_reasoning_content, attach_responses_reasoning, chat_completion_reasoning_chunk,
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
            "/v1/responses/{id}",
            get(get_response_handler).delete(delete_response_handler),
        )
        .route(
            "/responses/{id}",
            get(get_response_handler).delete(delete_response_handler),
        )
        .route("/v1/responses/{id}/cancel", post(cancel_response_handler))
        .route("/responses/{id}/cancel", post(cancel_response_handler))
        .route(
            "/v1/files",
            get(list_files_handler).post(upload_file_handler),
        )
        .route("/files", get(list_files_handler).post(upload_file_handler))
        .route(
            "/v1/files/{id}",
            get(get_file_handler).delete(delete_file_handler),
        )
        .route(
            "/files/{id}",
            get(get_file_handler).delete(delete_file_handler),
        )
        .route("/v1/files/{id}/content", get(get_file_content_handler))
        .route("/files/{id}/content", get(get_file_content_handler))
        .route(
            "/mcp/worker/{worker_id}",
            post(mcp_worker_post_handler)
                .get(mcp_worker_get_handler)
                .delete(mcp_worker_delete_handler),
        )
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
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
                models.push(m);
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

    let mut normalized = normalize_chat_messages(&req.messages);
    if normalized.is_empty() {
        return Err(ApiError::bad_request("messages contained no valid entries"));
    }
    crate::prompt::resolve_file_references(&mut normalized, state.sessions.files());

    let tools = req.effective_tools();
    let tool_choice = req.effective_tool_choice();
    let mcp_tools = openai_tools_to_mcp(Some(&tools), tool_choice.as_ref());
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
            tool_choice: tool_choice.as_ref(),
            parallel_tool_calls: req.parallel_tool_calls,
            reasoning_effort: req.effective_reasoning_effort(),
            response_format: req.response_format.as_ref(),
        })
        .await?;

    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
    let stop_sequences = req.effective_stop_sequences();

    if req.stream {
        stream_chat_completion(prepared, req.model, include_usage, stop_sequences).await
    } else {
        let step = prepared.collect_step().await?;
        let (completion, reasoning_text) =
            step_to_chat_completion(&req.model, step, &stop_sequences);
        let mut body = serde_json::to_value(completion)
            .map_err(|e| ApiError::server_error(format!("failed to serialize response: {e}")))?;
        if !reasoning_text.is_empty() {
            attach_reasoning_content(&mut body, &reasoning_text);
        }
        Ok(Json(body).into_response())
    }
}

fn step_to_chat_completion(
    model: &str,
    step: StepResult,
    stop_sequences: &[String],
) -> (crate::openai::ChatCompletionResponse, String) {
    match step {
        StepResult::ToolCalls {
            text,
            tool_calls,
            usage,
        } => {
            let text = apply_stop_sequences(&text, stop_sequences);
            let content = if text.trim().is_empty() {
                None
            } else {
                Some(text)
            };
            (
                new_chat_completion(model, content, Some(tool_calls), "tool_calls", usage, None),
                String::new(),
            )
        }
        StepResult::Finished {
            text,
            reasoning_text,
            stop_reason: _,
            usage,
        } => {
            let text = apply_stop_sequences(&text, stop_sequences);
            (
                new_chat_completion(model, Some(text), None, "stop", usage, None),
                reasoning_text,
            )
        }
    }
}

async fn stream_chat_completion(
    mut prepared: PreparedTurn,
    model: String,
    include_usage: bool,
    stop_sequences: Vec<String>,
) -> Result<Response, ApiError> {
    let chat_id = new_chat_id();
    let created = now_unix();

    // Pre-flight: wait for the first substantive event before committing HTTP 200 OK
    // so immediate agent failures and quota-exhaustion errors return proper HTTP 429/5xx.
    let mut buffered_text = String::new();
    let mut buffered_reasoning = String::new();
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
                prepared.finish_prompt_cleanup(None, None).await;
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
            PromptEvent::ReasoningDelta(chunk) => {
                // Reasoning is substantive: stream it so the client sees progress.
                buffered_reasoning.push_str(&chunk);
                break;
            }
            PromptEvent::Usage(u) => {
                prepared.turn.last_usage.merge(u);
            }
            PromptEvent::Finished(Err(err_msg)) => {
                prepared.finish_prompt_cleanup(None, None).await;
                return Err(classify_agent_error(&err_msg));
            }
            PromptEvent::Finished(Ok(_stop_reason)) => {
                if let Some(followup) = prepared.trailing_followup.take() {
                    prepared.spawn_followup(followup);
                    buffered_text.clear();
                    buffered_reasoning.clear();
                    suspecting_quota = false;
                    continue;
                }
                if let Some(quota_err) = quota_error_for_text(&buffered_text) {
                    prepared.finish_prompt_cleanup(None, None).await;
                    return Err(quota_err);
                }
                let usage = prepared.turn.last_usage;
                let text = apply_stop_sequences(&buffered_text, &stop_sequences);
                let reasoning = std::mem::take(&mut buffered_reasoning);
                prepared
                    .finish_prompt_cleanup(Some(&text), Some(&reasoning))
                    .await;
                // Emit buffered reasoning deltas as reasoning_content chunks before the
                // final frames so reasoning reaches streaming clients even when the
                // whole response arrives pre-flight.
                if reasoning.is_empty() {
                    return Ok(static_sse_response(build_complete_sse_payload(
                        &chat_id,
                        created,
                        &model,
                        &text,
                        &[],
                        "stop",
                        (include_usage && usage.has_token_counts()).then_some(usage),
                    )));
                }
                let mut out = String::new();
                out.push_str(&format!(
                    "data: {}\n\n",
                    chat_completion_reasoning_chunk(&chat_id, created as i64, &model, &reasoning)
                ));
                out.push_str(&build_complete_sse_payload(
                    &chat_id,
                    created,
                    &model,
                    &text,
                    &[],
                    "stop",
                    (include_usage && usage.has_token_counts()).then_some(usage),
                ));
                return Ok(static_sse_response(out));
            }
            PromptEvent::ToolCall(first_call) => {
                let mut extra_text = String::new();
                let tool_calls = prepared
                    .coalesce_tool_calls(first_call, &mut extra_text)
                    .await;
                if !extra_text.is_empty() {
                    buffered_text.push_str(&extra_text);
                }
                let usage = prepared.turn.last_usage;
                let text = apply_stop_sequences(&buffered_text, &stop_sequences);
                let reasoning = std::mem::take(&mut buffered_reasoning);
                prepared.guard.disarm();
                if reasoning.is_empty() && extra_text.is_empty() {
                    return Ok(static_sse_response(build_complete_sse_payload(
                        &chat_id,
                        created,
                        &model,
                        &text,
                        &tool_calls,
                        "tool_calls",
                        (include_usage && usage.has_token_counts()).then_some(usage),
                    )));
                }
                let mut out = String::new();
                if !reasoning.is_empty() {
                    out.push_str(&format!(
                        "data: {}\n\n",
                        chat_completion_reasoning_chunk(
                            &chat_id,
                            created as i64,
                            &model,
                            &reasoning
                        )
                    ));
                }
                if !extra_text.is_empty() {
                    out.push_str(&format_chat_chunk(
                        &chat_id,
                        created,
                        &model,
                        json!({"content": extra_text}),
                        None,
                    ));
                }
                out.push_str(&build_complete_sse_payload(
                    &chat_id,
                    created,
                    &model,
                    &text,
                    &tool_calls,
                    "tool_calls",
                    (include_usage && usage.has_token_counts()).then_some(usage),
                ));
                return Ok(static_sse_response(out));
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
        let mut full_text = String::new();
        let mut full_reasoning = buffered_reasoning.clone();
        let mut stop_filter = StopFilter::new(&stop_sequences);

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

        if !buffered_reasoning.is_empty() {
            let payload = chat_completion_reasoning_chunk(
                &chat_id,
                created as i64,
                &model,
                &buffered_reasoning,
            );
            if send_sse_chunk(&tx, &format!("data: {payload}\n\n"))
                .await
                .is_err()
            {
                return;
            }
        }

        if !buffered_text.is_empty() {
            if let Some(prefix) = stop_filter.push(&buffered_text) {
                full_text.push_str(&prefix);
                if send_sse_chunk(
                    &tx,
                    &format_chat_chunk(&chat_id, created, &model, json!({"content": prefix}), None),
                )
                .await
                .is_err()
                {
                    return;
                }
                if stop_filter.is_stopped() {
                    let usage = prepared.turn.last_usage;
                    prepared
                        .finish_prompt_cleanup(Some(&full_text), Some(&full_reasoning))
                        .await;
                    let _ = send_sse_chunk(
                        &tx,
                        &format_chat_chunk(&chat_id, created, &model, json!({}), Some("stop")),
                    )
                    .await;
                    if include_usage && usage.has_token_counts() {
                        let _ = send_sse_chunk(
                            &tx,
                            &format_usage_chunk(&chat_id, created, &model, usage),
                        )
                        .await;
                    }
                    let _ = send_sse_chunk(&tx, "data: [DONE]\n\n").await;
                    return;
                }
            }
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
                Ok(Some(PromptEvent::ReasoningDelta(chunk))) => {
                    if chunk.is_empty() {
                        continue;
                    }
                    full_reasoning.push_str(&chunk);
                    let payload =
                        chat_completion_reasoning_chunk(&chat_id, created as i64, &model, &chunk);
                    if send_sse_chunk(&tx, &format!("data: {payload}\n\n"))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                Ok(Some(PromptEvent::TextDelta(chunk))) => {
                    if chunk.is_empty() {
                        continue;
                    }
                    full_text.push_str(&chunk);
                    if let Some(prefix) = stop_filter.push(&chunk) {
                        if send_sse_chunk(
                            &tx,
                            &format_chat_chunk(
                                &chat_id,
                                created,
                                &model,
                                json!({"content": prefix}),
                                None,
                            ),
                        )
                        .await
                        .is_err()
                        {
                            return;
                        }
                        if stop_filter.is_stopped() {
                            let usage = prepared.turn.last_usage;
                            prepared
                                .finish_prompt_cleanup(Some(&full_text), Some(&full_reasoning))
                                .await;
                            let _ = send_sse_chunk(
                                &tx,
                                &format_chat_chunk(
                                    &chat_id,
                                    created,
                                    &model,
                                    json!({}),
                                    Some("stop"),
                                ),
                            )
                            .await;
                            if include_usage && usage.has_token_counts() {
                                let _ = send_sse_chunk(
                                    &tx,
                                    &format_usage_chunk(&chat_id, created, &model, usage),
                                )
                                .await;
                            }
                            let _ = send_sse_chunk(&tx, "data: [DONE]\n\n").await;
                            return;
                        }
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
                    if include_usage && prepared.turn.last_usage.has_token_counts() {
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
                    if let Some(tail) = stop_filter.finish() {
                        full_text.push_str(&tail);
                        let _ = send_sse_chunk(
                            &tx,
                            &format_chat_chunk(
                                &chat_id,
                                created,
                                &model,
                                json!({"content": tail}),
                                None,
                            ),
                        )
                        .await;
                    }
                    let usage = prepared.turn.last_usage;
                    prepared
                        .finish_prompt_cleanup(Some(&full_text), Some(&full_reasoning))
                        .await;
                    let _ = send_sse_chunk(
                        &tx,
                        &format_chat_chunk(&chat_id, created, &model, json!({}), Some("stop")),
                    )
                    .await;
                    if include_usage && usage.has_token_counts() {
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
                    prepared.finish_prompt_cleanup(None, None).await;
                    let err_frame = format!(
                        "data: {}\n\ndata: [DONE]\n\n",
                        json!({"error": {"message": err_msg, "type": "server_error"}})
                    );
                    let _ = send_sse_chunk(&tx, &err_frame).await;
                    return;
                }
                Ok(None) | Err(_) => {
                    prepared.finish_prompt_cleanup(None, None).await;
                    let _ = send_sse_chunk(&tx, "data: [DONE]\n\n").await;
                    return;
                }
            }
        }
    });

    Ok(streaming_sse_response(rx))
}

/// Truncate `text` at the earliest occurrence of any stop sequence.
fn apply_stop_sequences(text: &str, stops: &[String]) -> String {
    let mut earliest: Option<usize> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(stop.as_str()) {
            if earliest.is_none_or(|e| pos < e) {
                earliest = Some(pos);
            }
        }
    }
    match earliest {
        Some(pos) => text[..pos].to_string(),
        None => text.to_string(),
    }
}

/// Sliding-window filter that emits text only once it can no longer be part of
/// a stop sequence. Holds back the last `max_stop_len - 1` bytes; when a stop
/// sequence is completed, the prefix before the match is flushed and the filter
/// latches as stopped.
struct StopFilter {
    stops: Vec<String>,
    hold: usize,
    buffer: String,
    stopped: bool,
}

impl StopFilter {
    fn new(stops: &[String]) -> Self {
        let stops: Vec<String> = stops.iter().filter(|s| !s.is_empty()).cloned().collect();
        let hold = stops
            .iter()
            .map(|s| s.len())
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        Self {
            stops,
            hold,
            buffer: String::new(),
            stopped: false,
        }
    }

    /// Push a chunk, returning the safe prefix to emit (if any).
    fn push(&mut self, chunk: &str) -> Option<String> {
        if self.stopped || chunk.is_empty() {
            return None;
        }
        self.buffer.push_str(chunk);

        let mut earliest: Option<usize> = None;
        for stop in &self.stops {
            if let Some(pos) = self.buffer.find(stop.as_str()) {
                if earliest.is_none_or(|e| pos < e) {
                    earliest = Some(pos);
                }
            }
        }
        if let Some(pos) = earliest {
            let prefix: String = self.buffer.drain(..pos).collect();
            self.stopped = true;
            self.buffer.clear();
            return if prefix.is_empty() {
                None
            } else {
                Some(prefix)
            };
        }

        // Flush everything that cannot be the start of a stop sequence, backed
        // off to a char boundary so `drain` never panics mid-codepoint.
        let mut flush = self.buffer.len().saturating_sub(self.hold);
        while flush > 0 && !self.buffer.is_char_boundary(flush) {
            flush -= 1;
        }
        if flush == 0 {
            return None;
        }
        let prefix: String = self.buffer.drain(..flush).collect();
        Some(prefix)
    }

    /// Flush any remaining held-back bytes at end of stream.
    fn finish(&mut self) -> Option<String> {
        if self.stopped || self.buffer.is_empty() {
            self.buffer.clear();
            return None;
        }
        Some(std::mem::take(&mut self.buffer))
    }

    fn is_stopped(&self) -> bool {
        self.stopped
    }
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
    crate::prompt::resolve_file_references(&mut full_messages, state.sessions.files());

    let mcp_tools = openai_tools_to_mcp(req.tools.as_deref(), req.tool_choice.as_ref());
    let session_key = extract_session_key(
        &headers,
        &[req.chat_id.as_deref(), prev_session_hint.as_deref()],
        req.metadata.as_ref(),
        req.user.as_deref(),
    );

    let mut prepared = state
        .sessions
        .prepare_turn(TurnInput {
            session_key,
            model: &req.model,
            messages: full_messages.clone(),
            mcp_tools,
            tool_choice: req.tool_choice.as_ref(),
            parallel_tool_calls: req.parallel_tool_calls,
            reasoning_effort: req.effective_reasoning_effort(),
            response_format: req.effective_response_format(),
        })
        .await?;

    let mcp_session_id = prepared.session.mcp_id().to_string();
    let response_id = new_response_id();

    // Register the response as active so `POST /v1/responses/{id}/cancel` can
    // abort the in-flight ACP prompt. The watcher exits once cancellation fires
    // or the sender is dropped (response unregistered).
    let mut cancel_rx = state
        .sessions
        .register_active_response(response_id.clone())
        .await;
    let cancel_sessions = Arc::clone(&state.sessions);
    let cancel_mcp_id = mcp_session_id.clone();
    // The watcher holds `cancel_rx` until cancellation fires or it is aborted;
    // the live streaming loop watches its own clone for clean `response.cancelled` handling.
    let stream_cancel_rx = cancel_rx.clone();
    let cancel_watcher = tokio::spawn(async move {
        loop {
            match cancel_rx.changed().await {
                Ok(()) if *cancel_rx.borrow_and_update() => {
                    cancel_sessions
                        .close_and_remove_session_with_archive(&cancel_mcp_id, true, true)
                        .await;
                    break;
                }
                Ok(()) => continue,
                Err(_) => break,
            }
        }
    });

    if req.stream {
        // Pre-flight: wait for the first substantive event before committing HTTP 200 OK
        // so immediate agent failures and quota-exhaustion errors return proper HTTP 429/5xx.
        let mut buffered_text = String::new();
        let mut buffered_reasoning = String::new();
        let mut buffered_tool_calls: Vec<ToolCallItem> = Vec::new();
        let mut suspecting_quota = false;
        let mut preflight_events: Vec<PromptEvent> = Vec::new();
        let mut preflight_finished = false;

        loop {
            let wait_dur = if suspecting_quota {
                Duration::from_secs(2)
            } else {
                prepared.step_timeout
            };

            let next_ev = match tokio::time::timeout(wait_dur, prepared.turn.event_rx.recv()).await
            {
                Ok(Some(ev)) => ev,
                Ok(None) => {
                    prepared.finish_prompt_cleanup(None, None).await;
                    cancel_watcher.abort();
                    state
                        .sessions
                        .unregister_active_response(&response_id)
                        .await;
                    return Err(ApiError::server_error(
                        "ACP prompt channel closed unexpectedly",
                    ));
                }
                Err(_) if suspecting_quota => {
                    // Timed out waiting for a quick finish after suspicious banner; stream what we have.
                    break;
                }
                Err(_) => {
                    cancel_watcher.abort();
                    state
                        .sessions
                        .unregister_active_response(&response_id)
                        .await;
                    return Err(ApiError::gateway_timeout(
                        "timed out waiting for ACP agent response",
                    ));
                }
            };

            match next_ev {
                PromptEvent::ReasoningDelta(chunk) => {
                    buffered_reasoning.push_str(&chunk);
                    preflight_events.push(PromptEvent::ReasoningDelta(chunk));
                    break;
                }
                PromptEvent::TextDelta(chunk) => {
                    buffered_text.push_str(&chunk);
                    let trimmed_start = buffered_text.trim_start();
                    if buffered_text.len() <= 600
                        && (trimmed_start.starts_with('\u{26a0}')
                            || quota_error_for_text(&buffered_text).is_some())
                    {
                        suspecting_quota = true;
                        preflight_events.push(PromptEvent::TextDelta(chunk));
                        continue;
                    }
                    preflight_events.push(PromptEvent::TextDelta(chunk));
                    break;
                }
                PromptEvent::ToolCall(first_call) => {
                    let mut extra_text = String::new();
                    let tool_calls = prepared
                        .coalesce_tool_calls(first_call, &mut extra_text)
                        .await;
                    if !extra_text.is_empty() {
                        buffered_text.push_str(&extra_text);
                        preflight_events.push(PromptEvent::TextDelta(extra_text));
                    }
                    buffered_tool_calls = tool_calls;
                    break;
                }
                PromptEvent::Usage(u) => {
                    prepared.turn.last_usage.merge(u);
                }
                PromptEvent::Finished(Err(err_msg)) => {
                    prepared.finish_prompt_cleanup(None, None).await;
                    cancel_watcher.abort();
                    state
                        .sessions
                        .unregister_active_response(&response_id)
                        .await;
                    return Err(classify_agent_error(&err_msg));
                }
                PromptEvent::Finished(Ok(_stop_reason)) => {
                    if let Some(followup) = prepared.trailing_followup.take() {
                        prepared.spawn_followup(followup);
                        buffered_text.clear();
                        buffered_reasoning.clear();
                        suspecting_quota = false;
                        continue;
                    }
                    if let Some(quota_err) = quota_error_for_text(&buffered_text) {
                        prepared.finish_prompt_cleanup(None, None).await;
                        cancel_watcher.abort();
                        state
                            .sessions
                            .unregister_active_response(&response_id)
                            .await;
                        return Err(quota_err);
                    }
                    // Finished with no output - fall through to stream the complete response
                    preflight_finished = true;
                    break;
                }
            }
        }

        // Stream live deltas while holding `PreparedTurn` inside the producer task.
        let (tx, rx) = mpsc::channel::<Bytes>(64);

        let stream_sessions = Arc::clone(&state.sessions);
        let stream_response_id = response_id.clone();
        let stream_mcp_session_id = mcp_session_id.clone();
        let stream_model = req.model.clone();
        let stream_chat_id = req.chat_id.clone().unwrap_or_default();
        let stream_full_messages = full_messages.clone();
        let stream_preflight_finished = preflight_finished;

        let mut cancel_watch = stream_cancel_rx;

        tokio::spawn(async move {
            // Emit response.created first
            let created_frame = format!(
                "event: response.created\ndata: {}\n\n",
                json!({
                    "type": "response.created",
                    "response": {
                        "id": stream_response_id,
                        "status": "in_progress",
                        "model": stream_model,
                    }
                })
            );
            if send_sse_chunk(&tx, &created_frame).await.is_err() {
                // Client disconnected before first frame
                prepared.finish_prompt_cleanup(None, None).await;
                cancel_watcher.abort();
                stream_sessions
                    .unregister_active_response(&stream_response_id)
                    .await;
                return;
            }

            let mut full_text = buffered_text;
            let mut reasoning_text = buffered_reasoning;
            let mut tool_calls = buffered_tool_calls;

            // Replay buffered pre-flight events
            for ev in preflight_events {
                match ev {
                    PromptEvent::TextDelta(chunk) => {
                        let delta_ev = json!({
                            "type": "response.output_text.delta",
                            "response_id": stream_response_id.clone(),
                            "output_index": 0,
                            "content_index": 0,
                            "delta": chunk,
                        });
                        if send_sse_chunk(
                            &tx,
                            &format!("event: response.output_text.delta\ndata: {delta_ev}\n\n"),
                        )
                        .await
                        .is_err()
                        {
                            prepared.finish_prompt_cleanup(None, None).await;
                            cancel_watcher.abort();
                            stream_sessions
                                .unregister_active_response(&stream_response_id)
                                .await;
                            return;
                        }
                    }
                    PromptEvent::ReasoningDelta(chunk) => {
                        let delta_ev = json!({
                            "type": "response.reasoning_summary_text.delta",
                            "response_id": stream_response_id.clone(),
                            "delta": chunk,
                        });
                        if send_sse_chunk(
                            &tx,
                            &format!(
                                "event: response.reasoning_summary_text.delta\ndata: {delta_ev}\n\n"
                            ),
                        )
                        .await
                        .is_err()
                        {
                            prepared.finish_prompt_cleanup(None, None).await;
                            cancel_watcher.abort();
                            stream_sessions
                                .unregister_active_response(&stream_response_id)
                                .await;
                            return;
                        }
                    }
                    _ => {}
                }
            }

            // Handle tool calls or completion already collected during pre-flight without
            // blocking on `event_rx` until `step_timeout`.
            let skip_live_loop = if !tool_calls.is_empty() {
                for (idx, tc) in tool_calls.iter().enumerate() {
                    let tc_ev = json!({
                        "type": "response.tool_call",
                        "index": idx,
                        "id": tc.id,
                        "call_id": tc.id,
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    });
                    if send_sse_chunk(
                        &tx,
                        &format!("event: response.tool_call\ndata: {tc_ev}\n\n"),
                    )
                    .await
                    .is_err()
                    {
                        prepared.finish_prompt_cleanup(None, None).await;
                        cancel_watcher.abort();
                        stream_sessions
                            .unregister_active_response(&stream_response_id)
                            .await;
                        return;
                    }
                }
                prepared.guard.disarm();
                true
            } else if stream_preflight_finished {
                prepared
                    .finish_prompt_cleanup(Some(&full_text), Some(&reasoning_text))
                    .await;
                true
            } else {
                false
            };

            // Read live from prepared
            if !skip_live_loop {
                loop {
                    let step_timeout = prepared.step_timeout;
                    let recv_res = tokio::select! {
                        () = tx.closed() => {
                            // Client disconnected mid-stream: drop `prepared` so `ActiveStepGuard` cancels ACP.
                            prepared.finish_prompt_cleanup(None, None).await;
                            cancel_watcher.abort();
                            stream_sessions
                                .unregister_active_response(&stream_response_id)
                                .await;
                            return;
                        }
                        // `POST /v1/responses/{id}/cancel` fired: finish cleanly with a
                        // cancelled response and drop `prepared` so `ActiveStepGuard`
                        // cancels the ACP turn.
                        r = cancel_watch.changed() => {
                            if r.is_ok() {
                                let usage = prepared.turn.last_usage;
                                let mut val = serde_json::to_value(new_response_with_id(
                                    stream_response_id.clone(),
                                    &stream_model,
                                    &full_text,
                                    &tool_calls,
                                    &stream_chat_id,
                                    usage,
                                    None,
                                ))
                                .unwrap_or_default();
                                attach_responses_reasoning(&mut val, &reasoning_text);
                                val["status"] = json!("cancelled");
                                val["incomplete_details"] = json!({ "reason": "cancelled" });
                                let mut recorded_transcript = stream_full_messages.clone();
                                recorded_transcript.push(NormalizedMessage::Assistant {
                                    text: full_text.clone(),
                                    tool_calls: tool_calls.clone(),
                                });
                                stream_sessions.remember_response_history(
                                    stream_response_id.clone(),
                                    Some(stream_mcp_session_id),
                                    recorded_transcript,
                                );
                                stream_sessions
                                    .store_response_object(stream_response_id.clone(), val.clone())
                                    .await;
                                let cancelled_ev = json!({
                                    "type": "response.cancelled",
                                    "response": val,
                                });
                                let _ = send_sse_chunk(
                                    &tx,
                                    &format!("event: response.cancelled\ndata: {cancelled_ev}\n\n"),
                                )
                                .await;
                            }
                            prepared.finish_prompt_cleanup(None, None).await;
                            cancel_watcher.abort();
                            stream_sessions
                                .unregister_active_response(&stream_response_id)
                                .await;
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
                            let delta_ev = json!({
                                "type": "response.output_text.delta",
                                "response_id": stream_response_id.clone(),
                                "output_index": 0,
                                "content_index": 0,
                                "delta": chunk,
                            });
                            if send_sse_chunk(
                                &tx,
                                &format!("event: response.output_text.delta\ndata: {delta_ev}\n\n"),
                            )
                            .await
                            .is_err()
                            {
                                prepared.finish_prompt_cleanup(None, None).await;
                                cancel_watcher.abort();
                                stream_sessions
                                    .unregister_active_response(&stream_response_id)
                                    .await;
                                return;
                            }
                        }
                        Ok(Some(PromptEvent::ReasoningDelta(chunk))) => {
                            if chunk.is_empty() {
                                continue;
                            }
                            reasoning_text.push_str(&chunk);
                            let delta_ev = json!({
                                "type": "response.reasoning_summary_text.delta",
                                "response_id": stream_response_id.clone(),
                                "delta": chunk,
                            });
                            if send_sse_chunk(
                                &tx,
                                &format!(
                                "event: response.reasoning_summary_text.delta\ndata: {delta_ev}\n\n"
                            ),
                            )
                            .await
                            .is_err()
                            {
                                prepared.finish_prompt_cleanup(None, None).await;
                                cancel_watcher.abort();
                                stream_sessions
                                    .unregister_active_response(&stream_response_id)
                                    .await;
                                return;
                            }
                        }
                        Ok(Some(PromptEvent::Usage(u))) => {
                            prepared.turn.last_usage.merge(u);
                        }
                        Ok(Some(PromptEvent::ToolCall(first_call))) => {
                            let mut extra_text = String::new();
                            let new_tool_calls = prepared
                                .coalesce_tool_calls(first_call, &mut extra_text)
                                .await;
                            if !extra_text.is_empty() {
                                full_text.push_str(&extra_text);
                                let delta_ev = json!({
                                    "type": "response.output_text.delta",
                                    "response_id": stream_response_id.clone(),
                                    "output_index": 0,
                                    "content_index": 0,
                                    "delta": extra_text,
                                });
                                if send_sse_chunk(
                                    &tx,
                                    &format!(
                                        "event: response.output_text.delta\ndata: {delta_ev}\n\n"
                                    ),
                                )
                                .await
                                .is_err()
                                {
                                    prepared.finish_prompt_cleanup(None, None).await;
                                    cancel_watcher.abort();
                                    stream_sessions
                                        .unregister_active_response(&stream_response_id)
                                        .await;
                                    return;
                                }
                            }

                            // Emit tool call events
                            for (idx, tc) in new_tool_calls.iter().enumerate() {
                                let tc_ev = json!({
                                    "type": "response.tool_call",
                                    "index": idx,
                                    "id": tc.id,
                                    "call_id": tc.id,
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                });
                                if send_sse_chunk(
                                    &tx,
                                    &format!("event: response.tool_call\ndata: {tc_ev}\n\n"),
                                )
                                .await
                                .is_err()
                                {
                                    prepared.finish_prompt_cleanup(None, None).await;
                                    cancel_watcher.abort();
                                    stream_sessions
                                        .unregister_active_response(&stream_response_id)
                                        .await;
                                    return;
                                }
                            }

                            tool_calls = new_tool_calls;
                            // Disarm guard BEFORE final chunks so the suspended session survives after stream EOF.
                            prepared.guard.disarm();
                            break;
                        }
                        Ok(Some(PromptEvent::Finished(Ok(_stop_reason)))) => {
                            if let Some(followup) = prepared.trailing_followup.take() {
                                prepared.spawn_followup(followup);
                                continue;
                            }
                            let usage = prepared.turn.last_usage;
                            prepared
                                .finish_prompt_cleanup(Some(&full_text), Some(&reasoning_text))
                                .await;

                            // Build final response
                            let mut val = serde_json::to_value(new_response_with_id(
                                stream_response_id.clone(),
                                &stream_model,
                                &full_text,
                                &tool_calls,
                                &stream_chat_id,
                                usage,
                                None,
                            ))
                            .unwrap_or_default();
                            attach_responses_reasoning(&mut val, &reasoning_text);

                            // Record history
                            let mut recorded_transcript = stream_full_messages.clone();
                            recorded_transcript.push(NormalizedMessage::Assistant {
                                text: full_text.clone(),
                                tool_calls: tool_calls.clone(),
                            });
                            stream_sessions.remember_response_history(
                                stream_response_id.clone(),
                                Some(stream_mcp_session_id),
                                recorded_transcript,
                            );
                            stream_sessions
                                .store_response_object(stream_response_id.clone(), val.clone())
                                .await;

                            let completed_ev = json!({
                                "type": "response.completed",
                                "response": val,
                            });
                            let _ = send_sse_chunk(
                                &tx,
                                &format!("event: response.completed\ndata: {completed_ev}\n\n"),
                            )
                            .await;
                            cancel_watcher.abort();
                            stream_sessions
                                .unregister_active_response(&stream_response_id)
                                .await;
                            return;
                        }
                        Ok(Some(PromptEvent::Finished(Err(err_msg)))) => {
                            prepared.finish_prompt_cleanup(None, None).await;
                            if full_text.is_empty() && reasoning_text.is_empty() {
                                let err_ev = json!({
                                    "type": "error",
                                    "error": {
                                        "message": err_msg,
                                        "type": "server_error",
                                    }
                                });
                                let _ = send_sse_chunk(
                                    &tx,
                                    &format!("event: error\ndata: {err_ev}\n\n"),
                                )
                                .await;
                            } else {
                                // Emit what we have as completed
                                let usage = prepared.turn.last_usage;
                                let mut val = serde_json::to_value(new_response_with_id(
                                    stream_response_id.clone(),
                                    &stream_model,
                                    &full_text,
                                    &tool_calls,
                                    &stream_chat_id,
                                    usage,
                                    None,
                                ))
                                .unwrap_or_default();
                                attach_responses_reasoning(&mut val, &reasoning_text);
                                let completed_ev = json!({
                                    "type": "response.completed",
                                    "response": val,
                                });
                                let _ = send_sse_chunk(
                                    &tx,
                                    &format!("event: response.completed\ndata: {completed_ev}\n\n"),
                                )
                                .await;
                            }
                            cancel_watcher.abort();
                            stream_sessions
                                .unregister_active_response(&stream_response_id)
                                .await;
                            return;
                        }
                        Ok(None) | Err(_) => {
                            // The pre-flight loop may have already consumed `Finished(Ok(_))`,
                            // closing the event channel before the live loop saw it. Emit the
                            // completed response so the stream always terminates with one.
                            if stream_preflight_finished {
                                prepared
                                    .finish_prompt_cleanup(Some(&full_text), Some(&reasoning_text))
                                    .await;
                                let usage = prepared.turn.last_usage;
                                let mut val = serde_json::to_value(new_response_with_id(
                                    stream_response_id.clone(),
                                    &stream_model,
                                    &full_text,
                                    &tool_calls,
                                    &stream_chat_id,
                                    usage,
                                    None,
                                ))
                                .unwrap_or_default();
                                attach_responses_reasoning(&mut val, &reasoning_text);
                                let mut recorded_transcript = stream_full_messages.clone();
                                recorded_transcript.push(NormalizedMessage::Assistant {
                                    text: full_text.clone(),
                                    tool_calls: tool_calls.clone(),
                                });
                                stream_sessions.remember_response_history(
                                    stream_response_id.clone(),
                                    Some(stream_mcp_session_id),
                                    recorded_transcript,
                                );
                                stream_sessions
                                    .store_response_object(stream_response_id.clone(), val.clone())
                                    .await;
                                let completed_ev = json!({
                                    "type": "response.completed",
                                    "response": val,
                                });
                                let _ = send_sse_chunk(
                                    &tx,
                                    &format!("event: response.completed\ndata: {completed_ev}\n\n"),
                                )
                                .await;
                            } else {
                                prepared.finish_prompt_cleanup(None, None).await;
                            }
                            cancel_watcher.abort();
                            stream_sessions
                                .unregister_active_response(&stream_response_id)
                                .await;
                            return;
                        }
                    }
                }
            }

            // If we broke out of the loop due to tool calls, finalize
            let usage = prepared.turn.last_usage;
            let mut val = serde_json::to_value(new_response_with_id(
                stream_response_id.clone(),
                &stream_model,
                &full_text,
                &tool_calls,
                &stream_chat_id,
                usage,
                None,
            ))
            .unwrap_or_default();
            attach_responses_reasoning(&mut val, &reasoning_text);

            let mut recorded_transcript = stream_full_messages.clone();
            recorded_transcript.push(NormalizedMessage::Assistant {
                text: full_text.clone(),
                tool_calls: tool_calls.clone(),
            });
            stream_sessions.remember_response_history(
                stream_response_id.clone(),
                Some(stream_mcp_session_id),
                recorded_transcript,
            );
            stream_sessions
                .store_response_object(stream_response_id.clone(), val.clone())
                .await;

            let completed_ev = json!({
                "type": "response.completed",
                "response": val,
            });
            let _ = send_sse_chunk(
                &tx,
                &format!("event: response.completed\ndata: {completed_ev}\n\n"),
            )
            .await;
            cancel_watcher.abort();
            stream_sessions
                .unregister_active_response(&stream_response_id)
                .await;
        });

        Ok(streaming_sse_response(rx))
    } else {
        // Select on completion vs cancellation so `POST /v1/responses/{id}/cancel`
        // aborts a non-streaming turn cleanly and returns a cancelled response.
        let mut cancel_watch = stream_cancel_rx;
        // Resolves when cancellation fires (or the sender is dropped, meaning the
        // response was unregistered externally — treat that as cancellation too so
        // we never wait forever). `prepared` stays untouched until this arm wins.
        let cancel_fired = async {
            loop {
                match cancel_watch.changed().await {
                    Ok(()) if *cancel_watch.borrow_and_update() => return true,
                    Ok(()) => continue,
                    Err(_) => return true,
                }
            }
        };
        let step_or_cancel = tokio::select! {
            res = prepared.collect_step() => Some(res),
            _ = cancel_fired => None,
        };
        cancel_watcher.abort();
        state
            .sessions
            .unregister_active_response(&response_id)
            .await;

        let step = match step_or_cancel {
            Some(Err(err)) => return Err(err),
            Some(Ok(step)) => step,
            None => {
                let mut body = serde_json::to_value(new_response_with_id(
                    response_id.clone(),
                    &req.model,
                    "",
                    &[],
                    req.chat_id.as_deref().unwrap_or(""),
                    Usage::default(),
                    None,
                ))
                .map_err(|e| {
                    ApiError::server_error(format!("failed to serialize response: {e}"))
                })?;
                body["status"] = json!("cancelled");
                body["incomplete_details"] = json!({ "reason": "cancelled" });
                state
                    .sessions
                    .store_response_object(response_id, body.clone())
                    .await;
                return Ok(Json(body).into_response());
            }
        };

        let (text, reasoning_text, tool_calls, usage) = match step {
            StepResult::ToolCalls {
                text,
                tool_calls,
                usage,
            } => (text, String::new(), tool_calls, usage),
            StepResult::Finished {
                text,
                reasoning_text,
                stop_reason: _,
                usage,
            } => (text, reasoning_text, Vec::new(), usage),
        };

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

        let mut body = serde_json::to_value(new_response_with_id(
            response_id.clone(),
            &req.model,
            &text,
            &tool_calls,
            req.chat_id.as_deref().unwrap_or(""),
            usage,
            None,
        ))
        .map_err(|e| ApiError::server_error(format!("failed to serialize response: {e}")))?;
        if !reasoning_text.is_empty() {
            attach_responses_reasoning(&mut body, &reasoning_text);
        }
        state
            .sessions
            .store_response_object(response_id, body.clone())
            .await;

        Ok(Json(body).into_response())
    }
}

// ---------- /v1/responses/{id} ----------

async fn get_response_handler(
    State(state): State<AppState>,
    Path(response_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    match state.sessions.get_response_object(&response_id).await {
        Some(obj) => Ok(Json(obj)),
        None => Err(ApiError::not_found(format!(
            "The response '{response_id}' was not found"
        ))),
    }
}

async fn delete_response_handler(
    State(state): State<AppState>,
    Path(response_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    if state.sessions.delete_response(&response_id).await {
        Ok(Json(json!({
            "id": response_id,
            "object": "response.deleted",
            "deleted": true,
        })))
    } else {
        Err(ApiError::not_found(format!(
            "The response '{response_id}' was not found"
        )))
    }
}

async fn cancel_response_handler(
    State(state): State<AppState>,
    Path(response_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    if state.sessions.cancel_active_response(&response_id).await {
        return Ok(Json(json!({
            "id": response_id,
            "object": "response",
            "status": "cancelled",
        })));
    }
    // Not in-flight: return the stored response object if one exists.
    match state.sessions.get_response_object(&response_id).await {
        Some(obj) => Ok(Json(obj)),
        None => Err(ApiError::not_found(format!(
            "The response '{response_id}' was not found"
        ))),
    }
}

// ---------- /v1/files ----------

async fn list_files_handler(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let files = state.sessions.files().list();
    Ok(Json(json!({
        "object": "list",
        "data": files.iter().map(|f| f.to_openai_json()).collect::<Vec<_>>(),
    })))
}

async fn upload_file_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| ApiError::bad_request("missing Content-Type header"))?;
    let (filename, mime_type, purpose, data) =
        parse_multipart_file(content_type, &body).map_err(ApiError::bad_request)?;
    let stored = state
        .sessions
        .files()
        .upload(filename, mime_type, purpose, &data);
    Ok(Json(stored.to_openai_json()))
}

async fn get_file_handler(
    State(state): State<AppState>,
    Path(file_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    match state.sessions.files().get(&file_id) {
        Some(file) => Ok(Json(file.to_openai_json())),
        None => Err(ApiError::not_found(format!(
            "The file '{file_id}' was not found"
        ))),
    }
}

async fn delete_file_handler(
    State(state): State<AppState>,
    Path(file_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    if state.sessions.files().delete(&file_id) {
        Ok(Json(json!({
            "id": file_id,
            "object": "file",
            "deleted": true,
        })))
    } else {
        Err(ApiError::not_found(format!(
            "The file '{file_id}' was not found"
        )))
    }
}

async fn get_file_content_handler(
    State(state): State<AppState>,
    Path(file_id): Path<String>,
) -> Result<Response, ApiError> {
    let file = state
        .sessions
        .files()
        .get(&file_id)
        .ok_or_else(|| ApiError::not_found(format!("The file '{file_id}' was not found")))?;
    let data = decode_base64(&file.base64_data).map_err(|e| {
        ApiError::server_error(format!("failed to decode content of file '{file_id}': {e}"))
    })?;
    let content_type = HeaderValue::from_str(&file.mime_type).map_err(|_| {
        ApiError::server_error(format!("invalid mime type stored for file '{file_id}'"))
    })?;
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, content_type);
    Ok((StatusCode::OK, headers, Bytes::from(data)).into_response())
}
