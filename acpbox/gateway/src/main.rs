//! ACPBox — OpenAI-compatible HTTP API gateway for the Google Antigravity ACP agent.
//!
//! Exposes OpenAI `/v1/models`, `/v1/chat/completions`, and `/v1/responses`
//! endpoints over `agy acp` stdio worker subprocesses, translating OpenAI
//! `tools` / `tool_calls` via a static per-worker MCP HTTP/SSE proxy.

use std::process::exit;

use acpbox_gateway::{app, config};

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let config = match config::Config::load() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("failed to load configuration: {e}");
            exit(2);
        }
    };

    if let Err(e) = app::run(config).await {
        eprintln!("fatal: {e}");
        exit(1);
    }
}
