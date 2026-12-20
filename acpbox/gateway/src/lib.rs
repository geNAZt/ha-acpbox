//! ACPBox — OpenAI-compatible HTTP API gateway for ACP agents with a
//! temporary session-bound MCP tool-calling proxy.

pub mod acp;
pub mod app;
pub mod config;
pub mod error;
pub mod files;
pub mod mcp;
pub mod openai;
pub mod prompt;
pub mod session;
pub mod session_store;
