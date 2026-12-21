//! Normalize OpenAI Chat Completions and Responses API inputs into canonical
//! conversation turns and ACP prompt content blocks.

use serde_json::{json, Value};

use crate::mcp::{
    audio_format_to_mime, forced_tool_name, infer_mime_type_from_filename, is_tool_choice_none,
    is_tool_choice_required, normalize_tool_arguments, parse_data_url, sanitize_resource_uri,
    McpToolResult, MCP_SERVER_NAME,
};
use crate::openai::{ToolCallFunction, ToolCallItem};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptAttachment {
    Image {
        mime_type: String,
        base64_data: String,
    },
    Audio {
        mime_type: String,
        base64_data: String,
    },
    File {
        filename: String,
        mime_type: String,
        base64_data: String,
    },
    /// Remote file referenced by an `http(s)` URL; rendered to the agent as
    /// an ACP `resource_link` content block instead of an inline blob.
    ResourceLink {
        uri: String,
        name: String,
        mime_type: Option<String>,
    },
    /// File referenced by an OpenAI `file_id`; resolved against the
    /// [`crate::files::FileStore`] before being sent to the agent.
    FileRef {
        file_id: String,
        filename: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalizedMessage {
    System(String),
    User {
        text: String,
        attachments: Vec<PromptAttachment>,
    },
    Assistant {
        text: String,
        tool_calls: Vec<ToolCallItem>,
    },
    Tool {
        tool_call_id: String,
        name: Option<String>,
        result: McpToolResult,
        text_summary: String,
    },
}

/// Normalize OpenAI `/v1/chat/completions` `messages` array.
pub fn normalize_chat_messages(messages: &[Value]) -> Vec<NormalizedMessage> {
    let mut out = Vec::with_capacity(messages.len());
    for msg in messages {
        if let Some(norm) = normalize_single_message(msg) {
            out.push(norm);
        }
    }
    out
}

/// Normalize OpenAI `/v1/responses` `instructions` + `input`.
pub fn normalize_responses_input(
    instructions: Option<&str>,
    input: Option<&Value>,
) -> Vec<NormalizedMessage> {
    let mut out = Vec::new();
    if let Some(inst) = instructions.map(str::trim).filter(|s| !s.is_empty()) {
        out.push(NormalizedMessage::System(inst.to_string()));
    }

    match input {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => {
            out.push(NormalizedMessage::User {
                text: s.clone(),
                attachments: Vec::new(),
            });
        }
        Some(Value::Array(items)) => {
            for item in items {
                let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
                match item_type {
                    "function_call_output" => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("tool_call_id"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let output_val = item.get("output").or_else(|| item.get("content"));
                        let is_error = item
                            .get("is_error")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let result = McpToolResult::from_openai_content(output_val, is_error);
                        let text_summary = extract_text_and_attachments(output_val).0;
                        out.push(NormalizedMessage::Tool {
                            tool_call_id: call_id,
                            name: item.get("name").and_then(Value::as_str).map(String::from),
                            result,
                            text_summary,
                        });
                    }
                    "function_call" => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let arguments = normalize_tool_arguments(item.get("arguments"));
                        out.push(NormalizedMessage::Assistant {
                            text: String::new(),
                            tool_calls: vec![ToolCallItem {
                                id: call_id,
                                kind: "function".into(),
                                function: ToolCallFunction { name, arguments },
                            }],
                        });
                    }
                    "input_text" | "text" => {
                        if let Some(t) = item.get("text").and_then(Value::as_str) {
                            out.push(NormalizedMessage::User {
                                text: t.to_string(),
                                attachments: Vec::new(),
                            });
                        }
                    }
                    // Top-level Responses API attachment items: extract them so
                    // embedded blobs survive instead of falling through to the
                    // JSON-string fallback.
                    "input_image" | "input_file" | "file" | "input_audio" => {
                        let (text, attachments) =
                            extract_text_and_attachments(Some(&Value::Array(vec![item.clone()])));
                        out.push(NormalizedMessage::User { text, attachments });
                    }
                    _ => {
                        if let Some(norm) = normalize_single_message(item) {
                            out.push(norm);
                        } else {
                            out.push(NormalizedMessage::User {
                                text: item.to_string(),
                                attachments: Vec::new(),
                            });
                        }
                    }
                }
            }
        }
        Some(other) => {
            out.push(NormalizedMessage::User {
                text: other.to_string(),
                attachments: Vec::new(),
            });
        }
    }

    out
}

fn normalize_single_message(msg: &Value) -> Option<NormalizedMessage> {
    let role = msg.get("role").and_then(Value::as_str)?;
    match role {
        "system" | "developer" => {
            let (text, _) = extract_text_and_attachments(msg.get("content"));
            Some(NormalizedMessage::System(text))
        }
        "user" => {
            let (text, attachments) = extract_text_and_attachments(msg.get("content"));
            Some(NormalizedMessage::User { text, attachments })
        }
        "assistant" => {
            let (text, _) = extract_text_and_attachments(msg.get("content"));
            let mut tool_calls = Vec::new();
            if let Some(arr) = msg.get("tool_calls").and_then(Value::as_array) {
                for tc in arr {
                    let id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let fn_obj = tc.get("function").unwrap_or(tc);
                    let name = fn_obj
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let arguments = normalize_tool_arguments(fn_obj.get("arguments"));
                    tool_calls.push(ToolCallItem {
                        id,
                        kind: "function".into(),
                        function: ToolCallFunction { name, arguments },
                    });
                }
            } else if let Some(fc) = msg.get("function_call").and_then(Value::as_object) {
                let name = fc
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let arguments = normalize_tool_arguments(fc.get("arguments"));
                tool_calls.push(ToolCallItem {
                    id: name.clone(),
                    kind: "function".into(),
                    function: ToolCallFunction { name, arguments },
                });
            }
            Some(NormalizedMessage::Assistant { text, tool_calls })
        }
        "tool" | "function" => {
            let tool_call_id = msg
                .get("tool_call_id")
                .or_else(|| msg.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let name = msg.get("name").and_then(Value::as_str).map(String::from);
            let is_error = msg
                .get("is_error")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let content = msg.get("content");
            let result = McpToolResult::from_openai_content(content, is_error);
            let (text_summary, _) = extract_text_and_attachments(content);
            Some(NormalizedMessage::Tool {
                tool_call_id,
                name,
                result,
                text_summary,
            })
        }
        other => {
            let (text, attachments) = extract_text_and_attachments(msg.get("content"));
            Some(NormalizedMessage::User {
                text: format!("[{other}] {text}"),
                attachments,
            })
        }
    }
}

fn extract_text_and_attachments(content: Option<&Value>) -> (String, Vec<PromptAttachment>) {
    match content {
        None | Some(Value::Null) => (String::new(), Vec::new()),
        Some(Value::String(s)) => (s.clone(), Vec::new()),
        Some(Value::Array(items)) => {
            let mut texts = Vec::new();
            let mut attachments = Vec::new();
            for item in items {
                let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = item.get("text").and_then(Value::as_str) {
                            texts.push(t.to_string());
                        }
                    }
                    "image_url" | "input_image" => {
                        let url = item
                            .get("image_url")
                            .and_then(|u| u.get("url").or(Some(u)))
                            .and_then(Value::as_str)
                            .or_else(|| item.get("image_url").and_then(Value::as_str));
                        if let Some((mime_type, base64_data)) = url.and_then(parse_data_url) {
                            attachments.push(PromptAttachment::Image {
                                mime_type,
                                base64_data,
                            });
                        } else if let Some(u) = url {
                            if is_http_url(u) {
                                attachments.push(PromptAttachment::ResourceLink {
                                    uri: u.to_string(),
                                    name: url_basename(u),
                                    mime_type: Some(infer_mime_type_from_filename(u).to_string())
                                        .filter(|m| m != "application/octet-stream"),
                                });
                            } else {
                                texts.push(format!("[image: {u}]"));
                            }
                        }
                    }
                    "file" | "input_file" => {
                        let file_obj = item.get("file").filter(|v| v.is_object()).unwrap_or(item);
                        let filename = file_obj
                            .get("filename")
                            .or_else(|| file_obj.get("name"))
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty());
                        let file_data = file_obj
                            .get("file_data")
                            .or_else(|| file_obj.get("data"))
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty());
                        if let Some(fd) = file_data {
                            if let Some((mut mime, b64)) = parse_data_url(fd) {
                                if mime == "application/octet-stream" {
                                    if let Some(name) = filename {
                                        mime = infer_mime_type_from_filename(name).to_string();
                                    }
                                }
                                let name = filename
                                    .map(str::to_string)
                                    .unwrap_or_else(|| default_filename_for_mime(&mime));
                                attachments.push(PromptAttachment::File {
                                    filename: name,
                                    mime_type: mime,
                                    base64_data: b64,
                                });
                            } else {
                                let name = filename.unwrap_or("attachment").to_string();
                                let mime = infer_mime_type_from_filename(&name).to_string();
                                attachments.push(PromptAttachment::File {
                                    filename: name,
                                    mime_type: mime,
                                    base64_data: fd.to_string(),
                                });
                            }
                        } else {
                            let file_url = file_obj
                                .get("file_url")
                                .or_else(|| file_obj.get("url"))
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty());
                            let file_id = file_obj
                                .get("file_id")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty());
                            match (filename, file_url, file_id) {
                                (_, Some(u), _) if is_http_url(u) => {
                                    let name = filename
                                        .map(str::to_string)
                                        .unwrap_or_else(|| url_basename(u));
                                    attachments.push(PromptAttachment::ResourceLink {
                                        uri: u.to_string(),
                                        name: name.clone(),
                                        mime_type: Some(
                                            infer_mime_type_from_filename(&name).to_string(),
                                        )
                                        .filter(|m| m != "application/octet-stream"),
                                    });
                                }
                                (Some(name), Some(u), _) => {
                                    texts.push(format!("[file: {name} ({u})]"))
                                }
                                (_, None, Some(id)) => {
                                    attachments.push(PromptAttachment::FileRef {
                                        file_id: id.to_string(),
                                        filename: filename.map(str::to_string),
                                    });
                                }
                                (Some(name), None, None) => texts.push(format!("[file: {name}]")),
                                _ => texts.push("[file]".to_string()),
                            }
                        }
                    }
                    "input_audio" => {
                        let audio_obj = item
                            .get("input_audio")
                            .filter(|v| v.is_object())
                            .unwrap_or(item);
                        let data = audio_obj
                            .get("data")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty());
                        if let Some(d) = data {
                            let (mime_type, base64_data) =
                                if let Some((mime, b64)) = parse_data_url(d) {
                                    (mime, b64)
                                } else {
                                    let format = audio_obj
                                        .get("format")
                                        .and_then(Value::as_str)
                                        .unwrap_or("wav");
                                    (audio_format_to_mime(format), d.to_string())
                                };
                            attachments.push(PromptAttachment::Audio {
                                mime_type,
                                base64_data,
                            });
                        } else {
                            texts.push("[input_audio]".to_string());
                        }
                    }
                    _ => {
                        if let Some(t) = item.get("text").and_then(Value::as_str) {
                            texts.push(t.to_string());
                        } else {
                            texts.push(format!(
                                "[{}]",
                                if kind.is_empty() { "content" } else { kind }
                            ));
                        }
                    }
                }
            }
            (texts.join("\n"), attachments)
        }
        Some(other) => (other.to_string(), Vec::new()),
    }
}

/// Fallback filename for an attachment with no caller-provided name.
fn default_filename_for_mime(mime: &str) -> String {
    match mime {
        "application/pdf" => "attachment.pdf".to_string(),
        _ => "attachment".to_string(),
    }
}

fn is_http_url(s: &str) -> bool {
    s.starts_with("http://") || s.starts_with("https://")
}

/// Last path segment of a URL (query/fragment stripped), used as the display
/// name for remote resource links.
fn url_basename(url: &str) -> String {
    let without_query = url.split(['?', '#']).next().unwrap_or(url);
    let last = without_query
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("");
    if last.is_empty() {
        "attachment".to_string()
    } else {
        last.to_string()
    }
}

// ---------- Canonical Fingerprinting for Multi-Turn Session Matching ----------

pub fn fingerprint_message(msg: &NormalizedMessage) -> String {
    match msg {
        NormalizedMessage::System(s) => format!("sys:{}", s.trim()),
        NormalizedMessage::User { text, attachments } => {
            let images = attachments
                .iter()
                .filter(|a| matches!(a, PromptAttachment::Image { .. }))
                .count();
            let audio = attachments
                .iter()
                .filter(|a| matches!(a, PromptAttachment::Audio { .. }))
                .count();
            let files = attachments
                .iter()
                .filter(|a| matches!(a, PromptAttachment::File { .. }))
                .count();
            let links = attachments
                .iter()
                .filter(|a| matches!(a, PromptAttachment::ResourceLink { .. }))
                .count();
            let refs = attachments
                .iter()
                .filter(|a| matches!(a, PromptAttachment::FileRef { .. }))
                .count();
            format!(
                "usr:{}:att={}:img={images}:aud={audio}:file={files}:link={links}:ref={refs}",
                text.trim(),
                attachments.len()
            )
        }
        NormalizedMessage::Assistant { text, tool_calls } => {
            let tcs: Vec<String> = tool_calls
                .iter()
                .map(|tc| format!("{}:{}", tc.id, tc.function.name))
                .collect();
            format!("ast:{}:tc={}", text.trim(), tcs.join(","))
        }
        NormalizedMessage::Tool {
            tool_call_id,
            text_summary,
            ..
        } => format!("tool:{}:{}", tool_call_id, text_summary.trim()),
    }
}

pub fn fingerprint_messages(messages: &[NormalizedMessage]) -> Vec<String> {
    messages.iter().map(fingerprint_message).collect()
}

pub fn fingerprint_assistant_reply(text: &str, tool_calls: &[ToolCallItem]) -> String {
    fingerprint_message(&NormalizedMessage::Assistant {
        text: text.to_string(),
        tool_calls: tool_calls.to_vec(),
    })
}

fn strip_reasoning_wrapper(text: &str) -> &str {
    let trimmed = text.trim();
    for (open, close) in [
        ("<think>", "</think>"),
        ("<thinking>", "</thinking>"),
        ("<thought>", "</thought>"),
    ] {
        if let Some(inner) = trimmed
            .strip_prefix(open)
            .and_then(|rest| rest.strip_suffix(close))
        {
            return inner.trim();
        }
    }
    trimmed
}

/// Compare a single committed assistant fingerprint against an incoming
/// assistant fingerprint, allowing clients that fold `reasoning_content` back
/// into assistant `content` (e.g. prepending thinking text, wrapping it in
/// `<think>...</think>`, or promoting reasoning-only replies).
pub fn assistant_fingerprint_matches(
    committed_fp: &str,
    incoming_fp: &str,
    committed_reasoning: Option<&str>,
) -> bool {
    if incoming_fp == committed_fp {
        return true;
    }
    let Some(reasoning) = committed_reasoning
        .map(str::trim)
        .filter(|r| !r.is_empty())
    else {
        return false;
    };
    let Some(committed_rest) = committed_fp.strip_prefix("ast:") else {
        return false;
    };
    let Some(incoming_rest) = incoming_fp.strip_prefix("ast:") else {
        return false;
    };
    let Some((committed_body, committed_tc)) = committed_rest.rsplit_once(":tc=") else {
        return false;
    };
    let Some((incoming_body, incoming_tc)) = incoming_rest.rsplit_once(":tc=") else {
        return false;
    };
    if committed_tc != incoming_tc {
        return false;
    }
    if committed_body.is_empty() {
        return strip_reasoning_wrapper(incoming_body) == reasoning;
    }
    let Some(prefix) = incoming_body.strip_suffix(committed_body) else {
        return false;
    };
    if prefix.is_empty() {
        return false;
    }
    let prefix_has_boundary = prefix.chars().last().is_some_and(char::is_whitespace)
        || prefix.trim_end().ends_with('>');
    if !prefix_has_boundary {
        return false;
    }
    strip_reasoning_wrapper(prefix) == reasoning
}

/// Match a committed conversation prefix against an incoming request's
/// fingerprints, ignoring changes in leading `sys:` system prompts (clients
/// like Zed regenerate `messages[0]` when profiles switch, `AGENTS.md`/skills
/// change, or the date rolls over) and tolerating `last_assistant_reasoning`
/// folded into the final committed assistant message.
///
/// Requires at least one non-system message in `committed` and strictly more
/// non-system messages in `incoming`. Returns the index in `incoming` where
/// the uncommitted delta begins.
pub fn match_committed_prefix(
    committed: &[String],
    incoming: &[String],
    last_assistant_reasoning: Option<&str>,
) -> Option<usize> {
    let committed_start = committed.iter().position(|fp| !fp.starts_with("sys:"))?;
    let incoming_start = incoming.iter().position(|fp| !fp.starts_with("sys:"))?;

    let c_conv = &committed[committed_start..];
    let i_conv = &incoming[incoming_start..];
    if c_conv.is_empty() || i_conv.len() <= c_conv.len() {
        return None;
    }
    let last_idx = c_conv.len() - 1;
    if last_idx > 0 && i_conv[..last_idx] != c_conv[..last_idx] {
        return None;
    }
    if !assistant_fingerprint_matches(
        &c_conv[last_idx],
        &i_conv[last_idx],
        last_assistant_reasoning,
    ) {
        return None;
    }
    Some(incoming_start + c_conv.len())
}

/// Match a suspended tool-turn's prefix against an incoming request (allowing
/// exact-length retries as well as longer follow-ups), ignoring changes in
/// leading `sys:` system prompts. Returns the index in `incoming` where any
/// new delta messages begin (`incoming.len()` for an exact retry).
pub fn match_suspended_prefix(suspended: &[String], incoming: &[String]) -> Option<usize> {
    let suspended_start = suspended.iter().position(|fp| !fp.starts_with("sys:"))?;
    let incoming_start = incoming.iter().position(|fp| !fp.starts_with("sys:"))?;

    let s_conv = &suspended[suspended_start..];
    let i_conv = &incoming[incoming_start..];
    if s_conv.is_empty() || i_conv.len() < s_conv.len() {
        return None;
    }
    if i_conv[..s_conv.len()] != s_conv[..] {
        return None;
    }
    Some(incoming_start + s_conv.len())
}

/// Check whether `committed` is a strict prefix of `incoming`, ignoring leading
/// `sys:` changes and tolerating clients that include `last_assistant_reasoning`
/// in the final committed assistant message.
pub fn fingerprints_match_prefix(
    committed: &[String],
    incoming: &[String],
    last_assistant_reasoning: Option<&str>,
) -> bool {
    match_committed_prefix(committed, incoming, last_assistant_reasoning).is_some()
}

/// Safe UTF-8 byte budget for the text blocks of a single ACP `session/prompt`.
///
/// AGY hard-truncates combined `USER_INPUT` at 192,000 UTF-8 bytes (including
/// its `<USER_REQUEST>` / `<ADDITIONAL_METADATA>` envelope), silently dropping
/// the tail — including the latest user message. Staying under 190,000 bytes
/// leaves 2,000 bytes of headroom for the envelope and block separators.
pub const MAX_ACP_PROMPT_TEXT_BYTES: usize = 190_000;

/// Compute the total UTF-8 byte length of `"text"` content blocks in an ACP
/// `session/prompt` payload (including a conservative 2-byte inter-block
/// separator between adjacent text blocks).
pub fn acp_prompt_text_bytes(blocks: &[Value]) -> usize {
    let mut total = 0usize;
    let mut text_blocks = 0usize;
    for block in blocks {
        if block.get("type").and_then(Value::as_str) == Some("text") {
            if let Some(text) = block.get("text").and_then(Value::as_str) {
                if text_blocks > 0 {
                    total = total.saturating_add(2);
                }
                total = total.saturating_add(text.len());
                text_blocks += 1;
            }
        }
    }
    total
}

// ---------- ACP Prompt Block Construction ----------

fn text_block(text: impl Into<String>) -> Value {
    json!({"type": "text", "text": text.into()})
}

fn attachment_block(att: &PromptAttachment) -> Value {
    match att {
        PromptAttachment::Image {
            mime_type,
            base64_data,
        } => json!({
            "type": "image",
            "mimeType": mime_type,
            "data": base64_data,
        }),
        PromptAttachment::Audio {
            mime_type,
            base64_data,
        } => json!({
            "type": "audio",
            "mimeType": mime_type,
            "data": base64_data,
        }),
        PromptAttachment::File {
            filename,
            mime_type,
            base64_data,
        } => json!({
            "type": "resource",
            "resource": {
                "uri": sanitize_resource_uri(filename),
                "mimeType": mime_type,
                "blob": base64_data,
            },
        }),
        PromptAttachment::ResourceLink {
            uri,
            name,
            mime_type,
        } => {
            let mut block = json!({
                "type": "resource_link",
                "uri": uri,
                "name": name,
            });
            if let Some(m) = mime_type {
                block["mimeType"] = json!(m);
            }
            block
        }
        // Unresolved file references degrade to a readable text note.
        PromptAttachment::FileRef { file_id, filename } => text_block(format!(
            "[file: {}]",
            filename.as_deref().unwrap_or(file_id)
        )),
    }
}

/// Resolve [`PromptAttachment::FileRef`] entries against the uploaded-file
/// store. FileRefs without a stored file are left untouched and render as a
/// readable text note.
pub fn resolve_file_references(
    messages: &mut [NormalizedMessage],
    files: &crate::files::FileStore,
) {
    for msg in messages {
        if let NormalizedMessage::User { attachments, .. } = msg {
            for att in attachments.iter_mut() {
                if let PromptAttachment::FileRef { file_id, filename } = att {
                    if let Some(stored) = files.get(file_id) {
                        *att = PromptAttachment::File {
                            filename: filename.clone().unwrap_or(stored.filename),
                            mime_type: stored.mime_type,
                            base64_data: stored.base64_data,
                        };
                    }
                }
            }
        }
    }
}

fn build_mcp_directive(
    with_mcp_tools: bool,
    tool_choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
) -> Option<String> {
    if !with_mcp_tools {
        if is_tool_choice_none(tool_choice) {
            return Some(
                "Tool choice is \"none\" for this turn: do NOT invoke any tools; respond directly with text."
                    .to_string(),
            );
        }
        return None;
    }

    let mut lines = vec![format!(
        "Caller-provided tools are available via the \"{MCP_SERVER_NAME}\" MCP server. \
         Whenever a tool is needed, invoke the matching tool from \"{MCP_SERVER_NAME}\" directly. \
         Do NOT use built-in local workspace, filesystem, terminal, or schedule/timer tools—the caller's \
         environment is remote and only accessible through \"{MCP_SERVER_NAME}\"."
    )];

    if parallel_tool_calls == Some(false) {
        lines.push("Invoke at most one tool at a time (do not make parallel tool calls).".into());
    }
    if is_tool_choice_required(tool_choice) {
        lines.push(format!(
            "Tool choice is \"required\": you MUST invoke at least one tool from \"{MCP_SERVER_NAME}\" before giving a final answer."
        ));
    } else if let Some(forced) = forced_tool_name(tool_choice) {
        lines.push(format!(
            "Tool choice forces \"{forced}\": you MUST invoke \"{forced}\" from \"{MCP_SERVER_NAME}\" on this turn."
        ));
    }

    Some(lines.join("\n"))
}

/// Render a `response_format` directive (`json_object` / `json_schema`) into
/// an instruction string for the agent. Returns `None` for `"text"`, `null`,
/// or anything unrecognized.
pub fn render_response_format_directive(response_format: Option<&Value>) -> Option<String> {
    let rf = response_format?;
    match rf.get("type").and_then(Value::as_str).map(str::trim) {
        Some("json_object") => Some(
            "Respond with ONLY a single valid JSON object. Do not wrap the response in \
             markdown code fences, and do not include any prose, explanations, or text \
             outside the JSON object."
                .to_string(),
        ),
        Some("json_schema") => {
            // Chat Completions shape: {"type": "json_schema", "json_schema": {...}}
            // Responses API `text.format` shape: {"type": "json_schema", ...flat...}
            let inner = rf
                .get("json_schema")
                .filter(|v| v.is_object())
                .unwrap_or(rf);
            let name = inner
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let description = inner
                .get("description")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let mut lines = vec![
                "Respond with ONLY valid JSON that strictly matches the following JSON \
                 schema. Output the JSON directly (pretty-printed or compact is fine) \
                 without markdown code fences, prose, or any other text."
                    .to_string(),
            ];
            if let Some(n) = name {
                lines.push(format!("Schema name: {n}"));
            }
            if let Some(d) = description {
                lines.push(format!("Schema description: {d}"));
            }
            if let Some(schema) = inner.get("schema") {
                lines.push(format!("JSON schema:\n{schema}"));
            }
            Some(lines.join("\n"))
        }
        _ => None,
    }
}

/// Short human-readable notes for attachments, e.g. for history transcripts.
fn summarize_attachments(attachments: &[PromptAttachment]) -> Vec<String> {
    let mut notes = Vec::new();
    let images = attachments
        .iter()
        .filter(|a| matches!(a, PromptAttachment::Image { .. }))
        .count();
    if images > 0 {
        notes.push(format!("[attached {images} image(s)]"));
    }
    let files: Vec<&str> = attachments
        .iter()
        .filter_map(|a| match a {
            PromptAttachment::File { filename, .. } => Some(filename.as_str()),
            _ => None,
        })
        .collect();
    if !files.is_empty() {
        notes.push(format!("[attached file(s): {}]", files.join(", ")));
    }
    let links: Vec<&str> = attachments
        .iter()
        .filter_map(|a| match a {
            PromptAttachment::ResourceLink { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    if !links.is_empty() {
        notes.push(format!("[linked resource(s): {}]", links.join(", ")));
    }
    let refs: Vec<String> = attachments
        .iter()
        .filter_map(|a| match a {
            PromptAttachment::FileRef { file_id, filename } => {
                Some(filename.clone().unwrap_or_else(|| file_id.clone()))
            }
            _ => None,
        })
        .collect();
    if !refs.is_empty() {
        notes.push(format!("[referenced file(s): {}]", refs.join(", ")));
    }
    let audio = attachments
        .iter()
        .filter(|a| matches!(a, PromptAttachment::Audio { .. }))
        .count();
    if audio > 0 {
        notes.push(format!("[attached {audio} audio clip(s)]"));
    }
    notes
}

fn render_transcript_entry(msg: &NormalizedMessage) -> Option<String> {
    match msg {
        NormalizedMessage::System(_) => None,
        NormalizedMessage::User { text, attachments } => {
            let mut s = String::from("[user]\n");
            if !text.trim().is_empty() {
                s.push_str(text.trim());
            }
            let notes = summarize_attachments(attachments);
            if !notes.is_empty() {
                if !text.trim().is_empty() {
                    s.push('\n');
                }
                s.push_str(&notes.join("\n"));
            }
            Some(s)
        }
        NormalizedMessage::Assistant { text, tool_calls } => {
            let mut parts = Vec::new();
            if !text.trim().is_empty() {
                parts.push(text.trim().to_string());
            }
            for tc in tool_calls {
                parts.push(format!(
                    "[called tool \"{}\" (id: {}) with arguments: {}]",
                    tc.function.name, tc.id, tc.function.arguments
                ));
            }
            if parts.is_empty() {
                None
            } else {
                Some(format!("[assistant]\n{}", parts.join("\n")))
            }
        }
        NormalizedMessage::Tool {
            tool_call_id,
            name,
            text_summary,
            ..
        } => {
            let label = match (name.as_deref(), tool_call_id.is_empty()) {
                (Some(n), false) => format!("[tool \"{n}\" (id: {tool_call_id}) result]"),
                (Some(n), true) => format!("[tool \"{n}\" result]"),
                (None, false) => format!("[tool (id: {tool_call_id}) result]"),
                (None, true) => "[tool result]".to_string(),
            };
            Some(format!("{label}\n{}", text_summary.trim()))
        }
    }
}

/// Build ACP prompt blocks for the initial `session/prompt` of a newly created ACP session.
pub fn build_initial_acp_blocks(
    messages: &[NormalizedMessage],
    with_mcp_tools: bool,
    tool_choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
) -> Vec<Value> {
    build_initial_acp_blocks_with_options(
        messages,
        with_mcp_tools,
        tool_choice,
        parallel_tool_calls,
        None,
        false,
    )
}

/// Combine all system messages, the MCP directive, and the `response_format`
/// directive into a single native system prompt (e.g. for `session/new`
/// `_meta.antigravity.systemPrompt.append`). Returns `None` when there is
/// nothing to append.
pub fn build_native_system_prompt(
    messages: &[NormalizedMessage],
    with_mcp_tools: bool,
    tool_choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
    response_format: Option<&Value>,
) -> Option<String> {
    let mut parts: Vec<String> = messages
        .iter()
        .filter_map(|m| match m {
            NormalizedMessage::System(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
            _ => None,
        })
        .collect();
    if let Some(directive) = build_mcp_directive(with_mcp_tools, tool_choice, parallel_tool_calls) {
        parts.push(directive);
    }
    if let Some(directive) = render_response_format_directive(response_format) {
        parts.push(directive);
    }
    let trimmed = parts.join("\n\n").trim().to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// Like [`build_initial_acp_blocks`], but additionally renders the
/// `response_format` directive inside `<system_instructions>`, and can skip
/// that block entirely when the system prompt was already delivered via
/// `session/new` `_meta.antigravity.systemPrompt.append`.
pub fn build_initial_acp_blocks_with_options(
    messages: &[NormalizedMessage],
    with_mcp_tools: bool,
    tool_choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
    response_format: Option<&Value>,
    skip_initial_system_block: bool,
) -> Vec<Value> {
    let mut blocks = Vec::new();

    if !skip_initial_system_block {
        let mut sys_parts: Vec<String> = messages
            .iter()
            .filter_map(|m| match m {
                NormalizedMessage::System(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                _ => None,
            })
            .collect();

        if let Some(directive) =
            build_mcp_directive(with_mcp_tools, tool_choice, parallel_tool_calls)
        {
            sys_parts.push(directive);
        }
        if let Some(directive) = render_response_format_directive(response_format) {
            sys_parts.push(directive);
        }

        if !sys_parts.is_empty() {
            blocks.push(text_block(format!(
                "<system_instructions>\n{}\n</system_instructions>",
                sys_parts.join("\n\n")
            )));
        }
    }

    let non_system: Vec<&NormalizedMessage> = messages
        .iter()
        .filter(|m| !matches!(m, NormalizedMessage::System(_)))
        .collect();

    match non_system.as_slice() {
        [] => {
            blocks.push(text_block(" "));
        }
        [NormalizedMessage::User { text, attachments }] => {
            for att in attachments {
                blocks.push(attachment_block(att));
            }
            if !text.is_empty() || attachments.is_empty() {
                blocks.push(text_block(text.clone()));
            }
        }
        many => {
            if let Some((NormalizedMessage::User { text, attachments }, prior)) = many.split_last()
            {
                let history: Vec<String> = prior
                    .iter()
                    .filter_map(|m| render_transcript_entry(m))
                    .collect();
                if !history.is_empty() {
                    blocks.push(text_block(format!(
                        "<conversation_history>\n{}\n</conversation_history>",
                        history.join("\n\n")
                    )));
                }
                for att in attachments {
                    blocks.push(attachment_block(att));
                }
                if !text.is_empty() || attachments.is_empty() {
                    blocks.push(text_block(text.clone()));
                }
            } else {
                let history: Vec<String> = many
                    .iter()
                    .filter_map(|m| render_transcript_entry(m))
                    .collect();
                if !history.is_empty() {
                    blocks.push(text_block(format!(
                        "<conversation_history>\n{}\n</conversation_history>\n\nContinue the assistant response based on the conversation and tool results above.",
                        history.join("\n\n")
                    )));
                }
            }
        }
    }

    if blocks.is_empty() {
        blocks.push(text_block(" "));
    }
    blocks
}

/// Build ACP prompt blocks for a follow-up turn (`messages[committed_len..]`) on
/// an existing idle ACP session.
pub fn build_delta_acp_blocks(
    delta: &[NormalizedMessage],
    with_mcp_tools: bool,
    tool_choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
) -> Vec<Value> {
    build_delta_acp_blocks_with_options(
        delta,
        with_mcp_tools,
        tool_choice,
        parallel_tool_calls,
        None,
    )
}

/// Like [`build_delta_acp_blocks`], but additionally renders the
/// `response_format` directive inside the delta `<system_instructions>` block
/// when present.
pub fn build_delta_acp_blocks_with_options(
    delta: &[NormalizedMessage],
    with_mcp_tools: bool,
    tool_choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
    response_format: Option<&Value>,
) -> Vec<Value> {
    build_delta_acp_blocks_with_tool_transition(
        delta,
        with_mcp_tools,
        with_mcp_tools,
        tool_choice,
        parallel_tool_calls,
        response_format,
    )
}

/// Like [`build_delta_acp_blocks_with_options`], but also handles transitions
/// where a continued/restored session switches between tool-enabled and
/// tool-less turns (e.g. Zed Write <-> Ask profile switches).
pub fn build_delta_acp_blocks_with_tool_transition(
    delta: &[NormalizedMessage],
    prev_had_mcp_tools: bool,
    with_mcp_tools: bool,
    tool_choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
    response_format: Option<&Value>,
) -> Vec<Value> {
    let mut blocks = Vec::new();

    let mut extra_directives = Vec::new();
    for m in delta {
        if let NormalizedMessage::System(s) = m {
            if !s.trim().is_empty() {
                extra_directives.push(s.trim().to_string());
            }
        }
    }
    let tools_disabled = prev_had_mcp_tools && !with_mcp_tools;
    let tools_enabled = !prev_had_mcp_tools && with_mcp_tools;
    let none_choice = json!("none");
    let effective_tool_choice = if tools_disabled && tool_choice.is_none() {
        Some(&none_choice)
    } else {
        tool_choice
    };
    if tools_disabled
        || tools_enabled
        || is_tool_choice_none(effective_tool_choice)
        || is_tool_choice_required(effective_tool_choice)
        || forced_tool_name(effective_tool_choice).is_some()
        || parallel_tool_calls == Some(false)
    {
        if let Some(d) =
            build_mcp_directive(with_mcp_tools, effective_tool_choice, parallel_tool_calls)
        {
            extra_directives.push(d);
        }
    }
    if let Some(directive) = render_response_format_directive(response_format) {
        extra_directives.push(directive);
    }
    if !extra_directives.is_empty() {
        blocks.push(text_block(format!(
            "<system_instructions>\n{}\n</system_instructions>",
            extra_directives.join("\n\n")
        )));
    }

    let non_system: Vec<&NormalizedMessage> = delta
        .iter()
        .filter(|m| !matches!(m, NormalizedMessage::System(_)))
        .collect();

    if let [NormalizedMessage::User { text, attachments }] = non_system.as_slice() {
        for att in attachments {
            blocks.push(attachment_block(att));
        }
        if !text.is_empty() || attachments.is_empty() {
            blocks.push(text_block(text.clone()));
        }
    } else {
        for msg in &non_system {
            match msg {
                NormalizedMessage::User { text, attachments } => {
                    for att in attachments {
                        blocks.push(attachment_block(att));
                    }
                    if !text.trim().is_empty() {
                        blocks.push(text_block(text.clone()));
                    }
                }
                other => {
                    if let Some(rendered) = render_transcript_entry(other) {
                        blocks.push(text_block(rendered));
                    }
                }
            }
        }
        if matches!(non_system.last(), Some(NormalizedMessage::Tool { .. })) {
            blocks.push(text_block(
                "Continue the assistant response using the tool result(s) above. \
                 Do not re-run tool calls whose results are already provided above."
                    .to_string(),
            ));
        }
    }

    if blocks.is_empty() {
        blocks.push(text_block(" "));
    }
    blocks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resource_block(blocks: &[Value]) -> Option<&Value> {
        blocks
            .iter()
            .find(|b| b.get("type").and_then(Value::as_str) == Some("resource"))
    }

    #[test]
    fn single_turn_with_mcp_tools_uses_mcp_directive_without_xml_hack() {
        let raw = vec![
            json!({"role": "system", "content": "You are concise."}),
            json!({"role": "user", "content": "List files in backend"}),
        ];
        let norm = normalize_chat_messages(&raw);
        let blocks = build_initial_acp_blocks(&norm, true, None, None);

        let joined: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");

        assert!(joined.contains("You are concise."));
        assert!(joined.contains(MCP_SERVER_NAME));
        assert!(joined.contains("List files in backend"));
        assert!(
            !joined.contains("<tool_call>"),
            "must not inject XML tool_call markup when using MCP proxy"
        );
    }

    #[test]
    fn replays_multi_turn_history_and_extracts_base64_images() {
        let raw = vec![
            json!({"role": "user", "content": "list files"}),
            json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "list_directory", "arguments": "{\"path\":\"/tmp\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_1", "name": "list_directory", "content": "a.txt"}),
            json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this screenshot?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJDRA=="}}
                ]
            }),
        ];
        let norm = normalize_chat_messages(&raw);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);

        assert!(blocks
            .iter()
            .any(|b| b.get("type").and_then(Value::as_str) == Some("image")
                && b.get("data").and_then(Value::as_str) == Some("QUJDRA==")));
        let text: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("<conversation_history>"));
        assert!(text.contains("list_directory"));
        assert!(text.contains("a.txt"));
        assert!(text.contains("What is in this screenshot?"));
    }

    #[test]
    fn normalizes_responses_function_call_output() {
        let input = json!([
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "check"}]},
            {"type": "function_call", "call_id": "call_99", "name": "ping_host", "arguments": "{\"host\":\"1.1.1.1\"}"},
            {"type": "function_call_output", "call_id": "call_99", "output": "ok"}
        ]);
        let norm = normalize_responses_input(Some("Be brief"), Some(&input));
        assert_eq!(norm.len(), 4);
        assert!(
            matches!(&norm[3], NormalizedMessage::Tool { tool_call_id, .. } if tool_call_id == "call_99")
        );
    }

    #[test]
    fn chat_completions_file_with_data_url_emits_resource_block() {
        let raw = vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this PDF"},
                {"type": "file", "file": {"filename": "label.pdf", "file_data": "data:application/pdf;base64,JVBERi0xLjQ="}}
            ]
        })];
        let norm = normalize_chat_messages(&raw);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);

        let res = resource_block(&blocks)
            .and_then(|b| b.get("resource"))
            .expect("expected a resource block");
        assert_eq!(
            res.get("uri").and_then(Value::as_str),
            Some("file:///label.pdf")
        );
        assert_eq!(
            res.get("mimeType").and_then(Value::as_str),
            Some("application/pdf")
        );
        assert_eq!(
            res.get("blob").and_then(Value::as_str),
            Some("JVBERi0xLjQ=")
        );

        let text: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("Summarize this PDF"));
    }

    #[test]
    fn chat_completions_file_with_raw_base64_infers_mime() {
        let raw = vec![json!({
            "role": "user",
            "content": [
                {"type": "file", "file": {"filename": "notes.txt", "file_data": "aGVsbG8="}}
            ]
        })];
        let norm = normalize_chat_messages(&raw);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);

        let res = resource_block(&blocks)
            .and_then(|b| b.get("resource"))
            .expect("expected a resource block");
        assert_eq!(
            res.get("uri").and_then(Value::as_str),
            Some("file:///notes.txt")
        );
        assert_eq!(
            res.get("mimeType").and_then(Value::as_str),
            Some("text/plain")
        );
        assert_eq!(res.get("blob").and_then(Value::as_str), Some("aGVsbG8="));
    }

    #[test]
    fn file_data_url_refines_octet_stream_and_uses_default_filename() {
        // octet-stream data URL + known filename -> refined MIME
        let raw = vec![json!({
            "role": "user",
            "content": [
                {"type": "file", "file": {"filename": "report.pdf", "file_data": "data:application/octet-stream;base64,JVBERi0xLjQ="}}
            ]
        })];
        let norm = normalize_chat_messages(&raw);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        let res = resource_block(&blocks)
            .and_then(|b| b.get("resource"))
            .unwrap();
        assert_eq!(
            res.get("uri").and_then(Value::as_str),
            Some("file:///report.pdf")
        );
        assert_eq!(
            res.get("mimeType").and_then(Value::as_str),
            Some("application/pdf")
        );

        // data URL with explicit MIME but no filename -> default filename
        let raw = vec![json!({
            "role": "user",
            "content": [
                {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBERi0xLjQ="}}
            ]
        })];
        let norm = normalize_chat_messages(&raw);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        let res = resource_block(&blocks)
            .and_then(|b| b.get("resource"))
            .unwrap();
        assert_eq!(
            res.get("uri").and_then(Value::as_str),
            Some("file:///attachment.pdf")
        );
    }

    #[test]
    fn responses_input_file_nested_and_flat() {
        // Nested "file" object inside a role:user content array.
        let input = json!([
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "check this"},
                    {"type": "input_file", "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,JVBERi0xLjQ="}}
                ]
            }
        ]);
        let norm = normalize_responses_input(None, Some(&input));
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        let res = resource_block(&blocks)
            .and_then(|b| b.get("resource"))
            .unwrap();
        assert_eq!(
            res.get("uri").and_then(Value::as_str),
            Some("file:///report.pdf")
        );
        assert_eq!(
            res.get("blob").and_then(Value::as_str),
            Some("JVBERi0xLjQ=")
        );

        // Top-level input_file item in `input` (nested file object).
        let input = json!([
            {"type": "input_file", "file": {"filename": "top.pdf", "file_data": "data:application/pdf;base64,QUJD"}}
        ]);
        let norm = normalize_responses_input(None, Some(&input));
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        let res = resource_block(&blocks)
            .and_then(|b| b.get("resource"))
            .unwrap();
        assert_eq!(
            res.get("uri").and_then(Value::as_str),
            Some("file:///top.pdf")
        );

        // Flat input_file fields (no nested "file" object), as used by the
        // OpenAI Responses API.
        let input = json!([
            {"type": "input_file", "filename": "flat.txt", "file_data": "data:text/plain;base64,aGk="}
        ]);
        let norm = normalize_responses_input(None, Some(&input));
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        let res = resource_block(&blocks)
            .and_then(|b| b.get("resource"))
            .unwrap();
        assert_eq!(
            res.get("uri").and_then(Value::as_str),
            Some("file:///flat.txt")
        );
        assert_eq!(
            res.get("mimeType").and_then(Value::as_str),
            Some("text/plain")
        );
        assert_eq!(res.get("blob").and_then(Value::as_str), Some("aGk="));

        // Flat input_file with only a file_id -> unresolved FileRef text note.
        let input = json!([
            {"type": "input_file", "filename": "remote.pdf", "file_id": "file_abc123"}
        ]);
        let norm = normalize_responses_input(None, Some(&input));
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        assert!(resource_block(&blocks).is_none());
        let text: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("[file: remote.pdf]"));
    }

    #[test]
    fn input_audio_emits_audio_block() {
        // data: URL payload
        let raw = vec![json!({
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": "data:audio/wav;base64,UklGRg==", "format": "wav"}}
            ]
        })];
        let norm = normalize_chat_messages(&raw);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        assert!(blocks
            .iter()
            .any(|b| b.get("type").and_then(Value::as_str) == Some("audio")
                && b.get("mimeType").and_then(Value::as_str) == Some("audio/wav")
                && b.get("data").and_then(Value::as_str) == Some("UklGRg==")));

        // Raw base64 payload with format fallback
        let raw = vec![json!({
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "mp3"}}
            ]
        })];
        let norm = normalize_chat_messages(&raw);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        assert!(blocks
            .iter()
            .any(|b| b.get("type").and_then(Value::as_str) == Some("audio")
                && b.get("mimeType").and_then(Value::as_str) == Some("audio/mpeg")
                && b.get("data").and_then(Value::as_str) == Some("UklGRg==")));
    }

    #[test]
    fn history_renders_file_attachment_note() {
        let raw = vec![
            json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "here is a doc"},
                    {"type": "file", "file": {"filename": "doc.pdf", "file_data": "data:application/pdf;base64,JVBERi0xLjQ="}}
                ]
            }),
            json!({"role": "assistant", "content": "got it"}),
            json!({"role": "user", "content": "thanks"}),
        ];
        let norm = normalize_chat_messages(&raw);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        let text: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("<conversation_history>"));
        assert!(text.contains("here is a doc"));
        assert!(text.contains("[attached file(s): doc.pdf]"));
    }

    #[test]
    fn remote_image_url_emits_resource_link() {
        let raw = vec![json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/img/photo.png"}}
            ]
        })];
        let norm = normalize_chat_messages(&raw);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        let link = blocks
            .iter()
            .find(|b| b.get("type").and_then(Value::as_str) == Some("resource_link"))
            .expect("resource_link block");
        assert_eq!(
            link.get("uri").and_then(Value::as_str),
            Some("https://example.com/img/photo.png")
        );
        assert_eq!(link.get("name").and_then(Value::as_str), Some("photo.png"));
        assert_eq!(
            link.get("mimeType").and_then(Value::as_str),
            Some("image/png")
        );

        // Non-http(s) URL keeps the readable text fallback.
        let raw = vec![json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": "file:///tmp/local.png"}
            ]
        })];
        let norm = normalize_chat_messages(&raw);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        assert!(!blocks
            .iter()
            .any(|b| b.get("type").and_then(Value::as_str) == Some("resource_link")));
        let text: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("[image: file:///tmp/local.png]"));
    }

    #[test]
    fn remote_file_url_emits_resource_link() {
        let raw = vec![json!({
            "role": "user",
            "content": [
                {"type": "file", "file": {"filename": "report.pdf", "file_url": "https://example.com/files/report.pdf"}}
            ]
        })];
        let norm = normalize_chat_messages(&raw);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        let link = blocks
            .iter()
            .find(|b| b.get("type").and_then(Value::as_str) == Some("resource_link"))
            .expect("resource_link block");
        assert_eq!(
            link.get("uri").and_then(Value::as_str),
            Some("https://example.com/files/report.pdf")
        );
        assert_eq!(link.get("name").and_then(Value::as_str), Some("report.pdf"));
        assert_eq!(
            link.get("mimeType").and_then(Value::as_str),
            Some("application/pdf")
        );

        // Flat input_file with file_url: name derived from URL basename.
        let input = json!([
            {"type": "input_file", "file_url": "https://example.com/dataset.csv"}
        ]);
        let norm = normalize_responses_input(None, Some(&input));
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        let link = blocks
            .iter()
            .find(|b| b.get("type").and_then(Value::as_str) == Some("resource_link"))
            .expect("resource_link block");
        assert_eq!(
            link.get("name").and_then(Value::as_str),
            Some("dataset.csv")
        );
        assert_eq!(
            link.get("mimeType").and_then(Value::as_str),
            Some("text/csv")
        );
    }

    #[test]
    fn file_id_resolves_against_file_store_to_resource_blob() {
        let store = crate::files::FileStore::new();
        store.put(crate::files::StoredFile {
            id: "file_abc123".into(),
            filename: "stored.pdf".into(),
            mime_type: "application/pdf".into(),
            bytes: 9,
            base64_data: "JVBERi0xLjQ=".into(),
            purpose: "assistants".into(),
            created_at: 0,
        });

        // Unresolved FileRef -> readable text note, no resource block.
        let input = json!([
            {"type": "input_file", "filename": "remote.pdf", "file_id": "file_abc123"}
        ]);
        let mut norm = normalize_responses_input(None, Some(&input));
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        assert!(resource_block(&blocks).is_none());
        let text: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("[file: remote.pdf]"));

        // Resolved: caller filename wins, stored mime/blob are used.
        resolve_file_references(&mut norm, &store);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        let res = resource_block(&blocks)
            .and_then(|b| b.get("resource"))
            .expect("resource block");
        assert_eq!(
            res.get("uri").and_then(Value::as_str),
            Some("file:///remote.pdf")
        );
        assert_eq!(
            res.get("mimeType").and_then(Value::as_str),
            Some("application/pdf")
        );
        assert_eq!(
            res.get("blob").and_then(Value::as_str),
            Some("JVBERi0xLjQ=")
        );

        // Without a caller filename, the stored filename is used.
        let input = json!([
            {"type": "input_file", "file_id": "file_abc123"}
        ]);
        let mut norm = normalize_responses_input(None, Some(&input));
        resolve_file_references(&mut norm, &store);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        let res = resource_block(&blocks)
            .and_then(|b| b.get("resource"))
            .expect("resource block");
        assert_eq!(
            res.get("uri").and_then(Value::as_str),
            Some("file:///stored.pdf")
        );

        // Unknown id stays an unresolved text note.
        let input = json!([
            {"type": "input_file", "file_id": "file_missing"}
        ]);
        let mut norm = normalize_responses_input(None, Some(&input));
        resolve_file_references(&mut norm, &store);
        let blocks = build_initial_acp_blocks(&norm, false, None, None);
        assert!(resource_block(&blocks).is_none());
        let text: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("[file: file_missing]"));
    }

    #[test]
    fn renders_response_format_directives() {
        assert!(render_response_format_directive(None).is_none());
        assert!(render_response_format_directive(Some(&json!({"type": "text"}))).is_none());
        assert!(render_response_format_directive(Some(&Value::Null)).is_none());

        let obj = render_response_format_directive(Some(&json!({"type": "json_object"})))
            .expect("json_object directive");
        assert!(obj.contains("ONLY a single valid JSON object"));
        assert!(obj.to_lowercase().contains("code fence"));

        // Chat Completions nested shape.
        let nested = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "persona",
                "description": "A user persona",
                "schema": {"type": "object", "properties": {"name": {"type": "string"}}}
            }
        });
        let out = render_response_format_directive(Some(&nested)).expect("directive");
        assert!(out.contains("ONLY valid JSON"));
        assert!(out.contains("persona"));
        assert!(out.contains("A user persona"));
        assert!(out.contains("\"type\":\"object\""));

        // Responses API flat `text.format` shape.
        let flat = json!({
            "type": "json_schema",
            "name": "persona",
            "description": "A user persona",
            "schema": {"type": "object", "properties": {"name": {"type": "string"}}}
        });
        let out = render_response_format_directive(Some(&flat)).expect("directive");
        assert!(out.contains("ONLY valid JSON"));
        assert!(out.contains("persona"));
        assert!(out.contains("A user persona"));
        assert!(out.contains("\"type\":\"object\""));
    }

    #[test]
    fn native_system_prompt_and_skipped_initial_system_block() {
        let raw = vec![
            json!({"role": "system", "content": "You are concise."}),
            json!({"role": "user", "content": "hi"}),
        ];
        let norm = normalize_chat_messages(&raw);
        let rf = json!({"type": "json_object"});

        let native = build_native_system_prompt(&norm, true, None, None, Some(&rf))
            .expect("native system prompt");
        assert!(native.contains("You are concise."));
        assert!(native.contains(MCP_SERVER_NAME));
        assert!(native.contains("ONLY a single valid JSON object"));

        // No system messages, no MCP tools, no response_format -> None.
        let user_only = vec![NormalizedMessage::User {
            text: "hi".into(),
            attachments: vec![],
        }];
        assert!(build_native_system_prompt(&user_only, false, None, None, None).is_none());

        // skip_initial_system_block: true -> no <system_instructions> block.
        let blocks =
            build_initial_acp_blocks_with_options(&norm, true, None, None, Some(&rf), true);
        let text: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!text.contains("<system_instructions>"));
        assert!(text.contains("hi"));

        // skip_initial_system_block: false -> directive inside the block.
        let blocks =
            build_initial_acp_blocks_with_options(&norm, true, None, None, Some(&rf), false);
        let text: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("<system_instructions>"));
        assert!(text.contains("You are concise."));
        assert!(text.contains("ONLY a single valid JSON object"));
    }

    #[test]
    fn delta_blocks_include_response_format_directive() {
        let delta = vec![NormalizedMessage::User {
            text: "again".into(),
            attachments: vec![],
        }];
        let rf = json!({"type": "json_object"});

        let blocks = build_delta_acp_blocks_with_options(&delta, false, None, None, Some(&rf));
        let text: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("<system_instructions>"));
        assert!(text.contains("ONLY a single valid JSON object"));

        let blocks = build_delta_acp_blocks(&delta, false, None, None);
        let text: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!text.contains("<system_instructions>"));
        assert!(text.contains("again"));
    }

    #[test]
    fn assistant_fingerprint_matches_exact_and_reasoning_folded_variants() {
        let committed = fingerprint_assistant_reply("All updates applied.", &[]);
        let reasoning = "Step 1 checked.\n\nStep 2 verified.\n\n";

        let cases = [
            // Exact match (no reasoning folded in)
            (
                "exact without reasoning",
                committed.clone(),
                fingerprint_assistant_reply("All updates applied.", &[]),
                Some(reasoning),
                true,
            ),
            // Zed-style: reasoning prepended with blank lines before answer
            (
                "zed prepended reasoning",
                committed.clone(),
                fingerprint_assistant_reply(
                    "Step 1 checked.\n\nStep 2 verified.\n\n\n\n\nAll updates applied.",
                    &[],
                ),
                Some(reasoning),
                true,
            ),
            // Think-tag wrapped reasoning prepended before answer
            (
                "think-tag wrapped reasoning",
                committed.clone(),
                fingerprint_assistant_reply(
                    "<think>Step 1 checked.\n\nStep 2 verified.</think>\n\nAll updates applied.",
                    &[],
                ),
                Some(reasoning),
                true,
            ),
            // Reasoning promoted into empty content (e.g. reasoning-only turn)
            (
                "reasoning promoted into empty reply",
                fingerprint_assistant_reply("", &[]),
                fingerprint_assistant_reply("Step 1 checked.\n\nStep 2 verified.", &[]),
                Some(reasoning),
                true,
            ),
            // Wrong reasoning text must not match
            (
                "different reasoning rejected",
                committed.clone(),
                fingerprint_assistant_reply("Different thoughts.\n\nAll updates applied.", &[]),
                Some(reasoning),
                false,
            ),
            // No committed reasoning must not accept extra prefix
            (
                "no committed reasoning rejects prefix",
                committed.clone(),
                fingerprint_assistant_reply(
                    "Step 1 checked.\n\nStep 2 verified.\n\nAll updates applied.",
                    &[],
                ),
                None,
                false,
            ),
            // Missing whitespace boundary between reasoning and body rejected
            (
                "missing whitespace boundary rejected",
                committed.clone(),
                fingerprint_assistant_reply(
                    "Step 1 checked.\n\nStep 2 verified.All updates applied.",
                    &[],
                ),
                Some(reasoning),
                false,
            ),
            // Different assistant body rejected
            (
                "different assistant body rejected",
                committed.clone(),
                fingerprint_assistant_reply(
                    "Step 1 checked.\n\nStep 2 verified.\n\nDifferent answer.",
                    &[],
                ),
                Some(reasoning),
                false,
            ),
        ];

        for (label, c_fp, i_fp, r, expected) in cases {
            assert_eq!(
                assistant_fingerprint_matches(&c_fp, &i_fp, r),
                expected,
                "case: {label}"
            );
        }
    }

    #[test]
    fn fingerprints_match_prefix_allows_reasoning_only_on_last_committed_message() {
        let committed = vec![
            "sys:Be helpful".to_string(),
            "usr:turn 1:att=0:img=0:aud=0:file=0:link=0:ref=0".to_string(),
            fingerprint_assistant_reply("Answer 1", &[]),
        ];
        let reasoning = "Thought 1\n\n";

        let incoming_ok = vec![
            "sys:Be helpful".to_string(),
            "usr:turn 1:att=0:img=0:aud=0:file=0:link=0:ref=0".to_string(),
            fingerprint_assistant_reply("Thought 1\n\n\n\n\nAnswer 1", &[]),
            "usr:turn 2:att=0:img=0:aud=0:file=0:link=0:ref=0".to_string(),
        ];
        assert!(fingerprints_match_prefix(
            &committed,
            &incoming_ok,
            Some(reasoning)
        ));

        // Earlier message mismatch must still fail even when last matches.
        let mut incoming_bad_prefix = incoming_ok.clone();
        incoming_bad_prefix[1] = "usr:edited turn 1:att=0:img=0:aud=0:file=0:link=0:ref=0".into();
        assert!(!fingerprints_match_prefix(
            &committed,
            &incoming_bad_prefix,
            Some(reasoning)
        ));

        // Equal length (no new turn) must fail.
        assert!(!fingerprints_match_prefix(
            &committed,
            &incoming_ok[..3],
            Some(reasoning)
        ));

        // Changed leading system prompt (e.g. Zed Write -> Ask profile switch,
        // AGENTS.md edit, or midnight date rollover) must STILL match.
        let mut incoming_changed_sys = incoming_ok.clone();
        incoming_changed_sys[0] = "sys:Be helpful (Ask profile, Today's Date: 2026-12-22)".into();
        assert_eq!(
            match_committed_prefix(&committed, &incoming_changed_sys, Some(reasoning)),
            Some(3)
        );

        // System-only committed prefix must never match.
        assert_eq!(
            match_committed_prefix(&["sys:only".into()], &incoming_ok, None),
            None
        );

        // Suspended prefix matches exact retries and follow-ups even when leading `sys:` changed.
        let suspended = vec![
            "sys:Old system".to_string(),
            "usr:run tool:att=0:img=0:aud=0:file=0:link=0:ref=0".to_string(),
        ];
        assert_eq!(
            match_suspended_prefix(
                &suspended,
                &[
                    "sys:New system".to_string(),
                    "usr:run tool:att=0:img=0:aud=0:file=0:link=0:ref=0".to_string(),
                ]
            ),
            Some(2)
        );
        assert_eq!(
            match_suspended_prefix(
                &suspended,
                &[
                    "sys:New system".to_string(),
                    "usr:run tool:att=0:img=0:aud=0:file=0:link=0:ref=0".to_string(),
                    "usr:c:att=0:img=0:aud=0:file=0:link=0:ref=0".to_string(),
                ]
            ),
            Some(2)
        );
    }

    #[test]
    fn delta_blocks_emit_directives_on_tool_transitions_and_prohibit_timers() {
        let delta = vec![NormalizedMessage::User {
            text: "answer in text only".into(),
            attachments: vec![],
        }];

        // Write (tools) -> Ask (no tools): emits tool_choice "none" directive.
        let blocks_off = build_delta_acp_blocks_with_tool_transition(
            &delta, true, false, None, None, None,
        );
        let text_off: String = blocks_off
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text_off.contains("do NOT invoke any tools"));
        assert!(text_off.contains("answer in text only"));

        // Ask (no tools) -> Write (tools): re-emits MCP directive including schedule/timer prohibition.
        let blocks_on = build_delta_acp_blocks_with_tool_transition(
            &delta, false, true, None, None, None,
        );
        let text_on: String = blocks_on
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text_on.contains(MCP_SERVER_NAME));
        assert!(text_on.contains("schedule/timer"));
    }

    #[test]
    fn delta_blocks_append_tool_result_continuation_when_ending_in_tool() {
        let delta_tool_end = vec![
            NormalizedMessage::User {
                text: "yes".into(),
                attachments: vec![],
            },
            NormalizedMessage::Assistant {
                text: "Launching subagent".into(),
                tool_calls: vec![ToolCallItem {
                    id: "call_1".into(),
                    kind: "function".into(),
                    function: ToolCallFunction {
                        name: "spawn_agent".into(),
                        arguments: "{}".into(),
                    },
                }],
            },
            NormalizedMessage::Tool {
                tool_call_id: "call_1".into(),
                name: Some("spawn_agent".into()),
                text_summary: "Root cause found".into(),
                result: McpToolResult::text("Root cause found", false),
            },
        ];
        let blocks = build_delta_acp_blocks_with_tool_transition(
            &delta_tool_end,
            true,
            true,
            None,
            None,
            None,
        );
        let joined: String = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("Root cause found"));
        assert!(joined.contains("Do not re-run tool calls whose results are already provided"));

        // If a user message follows the tool result, no boilerplate continuation is appended.
        let mut delta_user_end = delta_tool_end;
        delta_user_end.push(NormalizedMessage::User {
            text: "Continue where you left off".into(),
            attachments: vec![],
        });
        let blocks2 = build_delta_acp_blocks_with_tool_transition(
            &delta_user_end,
            true,
            true,
            None,
            None,
            None,
        );
        let joined2: String = blocks2
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined2.contains("Continue where you left off"));
        assert!(!joined2.contains("Do not re-run tool calls"));
    }

    #[test]
    fn acp_prompt_text_bytes_counts_utf8_text_and_ignores_binary_blobs() {
        let blocks = vec![
            text_block("hello"),      // 5 bytes
            text_block("über"),       // 5 UTF-8 bytes (ü = 2 bytes) + 2 separator
            json!({
                "type": "image",
                "mimeType": "image/png",
                "data": "A".repeat(MAX_ACP_PROMPT_TEXT_BYTES + 10_000),
            }),
            json!({
                "type": "resource",
                "resource": {
                    "uri": "file:///big.pdf",
                    "mimeType": "application/pdf",
                    "blob": "B".repeat(MAX_ACP_PROMPT_TEXT_BYTES + 10_000),
                }
            }),
        ];
        assert_eq!(acp_prompt_text_bytes(&blocks), 5 + 2 + 5);
    }
}
