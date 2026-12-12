//! Normalize OpenAI Chat Completions and Responses API inputs into canonical
//! conversation turns and ACP prompt content blocks.

use serde_json::{json, Value};

use crate::mcp::{
    forced_tool_name, is_tool_choice_none, is_tool_choice_required, normalize_tool_arguments,
    parse_data_url, McpToolResult, MCP_SERVER_NAME,
};
use crate::openai::{ToolCallFunction, ToolCallItem};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageBlock {
    pub mime_type: String,
    pub base64_data: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalizedMessage {
    System(String),
    User {
        text: String,
        images: Vec<ImageBlock>,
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
                images: Vec::new(),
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
                        let text_summary = extract_text_and_images(output_val).0;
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
                                images: Vec::new(),
                            });
                        }
                    }
                    _ => {
                        if let Some(norm) = normalize_single_message(item) {
                            out.push(norm);
                        } else {
                            out.push(NormalizedMessage::User {
                                text: item.to_string(),
                                images: Vec::new(),
                            });
                        }
                    }
                }
            }
        }
        Some(other) => {
            out.push(NormalizedMessage::User {
                text: other.to_string(),
                images: Vec::new(),
            });
        }
    }

    out
}

fn normalize_single_message(msg: &Value) -> Option<NormalizedMessage> {
    let role = msg.get("role").and_then(Value::as_str)?;
    match role {
        "system" | "developer" => {
            let (text, _) = extract_text_and_images(msg.get("content"));
            Some(NormalizedMessage::System(text))
        }
        "user" => {
            let (text, images) = extract_text_and_images(msg.get("content"));
            Some(NormalizedMessage::User { text, images })
        }
        "assistant" => {
            let (text, _) = extract_text_and_images(msg.get("content"));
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
            let (text_summary, _) = extract_text_and_images(content);
            Some(NormalizedMessage::Tool {
                tool_call_id,
                name,
                result,
                text_summary,
            })
        }
        other => {
            let (text, images) = extract_text_and_images(msg.get("content"));
            Some(NormalizedMessage::User {
                text: format!("[{other}] {text}"),
                images,
            })
        }
    }
}

fn extract_text_and_images(content: Option<&Value>) -> (String, Vec<ImageBlock>) {
    match content {
        None | Some(Value::Null) => (String::new(), Vec::new()),
        Some(Value::String(s)) => (s.clone(), Vec::new()),
        Some(Value::Array(items)) => {
            let mut texts = Vec::new();
            let mut images = Vec::new();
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
                            images.push(ImageBlock {
                                mime_type,
                                base64_data,
                            });
                        } else if let Some(u) = url {
                            texts.push(format!("[image: {u}]"));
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
            (texts.join("\n"), images)
        }
        Some(other) => (other.to_string(), Vec::new()),
    }
}

// ---------- Canonical Fingerprinting for Multi-Turn Session Matching ----------

pub fn fingerprint_message(msg: &NormalizedMessage) -> String {
    match msg {
        NormalizedMessage::System(s) => format!("sys:{}", s.trim()),
        NormalizedMessage::User { text, images } => {
            format!("usr:{}:img={}", text.trim(), images.len())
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

// ---------- ACP Prompt Block Construction ----------

fn text_block(text: impl Into<String>) -> Value {
    json!({"type": "text", "text": text.into()})
}

fn image_block(img: &ImageBlock) -> Value {
    json!({
        "type": "image",
        "mimeType": img.mime_type,
        "data": img.base64_data,
    })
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
         Do NOT use built-in local workspace, filesystem, or terminal tools—the caller's \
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

fn render_transcript_entry(msg: &NormalizedMessage) -> Option<String> {
    match msg {
        NormalizedMessage::System(_) => None,
        NormalizedMessage::User { text, images } => {
            let mut s = String::from("[user]\n");
            if !text.trim().is_empty() {
                s.push_str(text.trim());
            }
            if !images.is_empty() {
                if !text.trim().is_empty() {
                    s.push('\n');
                }
                s.push_str(&format!("[attached {} image(s)]", images.len()));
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
    let mut blocks = Vec::new();

    let mut sys_parts: Vec<String> = messages
        .iter()
        .filter_map(|m| match m {
            NormalizedMessage::System(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
            _ => None,
        })
        .collect();

    if let Some(directive) = build_mcp_directive(with_mcp_tools, tool_choice, parallel_tool_calls) {
        sys_parts.push(directive);
    }

    if !sys_parts.is_empty() {
        blocks.push(text_block(format!(
            "<system_instructions>\n{}\n</system_instructions>",
            sys_parts.join("\n\n")
        )));
    }

    let non_system: Vec<&NormalizedMessage> = messages
        .iter()
        .filter(|m| !matches!(m, NormalizedMessage::System(_)))
        .collect();

    match non_system.as_slice() {
        [] => {
            blocks.push(text_block(" "));
        }
        [NormalizedMessage::User { text, images }] => {
            for img in images {
                blocks.push(image_block(img));
            }
            if !text.is_empty() || images.is_empty() {
                blocks.push(text_block(text.clone()));
            }
        }
        many => {
            if let Some((NormalizedMessage::User { text, images }, prior)) = many.split_last() {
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
                for img in images {
                    blocks.push(image_block(img));
                }
                if !text.is_empty() || images.is_empty() {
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
    let mut blocks = Vec::new();

    let mut extra_directives = Vec::new();
    for m in delta {
        if let NormalizedMessage::System(s) = m {
            if !s.trim().is_empty() {
                extra_directives.push(s.trim().to_string());
            }
        }
    }
    if is_tool_choice_none(tool_choice)
        || is_tool_choice_required(tool_choice)
        || forced_tool_name(tool_choice).is_some()
        || parallel_tool_calls == Some(false)
    {
        if let Some(d) = build_mcp_directive(with_mcp_tools, tool_choice, parallel_tool_calls) {
            extra_directives.push(d);
        }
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

    if let [NormalizedMessage::User { text, images }] = non_system.as_slice() {
        for img in images {
            blocks.push(image_block(img));
        }
        if !text.is_empty() || images.is_empty() {
            blocks.push(text_block(text.clone()));
        }
    } else {
        for msg in non_system {
            match msg {
                NormalizedMessage::User { text, images } => {
                    for img in images {
                        blocks.push(image_block(img));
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
    }

    if blocks.is_empty() {
        blocks.push(text_block(" "));
    }
    blocks
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
