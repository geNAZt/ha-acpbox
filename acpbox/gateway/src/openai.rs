//! OpenAI-compatible request/response schemas.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

fn default_model() -> String {
    "default".into()
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

// ---------- Requests ----------

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default = "default_model")]
    pub model: String,
    pub messages: Vec<Value>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub metadata: Option<Value>,
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponseRequest {
    #[serde(default = "default_model")]
    pub model: String,
    pub input: Option<Value>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub previous_response_id: Option<String>,
    #[serde(default)]
    pub chat_id: Option<String>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub metadata: Option<Value>,
}

// ---------- Responses ----------

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChoiceMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallItem>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallItem {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChoice {
    pub index: usize,
    pub message: ChatCompletionChoiceMessage,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: Usage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acp: Option<Value>,
}

// ---------- Models ----------

#[derive(Debug, Clone, Serialize)]
pub struct ModelItem {
    pub id: String,
    #[serde(rename = "object")]
    pub kind: String,
    pub created: u64,
    pub owned_by: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelsResponse {
    #[serde(rename = "object")]
    pub kind: String,
    pub data: Vec<ModelItem>,
}

// ---------- Helpers ----------

pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn new_chat_id() -> String {
    format!("chatcmpl-{}", uuid::Uuid::new_v4().simple())
}

pub fn new_response_id() -> String {
    format!("resp_{}", uuid::Uuid::new_v4().simple())
}

pub fn new_tool_call_id() -> String {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    format!("call_{}", &hex[..24])
}

pub fn new_chat_completion(
    model: &str,
    text: Option<String>,
    tool_calls: Option<Vec<ToolCallItem>>,
    finish_reason: &str,
    usage: Usage,
    acp: Option<Value>,
) -> ChatCompletionResponse {
    ChatCompletionResponse {
        id: new_chat_id(),
        object: "chat.completion".into(),
        created: now_unix(),
        model: model.into(),
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatCompletionChoiceMessage {
                role: "assistant".into(),
                content: text,
                tool_calls,
            },
            finish_reason: finish_reason.into(),
        }],
        usage,
        acp,
    }
}

// ---------- Responses API ----------

#[derive(Debug, Clone, Serialize)]
pub struct ResponseBody {
    pub id: String,
    pub object: String,
    pub created_at: u64,
    pub model: String,
    pub output: Vec<Value>,
    pub output_text: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub chat_id: String,
    pub status: String,
    pub usage: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acp: Option<Value>,
}

pub fn new_response_with_id(
    response_id: String,
    model: &str,
    text: &str,
    tool_calls: &[ToolCallItem],
    chat_id: &str,
    usage: Usage,
    acp: Option<Value>,
) -> ResponseBody {
    let mut output = Vec::new();
    if !text.is_empty() || tool_calls.is_empty() {
        output.push(json!({
            "type": "message",
            "id": format!("msg_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]),
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": [],
            }],
        }));
    }
    for tc in tool_calls {
        output.push(json!({
            "type": "function_call",
            "id": format!("fc_{}", tc.id.trim_start_matches("call_")),
            "call_id": tc.id,
            "name": tc.function.name,
            "arguments": tc.function.arguments,
            "status": "completed",
        }));
    }

    ResponseBody {
        id: response_id,
        object: "response".into(),
        created_at: now_unix(),
        model: model.into(),
        output,
        output_text: text.into(),
        chat_id: chat_id.into(),
        status: "completed".into(),
        usage: json!({
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        }),
        acp,
    }
}
