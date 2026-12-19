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

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_used: Option<u64>,
}

impl Usage {
    pub fn merge(&mut self, other: Usage) {
        if other.prompt_tokens > 0 {
            self.prompt_tokens = other.prompt_tokens;
        }
        if other.completion_tokens > 0 {
            self.completion_tokens = other.completion_tokens;
        }
        if other.total_tokens > 0 {
            self.total_tokens = other.total_tokens;
        } else if self.total_tokens == 0 && (self.prompt_tokens > 0 || self.completion_tokens > 0) {
            self.total_tokens = self.prompt_tokens.saturating_add(self.completion_tokens);
        }
        if other.context_size.is_some() {
            self.context_size = other.context_size;
        }
        if other.context_used.is_some() {
            self.context_used = other.context_used;
        }
    }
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
        usage: {
            let mut usage_obj = json!({
                "input_tokens": usage.prompt_tokens,
                "output_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            });
            if let Some(context_size) = usage.context_size {
                usage_obj["context_size"] = json!(context_size);
            }
            if let Some(context_used) = usage.context_used {
                usage_obj["context_used"] = json!(context_used);
            }
            usage_obj
        },
        acp,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_usage_update_and_prompt_response_without_clobbering() {
        // Simulate a token-level update (from prompt response path) merged with a context-size
        // update (from usage_update path). Fields absent in one source must survive the merge.
        let mut usage = Usage {
            prompt_tokens: 10,
            completion_tokens: 20,
            total_tokens: 30,
            ..Default::default()
        };
        usage.merge(Usage {
            context_size: Some(128_000),
            context_used: Some(42),
            ..Default::default()
        });
        assert_eq!(usage.prompt_tokens, 10);
        assert_eq!(usage.completion_tokens, 20);
        assert_eq!(usage.total_tokens, 30);
        assert_eq!(usage.context_size, Some(128_000));
        assert_eq!(usage.context_used, Some(42));

        // And the reverse order: token counts fill in after a context-only seed.
        let mut usage2 = Usage {
            context_size: Some(64_000),
            context_used: Some(7),
            ..Default::default()
        };
        usage2.merge(Usage {
            prompt_tokens: 5,
            completion_tokens: 6,
            total_tokens: 0,
            ..Default::default()
        });
        assert_eq!(usage2.prompt_tokens, 5);
        assert_eq!(usage2.completion_tokens, 6);
        assert_eq!(usage2.total_tokens, 11);
        assert_eq!(usage2.context_size, Some(64_000));
        assert_eq!(usage2.context_used, Some(7));
    }

    #[test]
    fn response_body_includes_context_fields_when_present() {
        let body = new_response_with_id(
            "resp_test".into(),
            "m",
            "hello",
            &[],
            "chatcmpl-1",
            Usage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
                context_size: Some(128_000),
                context_used: Some(42),
            },
            None,
        );
        let v = serde_json::to_value(&body).unwrap();
        assert_eq!(v["usage"]["input_tokens"], json!(10));
        assert_eq!(v["usage"]["output_tokens"], json!(20));
        assert_eq!(v["usage"]["total_tokens"], json!(30));
        assert_eq!(v["usage"]["context_size"], json!(128_000));
        assert_eq!(v["usage"]["context_used"], json!(42));
    }

    #[test]
    fn response_body_omits_context_fields_when_absent() {
        let body = new_response_with_id(
            "resp_test".into(),
            "m",
            "hi",
            &[],
            "chatcmpl-1",
            Usage { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3, ..Default::default() },
            None,
        );
        let v = serde_json::to_value(&body).unwrap();
        assert!(v["usage"].get("context_size").is_none());
        assert!(v["usage"].get("context_used").is_none());
    }

    #[test]
    fn chat_completion_serializes_usage_with_context_fields() {
        let resp = new_chat_completion(
            "m",
            Some("text".into()),
            None,
            "stop",
            Usage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
                context_size: Some(128_000),
                context_used: Some(42),
            },
            None,
        );
        let v = serde_json::to_value(&resp).unwrap();
        assert_eq!(v["usage"]["prompt_tokens"], json!(10));
        assert_eq!(v["usage"]["completion_tokens"], json!(20));
        assert_eq!(v["usage"]["total_tokens"], json!(30));
        assert_eq!(v["usage"]["context_size"], json!(128_000));
        assert_eq!(v["usage"]["context_used"], json!(42));
    }
}
