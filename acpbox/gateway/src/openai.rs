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

#[derive(Debug, Clone, Deserialize, Default)]
pub struct ReasoningConfig {
    #[serde(default)]
    pub effort: Option<String>,
    #[serde(default)]
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopSequence {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSequence {
    pub fn into_vec(self) -> Vec<String> {
        let items = match self {
            StopSequence::Single(s) => vec![s],
            StopSequence::Multiple(v) => v,
        };
        items.into_iter().filter(|s| !s.is_empty()).collect()
    }
}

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
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub reasoning: Option<ReasoningConfig>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub stop: Option<StopSequence>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub max_completion_tokens: Option<u64>,
    /// Legacy OpenAI functions API; prefer `tools`.
    #[serde(default)]
    pub functions: Option<Vec<Value>>,
    /// Legacy OpenAI function_call API; prefer `tool_choice`.
    #[serde(default)]
    pub function_call: Option<Value>,
}

impl ChatCompletionRequest {
    pub fn effective_reasoning_effort(&self) -> Option<&str> {
        for value in [
            self.reasoning_effort.as_deref(),
            self.reasoning.as_ref().and_then(|r| r.effort.as_deref()),
        ]
        .into_iter()
        .flatten()
        {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
        None
    }

    pub fn effective_stop_sequences(&self) -> Vec<String> {
        self.stop
            .clone()
            .map(StopSequence::into_vec)
            .unwrap_or_default()
    }

    pub fn effective_tools(&self) -> Vec<Value> {
        if let Some(tools) = &self.tools {
            if !tools.is_empty() {
                return tools.clone();
            }
        }
        self.functions
            .as_ref()
            .map(|functions| {
                functions
                    .iter()
                    .map(|f| json!({ "type": "function", "function": f }))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn effective_tool_choice(&self) -> Option<Value> {
        if let Some(choice) = &self.tool_choice {
            return Some(choice.clone());
        }
        let legacy = self.function_call.as_ref()?;
        match legacy {
            Value::String(s) if s == "none" || s == "auto" => Some(legacy.clone()),
            _ => {
                let name = legacy.get("name")?.as_str()?;
                Some(json!({ "type": "function", "function": { "name": name } }))
            }
        }
    }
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
    #[serde(default)]
    pub reasoning: Option<ReasoningConfig>,
    #[serde(default)]
    pub text: Option<Value>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
}

impl ResponseRequest {
    pub fn effective_reasoning_effort(&self) -> Option<&str> {
        self.reasoning
            .as_ref()
            .and_then(|r| r.effort.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    pub fn effective_response_format(&self) -> Option<&Value> {
        self.text.as_ref().and_then(|t| t.get("format"))
    }
}

// ---------- Responses ----------

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptTokensDetails {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u64>,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_used: Option<u64>,
}

impl Usage {
    /// Returns true if any non-zero token count has been recorded for this step.
    pub fn has_token_counts(&self) -> bool {
        self.prompt_tokens > 0 || self.completion_tokens > 0 || self.total_tokens > 0
    }

    pub fn merge(&mut self, other: Usage) {
        let other_has_prompt = other.prompt_tokens > 0;
        let other_has_completion = other.completion_tokens > 0;
        if other_has_prompt {
            self.prompt_tokens = other.prompt_tokens;
            self.completion_tokens = other.completion_tokens;
            self.prompt_tokens_details = other.prompt_tokens_details;
        } else if other_has_completion {
            self.completion_tokens = other.completion_tokens;
        }
        if other.total_tokens > 0 {
            self.total_tokens = other.total_tokens;
        } else if other_has_prompt
            || other_has_completion
            || (self.total_tokens == 0 && (self.prompt_tokens > 0 || self.completion_tokens > 0))
        {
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

// ---------- Reasoning attachments ----------

pub fn chat_completion_reasoning_chunk(
    id: &str,
    created: i64,
    model: &str,
    reasoning_delta: &str,
) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": { "reasoning_content": reasoning_delta },
            "finish_reason": null,
        }],
    })
}

pub fn attach_reasoning_content(resp: &mut Value, reasoning: &str) {
    if reasoning.is_empty() {
        return;
    }
    resp["choices"][0]["message"]["reasoning_content"] = json!(reasoning);
}

pub fn attach_responses_reasoning(resp: &mut Value, reasoning: &str) {
    if reasoning.is_empty() {
        return;
    }
    let item = json!({
        "id": format!("rs_{}", uuid::Uuid::new_v4().simple()),
        "type": "reasoning",
        "summary": [{ "type": "summary_text", "text": reasoning }],
    });
    if !resp["output"].is_array() {
        resp["output"] = json!([]);
    }
    resp["output"]
        .as_array_mut()
        .expect("output initialized as array above")
        .insert(0, item);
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Value>,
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
        usage: usage.has_token_counts().then(|| {
            let mut usage_obj = json!({
                "input_tokens": usage.prompt_tokens,
                "output_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            });
            if let Some(details) = usage.prompt_tokens_details {
                let mut details_obj = serde_json::Map::new();
                if let Some(cached) = details.cached_tokens {
                    details_obj.insert("cached_tokens".into(), json!(cached));
                }
                if let Some(write) = details.cache_write_tokens {
                    details_obj.insert("cache_write_tokens".into(), json!(write));
                }
                if !details_obj.is_empty() {
                    usage_obj["input_tokens_details"] = Value::Object(details_obj);
                }
            }
            if let Some(context_size) = usage.context_size {
                usage_obj["context_size"] = json!(context_size);
            }
            if let Some(context_used) = usage.context_used {
                usage_obj["context_used"] = json!(context_used);
            }
            usage_obj
        }),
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
                prompt_tokens_details: Some(PromptTokensDetails {
                    cached_tokens: Some(4),
                    cache_write_tokens: None,
                }),
                context_size: Some(128_000),
                context_used: Some(42),
            },
            None,
        );
        let v = serde_json::to_value(&body).unwrap();
        assert_eq!(v["usage"]["input_tokens"], json!(10));
        assert_eq!(v["usage"]["output_tokens"], json!(20));
        assert_eq!(v["usage"]["total_tokens"], json!(30));
        assert_eq!(
            v["usage"]["input_tokens_details"]["cached_tokens"],
            json!(4)
        );
        assert_eq!(v["usage"]["context_size"], json!(128_000));
        assert_eq!(v["usage"]["context_used"], json!(42));
    }

    #[test]
    fn response_body_omits_usage_when_token_counts_are_all_zero() {
        let body = new_response_with_id(
            "resp_zero".into(),
            "m",
            "hi",
            &[],
            "chatcmpl-1",
            Usage {
                context_size: Some(1_048_576),
                ..Default::default()
            },
            None,
        );
        let v = serde_json::to_value(&body).unwrap();
        assert!(v.get("usage").is_none());
    }

    #[test]
    fn response_body_omits_context_fields_when_absent() {
        let body = new_response_with_id(
            "resp_test".into(),
            "m",
            "hi",
            &[],
            "chatcmpl-1",
            Usage {
                prompt_tokens: 1,
                completion_tokens: 2,
                total_tokens: 3,
                ..Default::default()
            },
            None,
        );
        let v = serde_json::to_value(&body).unwrap();
        assert!(v["usage"].get("context_size").is_none());
        assert!(v["usage"].get("context_used").is_none());
    }

    fn chat_request_from(value: Value) -> ChatCompletionRequest {
        serde_json::from_value(value).unwrap()
    }

    fn minimal_chat_request() -> Value {
        json!({ "messages": [] })
    }

    #[test]
    fn effective_reasoning_effort_prefers_top_level_then_nested() {
        let req = chat_request_from(json!({
            "messages": [],
            "reasoning_effort": "low",
            "reasoning": { "effort": "high" },
        }));
        assert_eq!(req.effective_reasoning_effort(), Some("low"));

        let req = chat_request_from(json!({
            "messages": [],
            "reasoning_effort": "  ",
            "reasoning": { "effort": " high " },
        }));
        assert_eq!(req.effective_reasoning_effort(), Some("high"));

        let req = chat_request_from(minimal_chat_request());
        assert_eq!(req.effective_reasoning_effort(), None);
    }

    #[test]
    fn effective_stop_sequences_handles_single_and_multiple() {
        let req = chat_request_from(json!({ "messages": [], "stop": "HALT" }));
        assert_eq!(req.effective_stop_sequences(), vec!["HALT"]);

        let req = chat_request_from(json!({
            "messages": [],
            "stop": ["a", "", "b"],
        }));
        assert_eq!(req.effective_stop_sequences(), vec!["a", "b"]);

        let req = chat_request_from(minimal_chat_request());
        assert_eq!(req.effective_stop_sequences(), Vec::<String>::new());
    }

    #[test]
    fn effective_tools_prefers_tools_over_legacy_functions() {
        let req = chat_request_from(json!({
            "messages": [],
            "tools": [{ "type": "function", "function": { "name": "modern" } }],
            "functions": [{ "name": "legacy" }],
        }));
        let tools = req.effective_tools();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["function"]["name"], json!("modern"));

        let req = chat_request_from(json!({
            "messages": [],
            "functions": [{ "name": "legacy", "parameters": {} }],
        }));
        let tools = req.effective_tools();
        assert_eq!(
            tools,
            vec![json!({ "type": "function", "function": { "name": "legacy", "parameters": {} } })]
        );

        let req = chat_request_from(minimal_chat_request());
        assert!(req.effective_tools().is_empty());
    }

    #[test]
    fn effective_tool_choice_converts_legacy_function_call() {
        let req = chat_request_from(json!({
            "messages": [],
            "tool_choice": "required",
            "function_call": "auto",
        }));
        assert_eq!(req.effective_tool_choice(), Some(json!("required")));

        let req = chat_request_from(json!({ "messages": [], "function_call": "none" }));
        assert_eq!(req.effective_tool_choice(), Some(json!("none")));

        let req = chat_request_from(json!({
            "messages": [],
            "function_call": { "name": "get_weather" },
        }));
        assert_eq!(
            req.effective_tool_choice(),
            Some(json!({ "type": "function", "function": { "name": "get_weather" } }))
        );

        let req = chat_request_from(minimal_chat_request());
        assert_eq!(req.effective_tool_choice(), None);
    }

    #[test]
    fn response_request_reasoning_and_format_helpers() {
        let req: ResponseRequest = serde_json::from_value(json!({
            "reasoning": { "effort": " medium " },
            "text": { "format": { "type": "json_object" } },
        }))
        .unwrap();
        assert_eq!(req.effective_reasoning_effort(), Some("medium"));
        assert_eq!(
            req.effective_response_format(),
            Some(&json!({ "type": "json_object" }))
        );

        let req: ResponseRequest = serde_json::from_value(json!({
            "reasoning": { "effort": "  " },
        }))
        .unwrap();
        assert_eq!(req.effective_reasoning_effort(), None);
        assert_eq!(req.effective_response_format(), None);
    }

    #[test]
    fn attach_reasoning_content_sets_message_field() {
        let mut resp = json!({ "choices": [{ "message": { "role": "assistant" } }] });
        attach_reasoning_content(&mut resp, "thinking hard");
        assert_eq!(
            resp["choices"][0]["message"]["reasoning_content"],
            json!("thinking hard")
        );

        let mut empty = json!({ "choices": [{ "message": {} }] });
        attach_reasoning_content(&mut empty, "");
        assert!(empty["choices"][0]["message"]
            .get("reasoning_content")
            .is_none());
    }

    #[test]
    fn attach_responses_reasoning_prepends_reasoning_item() {
        let mut resp = json!({
            "output": [{ "type": "message", "content": [] }],
        });
        attach_responses_reasoning(&mut resp, "plan");
        let output = resp["output"].as_array().unwrap();
        assert_eq!(output.len(), 2);
        assert_eq!(output[0]["type"], json!("reasoning"));
        assert!(output[0]["id"].as_str().unwrap().starts_with("rs_"));
        assert_eq!(output[0]["summary"][0]["type"], json!("summary_text"));
        assert_eq!(output[0]["summary"][0]["text"], json!("plan"));
        assert_eq!(output[1]["type"], json!("message"));

        let mut empty = json!({ "output": [] });
        attach_responses_reasoning(&mut empty, "");
        assert_eq!(empty["output"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn chat_completion_reasoning_chunk_shape() {
        let chunk = chat_completion_reasoning_chunk("chatcmpl-1", 123, "m", "delta");
        assert_eq!(chunk["object"], json!("chat.completion.chunk"));
        assert_eq!(
            chunk["choices"][0]["delta"]["reasoning_content"],
            json!("delta")
        );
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
                prompt_tokens_details: Some(PromptTokensDetails {
                    cached_tokens: Some(6),
                    cache_write_tokens: None,
                }),
                context_size: Some(128_000),
                context_used: Some(42),
            },
            None,
        );
        let v = serde_json::to_value(&resp).unwrap();
        assert_eq!(v["usage"]["prompt_tokens"], json!(10));
        assert_eq!(v["usage"]["completion_tokens"], json!(20));
        assert_eq!(v["usage"]["total_tokens"], json!(30));
        assert_eq!(
            v["usage"]["prompt_tokens_details"]["cached_tokens"],
            json!(6)
        );
        assert_eq!(v["usage"]["context_size"], json!(128_000));
        assert_eq!(v["usage"]["context_used"], json!(42));
    }
}
