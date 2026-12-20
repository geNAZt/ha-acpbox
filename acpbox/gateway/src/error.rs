//! OpenAI-compatible error bodies.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct ErrorBody {
    pub error: ErrorDetail,
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
}

#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub detail: ErrorBody,
}

impl ApiError {
    pub fn new(
        status: StatusCode,
        message: impl Into<String>,
        code: impl Into<String>,
        kind: impl Into<String>,
    ) -> Self {
        Self {
            status,
            detail: ErrorBody {
                error: ErrorDetail {
                    message: message.into(),
                    code: Some(code.into()),
                    r#type: Some(kind.into()),
                },
            },
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            "invalid_request_error",
        )
    }

    pub fn context_length_exceeded(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            message,
            "context_length_exceeded",
            "invalid_request_error",
        )
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::NOT_FOUND,
            message,
            "not_found",
            "invalid_request_error",
        )
    }

    pub fn gateway_timeout(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::GATEWAY_TIMEOUT,
            message,
            "timeout",
            "server_error",
        )
    }

    pub fn server_error(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            message,
            "internal_error",
            "server_error",
        )
    }

    pub fn rate_limited(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::TOO_MANY_REQUESTS,
            message,
            "quota_exceeded",
            "rate_limit_error",
        )
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = serde_json::to_string(&self.detail).unwrap_or_else(|_| "{}".into());
        (
            self.status,
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            body,
        )
            .into_response()
    }
}

/// Detect quota-exhaustion banner/error text from the ACP agent and return a 429 error.
///
/// Only matches short agent error banners or specific Antigravity quota messages
/// so normal assistant replies discussing rate limiters or quotas do not false-positive.
pub fn quota_error_for_text(text: &str) -> Option<ApiError> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.len() > 600 {
        return None;
    }
    let lower = trimmed.to_lowercase();
    let exact_markers = [
        "individual quota reached",
        "please upgrade your subscription to increase your limits",
        "your ai credits balance is too low",
        "credits balance is too low",
        "credit balance is too low",
        "insufficient credits",
        "out of credits",
        "resource_exhausted",
        "exhausted your capacity",
    ];
    if exact_markers.iter().any(|m| lower.contains(m)) {
        return Some(ApiError::rate_limited(trimmed.to_string()));
    }
    let is_short_banner = trimmed.len() <= 240
        && (trimmed.starts_with('⚠')
            || lower.starts_with("error:")
            || lower.starts_with("rate limit")
            || lower.starts_with("quota exceeded"));
    if is_short_banner
        && (lower.contains("quota exceeded") || lower.contains("rate limit exceeded"))
    {
        return Some(ApiError::rate_limited(trimmed.to_string()));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_antigravity_credit_exhaustion() {
        let err = quota_error_for_text("\n⚠ Your AI credits balance is too low to continue.\n");
        assert!(err.is_some());
        assert_eq!(err.unwrap().status, StatusCode::TOO_MANY_REQUESTS);
    }

    #[test]
    fn ignores_normal_prose_mentioning_quota_or_rate_limit() {
        let prose = "To implement a rate limit and quota tracker in Rust, use a token bucket.";
        assert!(quota_error_for_text(prose).is_none());
    }
}
