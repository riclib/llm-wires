//! The HTTP every wire shares: the URL, the client, the headers, and what a
//! non-2xx says.
//!
//! One seat each, because the rules here are the crate's and not a wire's. An
//! operator's endpoint keeps its own path on every wire; a header the card
//! carries is refused rather than dropped on every wire; and an error carries
//! the provider's own words, clipped, and nothing of the request — the rule
//! `providers.md` §5 states once and both wires obey.

use std::time::Duration;

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::Serialize;
use wire_secret::Secret;

use crate::{Error, Headers, Result, tls};

/// `{endpoint}/{path}`, with the endpoint's own path kept.
///
/// A trailing slash on the endpoint is the operator's, not a second segment;
/// a query is appended, not replaced. The endpoint's path is a **prefix**: a
/// corporate gateway at `https://gw.corp/llm` must come out as `/llm/…`, which
/// is why the URL is built here rather than by an SDK that matches hardcoded
/// paths.
pub(crate) fn join(
    endpoint: &str,
    path: &str,
    query: Option<(&str, &str)>,
) -> Result<reqwest::Url> {
    let base = endpoint.trim().trim_end_matches('/');
    let mut url = reqwest::Url::parse(&format!("{base}/{path}")).map_err(|e| Error::Endpoint {
        endpoint: endpoint.to_string(),
        why: e.to_string(),
    })?;
    if let Some((k, v)) = query {
        url.query_pairs_mut().append_pair(k, v);
    }
    Ok(url)
}

/// **How long a client waits** ([`crate::build_with`] and its siblings).
///
/// `connect` bounds reaching the host: a dead endpoint fails in seconds,
/// not in the operating system's minutes. `idle` bounds every wait for the
/// next bytes, the first byte of the answer included, so a provider that
/// stops sending mid-stream fails rather than holding the turn for ever;
/// a slow local model that thinks before its first token may need it
/// longer. Neither bounds a whole answer: a long one that keeps sending is
/// never cut.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Options {
    pub connect: Duration,
    pub idle: Duration,
}

impl Default for Options {
    /// 10 s to connect, 300 s between bytes.
    fn default() -> Options {
        Options {
            connect: Duration::from_secs(10),
            idle: Duration::from_secs(300),
        }
    }
}

impl Options {
    /// The same, waiting `idle` between bytes.
    pub fn idle(mut self, idle: Duration) -> Options {
        self.idle = idle;
        self
    }

    /// The same, waiting `connect` to reach the host.
    pub fn connect(mut self, connect: Duration) -> Options {
        self.connect = connect;
        self
    }
}

/// The client, with the auth and gateway headers as defaults so that every
/// request — blocking and streaming — carries them without a second seat.
///
/// **It follows no redirect.** reqwest's default follows ten, and takes only
/// `Authorization` off when the host changes: `x-api-key`, `Api-Key` and a
/// card's own headers would go on to whatever host a 3xx named, and a 307 or
/// 308 sends the prompt again with them. A provider's API does not redirect
/// its callers; a 3xx is [`Error::Redirect`], naming where it pointed.
pub(crate) fn client(defaults: HeaderMap, opts: &Options) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .use_preconfigured_tls(tls::client_config()?)
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(opts.connect)
        .read_timeout(opts.idle)
        .default_headers(defaults)
        .build()
        .map_err(Error::from)
}

/// The operator's extra headers. A name or value the HTTP layer refuses is a
/// card that needs fixing, so it is refused here rather than dropped: a
/// gateway that needs a header does not work without it, and a silent drop
/// makes that a 401 nobody can explain.
///
/// Each value is marked sensitive, as a key is ([`key_header`]): a card's
/// header may be a gateway's key resolved from `secret:`, and this crate
/// cannot tell which.
pub(crate) fn extra(wire: &'static str, headers: &Headers) -> Result<HeaderMap> {
    let mut map = HeaderMap::with_capacity(headers.len());
    for (k, v) in headers {
        let name = HeaderName::try_from(k.as_str()).map_err(|e| Error::BadHeader {
            wire,
            what: format!("header name {k:?}: {e}"),
        })?;
        let mut value = HeaderValue::try_from(v.as_str()).map_err(|e| Error::BadHeader {
            wire,
            what: format!("header {k}: {e}"),
        })?;
        value.set_sensitive(true);
        map.insert(name, value);
    }
    Ok(map)
}

/// A key as a header value, with the scheme in front of it where the wire
/// wants one: `""` for Anthropic's `x-api-key` and Azure's `Api-Key`,
/// `"Bearer "` for OpenAI's `Authorization`.
///
/// **One function and not two**, so that a wire is named once and the
/// sensitive flag is a rule rather than a convention: there is no way to get a
/// credential into a header value that does not go through here and mark it,
/// and `http`'s own `Debug` — the one a middleware or a panic message reaches
/// for — therefore prints `Sensitive` for every wire, including the next one.
pub(crate) fn key_header(wire: &'static str, key: &Secret, prefix: &str) -> Result<HeaderValue> {
    let text = key.expose_str().map_err(|_| Error::KeyNotText(wire))?;
    let mut value =
        HeaderValue::try_from(format!("{prefix}{text}")).map_err(|_| Error::KeyNotText(wire))?;
    value.set_sensitive(true);
    Ok(value)
}

/// `GET` a URL, and turn a non-2xx into [`Error::Api`] as [`post_json`]
/// does: a list (`models`) is the one read a wire makes that has no body.
pub(crate) async fn get_json(
    http: &reqwest::Client,
    url: &reqwest::Url,
) -> Result<reqwest::Response> {
    let resp = http.get(url.clone()).send().await?;
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    if let Some(e) = redirected(&resp) {
        return Err(e);
    }
    let request_id = request_id(resp.headers());
    let retry_after = retry_after(resp.headers());
    let should_retry = should_retry(resp.headers());
    let text = resp.text().await.unwrap_or_default();
    Err(Error::Api {
        status: status.as_u16(),
        message: api_message(&text, status.as_u16()),
        code: api_code(&text),
        request_id,
        retry_after,
        should_retry,
    })
}

/// Send the body, and turn a non-2xx into [`Error::Api`] carrying the
/// **body's** message. The request never appears in the error; the
/// provider's request id and a 429's retry hint do, read off the response
/// headers before the body is consumed.
pub(crate) async fn post_json<B: Serialize + ?Sized>(
    http: &reqwest::Client,
    url: &reqwest::Url,
    body: &B,
) -> Result<reqwest::Response> {
    post_json_with(http, url, body, HeaderMap::new()).await
}

/// [`post_json`], with headers for this request only: the ones a request
/// needs because of what is in it, like TypeSafe's images switch, and
/// which would be wrong on every other.
pub(crate) async fn post_json_with<B: Serialize + ?Sized>(
    http: &reqwest::Client,
    url: &reqwest::Url,
    body: &B,
    headers: HeaderMap,
) -> Result<reqwest::Response> {
    let resp = http
        .post(url.clone())
        .headers(headers)
        .json(body)
        .send()
        .await?;
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    if let Some(e) = redirected(&resp) {
        return Err(e);
    }
    let request_id = request_id(resp.headers());
    let retry_after = retry_after(resp.headers());
    let should_retry = should_retry(resp.headers());
    let text = resp.text().await.unwrap_or_default();
    Err(Error::Api {
        status: status.as_u16(),
        message: api_message(&text, status.as_u16()),
        code: api_code(&text),
        request_id,
        retry_after,
        should_retry,
    })
}

/// **A 3xx, which is not followed** ([`client`]): its status, and the host
/// its `Location` named, resolved against the URL asked. The host and never
/// the URL: a path or a query may carry what the redirect was handing out.
fn redirected(resp: &reqwest::Response) -> Option<Error> {
    let status = resp.status();
    if !status.is_redirection() {
        return None;
    }
    let to = resp
        .headers()
        .get(reqwest::header::LOCATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|l| resp.url().join(l).ok())
        .and_then(|u| u.host_str().map(str::to_string));
    Some(Error::Redirect {
        status: status.as_u16(),
        to,
    })
}

/// The provider's id for the exchange. Each wire spells the header its own
/// way; the first one present wins, and none is a request id of `None`.
/// OpenRouter's is `x-generation-id`, on a refusal as on an answer.
/// Cloudflare has no request id of its own and `cf-ray` is what its support
/// asks for, so it is last: behind a Cloudflare-fronted provider that has
/// its own, the provider's wins.
pub(crate) fn request_id(headers: &HeaderMap) -> Option<String> {
    [
        "x-typesafe-request-id",
        "request-id",
        "x-request-id",
        "x-generation-id",
        "cf-ray",
    ]
    .into_iter()
    .find_map(|name| headers.get(name))
    .and_then(|v| v.to_str().ok())
    .filter(|s| !s.is_empty())
    .map(str::to_string)
}

/// The provider's own word on whether to try again: `x-should-retry`,
/// `true` or `false`, as Anthropic's and OpenAI's own SDKs read it. Any
/// other value is no word.
fn should_retry(headers: &HeaderMap) -> Option<bool> {
    match headers.get("x-should-retry")?.to_str().ok()?.trim() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

/// A 429's hint, the way TypeSafe's SDK reads it: `retry-after-ms` first,
/// then `Retry-After` in whole seconds. The HTTP-date form of the latter is
/// not parsed — nothing we speak sends it, and a wrong guess at a clock is
/// worse than no hint.
fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    let text = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    if let Some(ms) = text("retry-after-ms").and_then(|s| s.trim().parse::<u64>().ok()) {
        return Some(Duration::from_millis(ms));
    }
    text("retry-after")
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(Duration::from_secs)
}

/// A 200 that is not an event stream must not become an empty stream.
///
/// Framing a body with no `data:` lines produces no chunks, the stream ends
/// `Ok`, and the caller sees a turn that succeeded and said nothing — the
/// exact outcome a mid-stream `error` arm exists to prevent, arriving through
/// the door that arm does not watch. A gateway that answers 200 with a bare
/// JSON error, an HTML interstitial, or an ordinary completion body because it
/// quietly ignored `"stream": true` all land here.
pub(crate) async fn require_event_stream(resp: reqwest::Response) -> Result<reqwest::Response> {
    let kind = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    if kind.starts_with("text/event-stream") {
        return Ok(resp);
    }
    let body = resp.text().await.unwrap_or_default();
    Err(Error::Decode(format!(
        "a 200 that is not an event stream (content-type {kind:?}): {}",
        clip(&body)
    )))
}

// -------------------------------------------------------------- the error body

/// What a non-2xx says, from the **body**. A body that is not the shape the
/// wire promises (an HTML error page from a proxy, say) is clipped and passed
/// through rather than swallowed — an operator debugging a gateway needs the
/// first line of it.
pub(crate) fn api_message(body: &str, status: u16) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body)
        && let Some(message) = error_message(&v)
    {
        return message;
    }
    let body = body.trim();
    if body.is_empty() {
        return format!("no body with the {status}");
    }
    clip(body)
}

/// The provider's code inside an error body, across the shapes that carry
/// one. A systemone daemon: `{"error": "…", "code": "STATE_TRUNCATED"}`, the
/// code beside the sentence. TypeSafe's object form: `{"detail": {"message",
/// "code"}}`, or — what hosted TypeSafe answers for a state past the window,
/// recorded 2026-10-20 — `{"detail": {"error_type": "max_tokens_exceeded"}}`
/// with a 400, the code and no sentence. OpenAI: `{"error": {"message", "code"}}`, where `code` is often
/// `null`. Cloudflare: the first entry of `errors` that has one, a number
/// written as its digits. Anthropic names none — its `error.type` is a class
/// (`overloaded_error`) and not a code — and a body that names none is
/// `None`: a code is the provider's word or nothing.
pub(crate) fn api_code(body: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let code = |c: &serde_json::Value| match c {
        serde_json::Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        serde_json::Value::Number(n) => Some(n.to_string()),
        _ => None,
    };
    v.get("code")
        .and_then(code)
        .or_else(|| v.pointer("/detail/code").and_then(code))
        .or_else(|| v.pointer("/detail/error_type").and_then(code))
        .or_else(|| v.pointer("/error/code").and_then(code))
        .or_else(|| {
            v.get("errors")?
                .as_array()?
                .iter()
                .find_map(|e| e.get("code").and_then(code))
        })
}

/// The message inside an error body, across the shapes the wires answer
/// with. OpenAI and Anthropic: `{"error": {"message": …}}`. TypeSafe:
/// `{"detail": …}`, where `detail` is a string, an object with a `message`,
/// or — on a 422 — an array of `{loc, msg}` validation errors, joined the way
/// their SDK joins them so the two read the same in a log line. Cloudflare:
/// `{"errors": [{"code": …, "message": …}], "success": false}`, the
/// messages joined; the code is [`api_code`]'s.
fn error_message(v: &serde_json::Value) -> Option<String> {
    let non_empty = |s: &str| (!s.is_empty()).then(|| s.to_string());
    if let Some(errors) = v.get("errors").and_then(|e| e.as_array()) {
        let parts: Vec<String> = errors
            .iter()
            .filter_map(|e| {
                let msg = e.get("message")?.as_str().filter(|m| !m.is_empty())?;
                Some(msg.to_string())
            })
            .collect();
        if !parts.is_empty() {
            return Some(parts.join("; "));
        }
    }
    if let Some(s) = v.get("error").and_then(|e| e.as_str()) {
        return non_empty(s);
    }
    if let Some(s) = v.pointer("/error/message").and_then(|m| m.as_str()) {
        return non_empty(s);
    }
    if let Some(s) = v.get("message").and_then(|m| m.as_str()) {
        return non_empty(s);
    }
    let detail = v.get("detail")?;
    if let Some(s) = detail.as_str() {
        return non_empty(s);
    }
    if let Some(s) = detail.get("message").and_then(|m| m.as_str()) {
        return non_empty(s);
    }
    let errors = detail.as_array()?;
    let parts: Vec<String> = errors
        .iter()
        .filter_map(|e| {
            let msg = e.get("msg")?.as_str()?;
            let loc: Vec<&str> = e
                .get("loc")
                .and_then(|l| l.as_array())
                .map(|l| {
                    l.iter()
                        .filter_map(|x| x.as_str())
                        .filter(|x| *x != "body")
                        .collect()
                })
                .unwrap_or_default();
            Some(if loc.is_empty() {
                msg.to_string()
            } else {
                format!("{}: {msg}", loc.join("."))
            })
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

/// Long bodies do not belong in an error that reaches a pane.
pub(crate) fn clip(s: &str) -> String {
    const MAX: usize = 400;
    if s.len() <= MAX {
        return s.to_string();
    }
    let mut end = MAX;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &s[..end])
}

#[cfg(test)]
mod tests {

    /// **Pin: a card's header is marked sensitive, as a key is**, so
    /// `http`'s `Debug` prints `Sensitive` for it. **Mutated**: the mark
    /// dropped — red.
    #[test]
    fn a_cards_header_is_sensitive() {
        let mut headers = crate::Headers::new();
        headers.insert("x-gateway-key".into(), "gw-resolved-secret".into());
        let map = extra("openai", &headers).unwrap();
        let value = map.get("x-gateway-key").unwrap();
        assert!(value.is_sensitive());
        assert!(!format!("{map:?}").contains("gw-resolved-secret"));
    }

    use super::*;

    #[test]
    fn the_endpoints_own_path_survives_the_join() {
        let cases = [
            (
                "https://api.openai.com/v1",
                "chat/completions",
                "https://api.openai.com/v1/chat/completions",
            ),
            (
                "https://api.openai.com/v1/",
                "chat/completions",
                "https://api.openai.com/v1/chat/completions",
            ),
            (
                "http://localhost:11434/v1",
                "chat/completions",
                "http://localhost:11434/v1/chat/completions",
            ),
            // A gateway behind a prefix: the prefix is kept, not replaced.
            (
                "https://gw.corp.com/llm/openai",
                "chat/completions",
                "https://gw.corp.com/llm/openai/chat/completions",
            ),
            // Anthropic's own path is the wire's, not the operator's.
            (
                "https://api.anthropic.com",
                "v1/messages",
                "https://api.anthropic.com/v1/messages",
            ),
            (
                "https://gw.corp.com/claude/",
                "v1/messages",
                "https://gw.corp.com/claude/v1/messages",
            ),
        ];
        for (endpoint, path, want) in cases {
            let got = join(endpoint, path, None).unwrap();
            assert_eq!(got.as_str(), want);
        }

        // Azure's whole URL, including the version in the query.
        let got = join(
            "https://gw.corp.com/openai-chat/",
            "openai/deployments/gpt-4o-mini/chat/completions",
            Some(("api-version", "2024-08-01-preview")),
        )
        .unwrap();
        assert_eq!(
            got.as_str(),
            "https://gw.corp.com/openai-chat/openai/deployments/gpt-4o-mini/chat/completions\
             ?api-version=2024-08-01-preview"
        );
    }

    #[test]
    fn an_endpoint_that_is_not_a_url_is_refused_by_name() {
        match join("not a url", "chat/completions", None) {
            Err(Error::Endpoint { endpoint, .. }) => assert_eq!(endpoint, "not a url"),
            other => panic!("expected Endpoint, got {other:?}"),
        }
    }

    #[test]
    fn an_error_body_gives_up_its_message_and_a_stray_page_is_clipped() {
        assert_eq!(
            api_message(
                r#"{"error":{"message":"Incorrect API key provided: sk-***","type":"invalid_request_error"}}"#,
                401
            ),
            "Incorrect API key provided: sk-***"
        );
        // Anthropic's shape is the same one, with its own envelope around it.
        assert_eq!(
            api_message(
                r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#,
                401
            ),
            "invalid x-api-key"
        );
        // A proxy's HTML is not JSON; the operator still needs to see it.
        assert_eq!(
            api_message("<html>502 Bad Gateway</html>", 502),
            "<html>502 Bad Gateway</html>"
        );
        assert_eq!(api_message("   ", 500), "no body with the 500");
        let long = "x".repeat(1000);
        assert_eq!(api_message(&long, 500).len(), 400 + "…".len());
    }

    #[test]
    fn typesafes_detail_gives_up_its_message_in_each_of_its_shapes() {
        // A plain string.
        assert_eq!(
            api_message(r#"{"detail":"Invalid API key"}"#, 401),
            "Invalid API key"
        );
        // An object with a message.
        assert_eq!(
            api_message(r#"{"detail":{"message":"Overloaded","code":"busy"}}"#, 529),
            "Overloaded"
        );
        // A 422's validation array, joined the way their SDK joins it, with
        // the `body` root dropped from each path.
        assert_eq!(
            api_message(
                r#"{"detail":[
                    {"loc":["body","questions","tone","criteria"],"msg":"at least two levels","type":"value_error"},
                    {"loc":["body","model"],"msg":"field required","type":"missing"},
                    {"not":"a validation error"}
                ]}"#,
                422
            ),
            "questions.tone.criteria: at least two levels; model: field required"
        );
        // A body that is JSON but says nothing is passed through whole.
        assert_eq!(api_message(r#"{"detail":[]}"#, 422), r#"{"detail":[]}"#);
        assert_eq!(
            api_message(r#"{"error":{"message":""}}"#, 500),
            r#"{"error":{"message":""}}"#
        );
    }

    #[test]
    fn cloudflares_errors_give_up_each_message_and_the_first_code() {
        let body = r#"{"result":null,"success":false,"errors":[{"code":10000,"message":"Authentication error"}],"messages":[]}"#;
        assert_eq!(api_message(body, 401), "Authentication error");
        assert_eq!(api_code(body).as_deref(), Some("10000"));
        let body = r#"{"success":false,"errors":[{"message":"no code here"},{"code":5006,"message":"fields: required"},{"code":1}]}"#;
        assert_eq!(api_message(body, 400), "no code here; fields: required");
        // The first entry that has a code, and its digits as text.
        assert_eq!(api_code(body).as_deref(), Some("5006"));
        // An empty list says nothing and the body passes through.
        assert_eq!(
            api_message(r#"{"success":false,"errors":[]}"#, 500),
            r#"{"success":false,"errors":[]}"#
        );
        assert_eq!(api_code(r#"{"success":false,"errors":[]}"#), None);
    }

    #[test]
    fn a_refusal_gives_up_the_providers_code_in_each_shape_that_has_one() {
        // A systemone daemon refusing a state past the model's window: the
        // code beside the sentence, and the sentence is still the message.
        let daemon = r#"{"error":"state is 9120 tokens; laya:en reads at most 8192","code":"STATE_TRUNCATED","detail":[{"loc":["body","state"],"msg":"too long"}]}"#;
        assert_eq!(api_code(daemon).as_deref(), Some("STATE_TRUNCATED"));
        assert_eq!(
            api_message(daemon, 422),
            "state is 9120 tokens; laya:en reads at most 8192"
        );
        // Hosted TypeSafe past its window, byte for byte (2026-10-20).
        assert_eq!(
            api_code(r#"{"detail":{"error_type":"max_tokens_exceeded"}}"#).as_deref(),
            Some("max_tokens_exceeded")
        );
        // TypeSafe's object detail.
        assert_eq!(
            api_code(r#"{"detail":{"message":"Overloaded","code":"busy"}}"#).as_deref(),
            Some("busy")
        );
        // OpenAI's error object, and its frequent null.
        assert_eq!(
            api_code(r#"{"error":{"message":"too long","type":"invalid_request_error","code":"context_length_exceeded"}}"#)
                .as_deref(),
            Some("context_length_exceeded")
        );
        let none = [
            r#"{"error":{"message":"x","type":"server_error","code":null}}"#,
            // Anthropic's `type` is a class, not a code.
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            r#"{"detail":"Invalid API key"}"#,
            r#"{"error":"x","code":"  "}"#,
            "<html>502 Bad Gateway</html>",
            "",
        ];
        for body in none {
            assert_eq!(api_code(body), None, "{body}");
        }
    }

    #[test]
    fn a_request_id_is_read_from_whichever_header_the_wire_uses() {
        let mut h = HeaderMap::new();
        assert_eq!(request_id(&h), None);
        h.insert("cf-ray", HeaderValue::from_static("8f1d2c3b4a5e6f70-LIS"));
        assert_eq!(request_id(&h).as_deref(), Some("8f1d2c3b4a5e6f70-LIS"));
        // OpenRouter's own id wins over the Cloudflare ray in front of it.
        h.insert(
            "x-generation-id",
            HeaderValue::from_static("gen-dec-1795422771-wKL3C8JmmOO5LFIp3mP1"),
        );
        assert_eq!(
            request_id(&h).as_deref(),
            Some("gen-dec-1795422771-wKL3C8JmmOO5LFIp3mP1")
        );
        h.insert("x-request-id", HeaderValue::from_static("req_openai"));
        assert_eq!(request_id(&h).as_deref(), Some("req_openai"));
        h.insert("request-id", HeaderValue::from_static("req_anthropic"));
        assert_eq!(request_id(&h).as_deref(), Some("req_anthropic"));
        h.insert("x-typesafe-request-id", HeaderValue::from_static("req_ts"));
        assert_eq!(request_id(&h).as_deref(), Some("req_ts"));
    }

    #[test]
    fn retry_after_prefers_milliseconds_and_ignores_a_date() {
        let mut h = HeaderMap::new();
        assert_eq!(retry_after(&h), None);
        h.insert(
            "retry-after",
            HeaderValue::from_static("Wed, 21 Oct 2026 07:28:00 GMT"),
        );
        assert_eq!(retry_after(&h), None);
        h.insert("retry-after", HeaderValue::from_static("3"));
        assert_eq!(retry_after(&h), Some(Duration::from_secs(3)));
        h.insert("retry-after-ms", HeaderValue::from_static("250"));
        assert_eq!(retry_after(&h), Some(Duration::from_millis(250)));
    }
}
