//! **What a failure says about trying again** ([`Error::retry`]), read off
//! a real socket: the status, the provider's `x-should-retry` and
//! `retry-after`, and an error's type in the middle of a stream.

use futures_util::StreamExt;
use llm_wires::testing::{Reply, fixture};
use llm_wires::{ChatRequest, Error, Wire};
use std::time::Duration;
use wire_secret::Secret;

async fn asked(reply: Reply) -> Error {
    let f = fixture(reply).await;
    let client = llm_wires::build(
        Wire::anthropic(f.root(), "claude-sonnet-4"),
        Some(Secret::from("sk-ant-test")),
    )
    .unwrap();
    client
        .chat(ChatRequest::ask("", "hi"))
        .await
        .expect_err("a refusal")
}

async fn streamed(events: &'static [&'static str]) -> Error {
    let f = fixture(Reply::Sse(events)).await;
    let client = llm_wires::build(
        Wire::anthropic(f.root(), "claude-sonnet-4"),
        Some(Secret::from("sk-ant-test")),
    )
    .unwrap();
    let mut stream = client
        .chat_stream(ChatRequest::ask("", "hi"))
        .await
        .unwrap();
    while let Some(c) = stream.next().await {
        if let Err(e) = c {
            return e;
        }
    }
    panic!("the stream ended without an error");
}

/// **Pin: a 429 that asks for a minute is worth trying again after it;
/// a 401 is not worth trying again at all.** **Mutated**: the status
/// rule's 429 dropped — red at the first.
#[tokio::test]
async fn a_busy_provider_is_worth_a_wait_and_a_bad_key_is_not() {
    let busy = asked(Reply::Headed(
        429,
        &[("retry-after", "60")],
        r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#,
    ))
    .await;
    let r = busy.retry();
    assert!(r.worth, "{busy}");
    assert_eq!(r.after, Some(Duration::from_secs(60)));

    let key = asked(Reply::Status(
        401,
        r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#,
    ))
    .await;
    assert!(!key.retry().worth, "{key}");
}

/// **Pin: the provider's `x-should-retry` outranks the status**, both
/// ways. **Mutated**: the header unread — red.
#[tokio::test]
async fn the_providers_word_on_retrying_outranks_the_status() {
    let no = asked(Reply::Headed(
        503,
        &[("x-should-retry", "false")],
        r#"{"type":"error","error":{"type":"api_error","message":"no"}}"#,
    ))
    .await;
    assert!(!no.retry().worth, "{no}");
    let yes = asked(Reply::Headed(
        400,
        &[("x-should-retry", "true")],
        r#"{"type":"error","error":{"type":"invalid_request_error","message":"try again"}}"#,
    ))
    .await;
    assert!(yes.retry().worth, "{yes}");
}

/// **Pin: an overloaded error in mid-stream is told apart from a bad
/// request.** Both arrive as an `error` event on a 200; the type is what
/// tells them apart, and it is on the error. **Mutated**: the event's type
/// not read — the overload is not worth it, red.
#[tokio::test]
async fn an_overload_mid_stream_is_told_apart_from_a_bad_request() {
    const OVERLOADED: &[&str] = &[
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":9}}}\n\n",
        "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n",
    ];
    const BAD: &[&str] = &[
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":9}}}\n\n",
        "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"prompt is too long\"}}\n\n",
    ];
    let overloaded = streamed(OVERLOADED).await;
    match &overloaded {
        Error::Stream { kind, .. } => assert_eq!(kind.as_deref(), Some("overloaded_error")),
        other => panic!("{other:?}"),
    }
    assert!(overloaded.retry().worth, "{overloaded}");
    assert!(
        overloaded.to_string().contains("overloaded_error"),
        "{overloaded}"
    );

    let bad = streamed(BAD).await;
    assert!(!bad.retry().worth, "{bad}");
}

/// **Pin: a body that broke off is worth trying again** — there was no
/// error of the request's to repeat.
#[tokio::test]
async fn a_body_that_broke_off_is_worth_trying_again() {
    const CUT: &[&str] = &[
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":9}}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"half\"}}\n\n",
    ];
    let cut = streamed(CUT).await;
    assert!(cut.retry().worth, "{cut}");
}

/// **Pin: a refused redirect, a missing key and a dead socket.** The first
/// two are the card's and not worth it; the last is worth it.
#[tokio::test]
async fn what_the_card_got_wrong_is_not_worth_trying_again() {
    let redirect = Error::Redirect {
        status: 307,
        to: Some("elsewhere".into()),
    };
    assert!(!redirect.retry().worth);
    let none = llm_wires::build(Wire::anthropic("http://127.0.0.1:1", "m"), None)
        .err()
        .expect("no key");
    assert!(!none.retry().worth, "{none}");
    let dead = llm_wires::build(
        Wire::anthropic(llm_wires::testing::closed_endpoint().await, "m"),
        Some(Secret::from("sk-ant-test")),
    )
    .unwrap()
    .chat(ChatRequest::ask("", "hi"))
    .await
    .expect_err("nothing listens");
    assert!(dead.retry().worth, "{dead}");
}

/// **Pin: a 429 no wait helps is not worth trying again.** OpenAI's
/// `insufficient_quota` arrives as a 429; the account stays out of credit
/// however long the caller waits. **Mutated**: the code unread — red.
#[tokio::test]
async fn a_quota_spent_is_not_worth_a_wait() {
    let f = fixture(Reply::Status(
        429,
        r#"{"error":{"message":"You exceeded your current quota.","type":"insufficient_quota","code":"insufficient_quota"}}"#,
    ))
    .await;
    let e = llm_wires::build(
        Wire::openai(f.endpoint(), "gpt-5.4"),
        Some(Secret::from("sk-test")),
    )
    .unwrap()
    .chat(ChatRequest::ask("", "hi"))
    .await
    .expect_err("a refusal");
    assert!(!e.retry().worth, "{e}");
}

/// **Pin: a mid-stream error named only by a number goes by the status
/// rule** — `"code": 429` passes, `"code": 400` does not. **Mutated**: the
/// number read as an unknown type — red at the 429.
#[tokio::test]
async fn a_mid_stream_error_named_by_its_status_goes_by_the_status_rule() {
    for (frame, worth) in [
        (
            "data: {\"error\":{\"message\":\"busy\",\"code\":429}}\n\n",
            true,
        ),
        (
            "data: {\"error\":{\"message\":\"bad\",\"code\":400}}\n\n",
            false,
        ),
    ] {
        let events: &'static [&'static str] = Box::leak(vec![frame].into_boxed_slice());
        let f = fixture(Reply::Sse(events)).await;
        let mut stream = llm_wires::build(
            Wire::openai(f.endpoint(), "gpt-5.4"),
            Some(Secret::from("sk-test")),
        )
        .unwrap()
        .chat_stream(ChatRequest::ask("", "hi"))
        .await
        .unwrap();
        let mut got = None;
        while let Some(c) = stream.next().await {
            if let Err(e) = c {
                got = Some(e);
                break;
            }
        }
        let e = got.expect("an error");
        assert_eq!(e.retry().worth, worth, "{e}");
    }
}
