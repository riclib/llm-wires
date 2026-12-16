//! **How long a client waits** ([`llm_wires::Options`]).

use std::time::{Duration, Instant};

use futures_util::StreamExt;
use llm_wires::testing::{Reply, fixture};
use llm_wires::{ChatRequest, Options, Wire};
use wire_secret::Secret;

/// **Pin: a provider that stops sending mid-stream fails at the idle
/// bound, and the failure is worth trying again.** The head and the first
/// text come, then nothing, the socket held open: under a 300 ms idle
/// bound the stream ends in an error within a second, after the text it
/// had. **Mutated**: the client's `read_timeout` dropped — the stream waits
/// on the listener's own 30 s, red at the clock.
#[tokio::test]
async fn a_provider_that_goes_silent_fails_at_the_idle_bound() {
    const HALF: &[&str] = &[
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":9}}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"so far\"}}\n\n",
    ];
    let f = fixture(Reply::SseThenSilence(HALF)).await;
    let client = llm_wires::build_with(
        Wire::anthropic(f.root(), "claude-sonnet-4"),
        Some(Secret::from("sk-ant-test")),
        &Options::default().idle(Duration::from_millis(300)),
    )
    .unwrap();
    let started = Instant::now();
    let mut stream = client
        .chat_stream(ChatRequest::ask("", "hi"))
        .await
        .unwrap();
    let mut text = String::new();
    let mut failed = None;
    while let Some(c) = stream.next().await {
        match c {
            Ok(c) => text.push_str(&c.delta),
            Err(e) => {
                failed = Some(e);
                break;
            }
        }
    }
    assert_eq!(text, "so far");
    let e = failed.expect("the silence ends in an error");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
    assert!(e.retry().worth, "{e}");
}

/// The defaults: 10 s to connect, 300 s between bytes. **Unpinned at the
/// socket** (#611's word): a connect that hangs needs an address that
/// swallows packets, and on a box with no route to it the connect fails at
/// once whatever the bound, so a pin there would be green for the wrong
/// reason.
#[test]
fn the_defaults_are_ten_seconds_to_connect_and_five_minutes_between_bytes() {
    let o = Options::default();
    assert_eq!(o.connect, Duration::from_secs(10));
    assert_eq!(o.idle, Duration::from_secs(300));
}
