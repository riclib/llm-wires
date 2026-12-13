//! A Claude behind OpenRouter reads its prefix and its transcript from cache
//! (solid #4377), checked against the server.
//!
//! Ignored by default: it needs a key and spends about two cents. Run it by hand with
//!
//! ```sh
//! OPENROUTER_API_KEY=… cargo test -p llm-wires --test openrouter_cache_live -- --ignored --nocapture
//! ```
//!
//! What only the server can say: OpenRouter's docs show `cache_control` on a
//! system and a user part, and an agent's tool loop ends on a `tool` turn. The
//! same tool-loop request is sent twice. The second call reading back more
//! than the system and the tools proves the transcript's breakpoint, carried
//! on the tool turn, reached Anthropic.

use llm_wires::{ChatRequest, Message, Tool, ToolCall, Wire};
use wire_secret::Secret;

fn key() -> Secret {
    let key = std::env::var("OPENROUTER_API_KEY").expect("OPENROUTER_API_KEY in the environment");
    Secret::from(key.trim())
}

/// About `n` thousand tokens of text no earlier run has cached.
fn filler(tag: &str, n: usize) -> String {
    (0..n * 90)
        .map(|i| {
            format!(
                "{tag} line {i}: the deal stood at stage {} of seven.",
                i % 7
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[tokio::test]
#[ignore = "spends money; needs OPENROUTER_API_KEY"]
async fn a_claude_behind_openrouter_reads_its_system_and_transcript_from_cache() {
    let model = std::env::var("OPENROUTER_MODEL").unwrap_or("anthropic/claude-sonnet-5.5".into());
    let run = std::process::id();
    let req = ChatRequest {
        system: format!(
            "You answer in one word.\n{}",
            filler(&format!("sys{run}"), 2)
        ),
        system_volatile: "now: 21:00".into(),
        messages: vec![
            Message::user("Which stage did the deal reach? Use the tool."),
            Message::assistant("").with_tool_calls(vec![ToolCall {
                id: "call_1".into(),
                name: "sql".into(),
                arguments: "{}".into(),
            }]),
            Message::tool("call_1", filler(&format!("tool{run}"), 2)),
        ],
        tools: vec![Tool {
            name: "sql".into(),
            description: "read the lake".into(),
            parameters: serde_json::json!({"type": "object"}),
        }],
        max_tokens: Some(16),
        cache_stable_prefix: true,
        ..ChatRequest::default()
    };
    let provider = llm_wires::build(
        Wire::openai("https://openrouter.ai/api/v1", &model),
        Some(key()),
    )
    .unwrap();
    let first = provider.chat(req.clone()).await.expect("the first call");
    println!("first:  {:?}", first.usage);
    let second = provider.chat(req).await.expect("the second call");
    println!("second: {:?}", second.usage);

    assert!(
        first.usage.cache_creation > 0,
        "the first call writes: {:?}",
        first.usage
    );
    // The system is about half the prompt and the tool turn the other half:
    // reading back more than three quarters means the transcript came too.
    assert!(
        second.usage.cached * 4 > second.usage.input * 3,
        "the second call reads system and transcript: {:?}",
        second.usage
    );
}
