//! **A redirect is not followed, on any wire, with any kind of key.**
//!
//! reqwest's default follows ten redirects and takes off only
//! `Authorization` when the host changes, so `x-api-key`, Azure's `Api-Key`
//! and a card's own headers would reach whatever host a 3xx named, and a
//! 307 sends the prompt again with them. Each wire here is answered 307 to
//! a second listener on another host name: the call fails naming the status
//! and the host, and the second listener is never asked.

use std::collections::BTreeMap;

use llm_wires::testing::{Fixture, Reply, fixture};
use llm_wires::{ChatRequest, Error, Wire};
use wire_secret::Secret;

/// A first listener that answers 307 to `elsewhere`, by another host name
/// (`localhost` for the `127.0.0.1` it listens on), at `path`.
async fn redirecting(elsewhere: &Fixture, path: &str) -> Fixture {
    let port = elsewhere.root().rsplit(':').next().unwrap().to_string();
    let location: &'static str =
        Box::leak(format!("http://localhost:{port}{path}").into_boxed_str());
    let headers: &'static [(&'static str, &'static str)] =
        Box::leak(vec![("location", location)].into_boxed_slice());
    fixture(Reply::Headed(307, headers, "")).await
}

fn assert_refused(got: Result<llm_wires::ChatResponse, Error>, elsewhere: &Fixture) {
    match got {
        Err(Error::Redirect { status, to }) => {
            assert_eq!(status, 307);
            assert_eq!(to.as_deref(), Some("localhost"));
        }
        other => panic!("{other:?}"),
    }
    assert!(!elsewhere.asked(), "the redirect was followed");
}

/// **Pin: Anthropic's `x-api-key` and a card's header stay home.**
/// **Mutated**: the client's `Policy::none()` dropped — the second listener
/// is asked, red.
#[tokio::test]
async fn an_anthropic_key_does_not_follow_a_redirect() {
    let elsewhere = fixture(Reply::Json("{}")).await;
    let f = redirecting(&elsewhere, "/v1/messages").await;
    let mut headers = BTreeMap::new();
    headers.insert("x-gateway-key".to_string(), "gw-test".to_string());
    let client = llm_wires::build(
        Wire::Anthropic {
            endpoint: f.root(),
            model: "claude-sonnet-4".into(),
            headers,
        },
        Some(Secret::from("sk-ant-test")),
    )
    .unwrap();
    assert_refused(client.chat(ChatRequest::ask("", "hi")).await, &elsewhere);
    assert_eq!(f.request().header("x-api-key"), Some("sk-ant-test"));
}

/// **Pin: OpenAI's bearer key and a card's header stay home.**
#[tokio::test]
async fn an_openai_key_does_not_follow_a_redirect() {
    let elsewhere = fixture(Reply::Json("{}")).await;
    let f = redirecting(&elsewhere, "/v1/chat/completions").await;
    let mut headers = BTreeMap::new();
    headers.insert("x-gateway-key".to_string(), "gw-test".to_string());
    let client = llm_wires::build(
        Wire::OpenAi {
            endpoint: f.endpoint(),
            model: "gpt-5.4".into(),
            headers,
        },
        Some(Secret::from("sk-test")),
    )
    .unwrap();
    assert_refused(client.chat(ChatRequest::ask("", "hi")).await, &elsewhere);
}

/// **Pin: Azure's `Api-Key` stays home.**
#[tokio::test]
async fn an_azure_key_does_not_follow_a_redirect() {
    let elsewhere = fixture(Reply::Json("{}")).await;
    let f = redirecting(&elsewhere, "/openai/deployments/d/chat/completions").await;
    let client = llm_wires::build(
        Wire::Azure {
            endpoint: f.root(),
            deployment: "d".into(),
            api_version: "2024-10-21".into(),
        },
        Some(Secret::from("az-test")),
    )
    .unwrap();
    assert_refused(client.chat(ChatRequest::ask("", "hi")).await, &elsewhere);
}

/// **Pin: a card's header values are never in `Wire`'s `Debug`**, and its
/// names are. **Mutated**: the derive put back — red.
#[test]
fn a_wires_debug_names_its_headers_and_prints_no_value() {
    let mut headers = BTreeMap::new();
    headers.insert(
        "x-gateway-key".to_string(),
        "gw-resolved-secret".to_string(),
    );
    let shown = format!(
        "{:?}",
        Wire::OpenAi {
            endpoint: "https://gw.example/v1".into(),
            model: "m".into(),
            headers,
        }
    );
    assert!(shown.contains("x-gateway-key"), "{shown}");
    assert!(!shown.contains("gw-resolved-secret"), "{shown}");
}
