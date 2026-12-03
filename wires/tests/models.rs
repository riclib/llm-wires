//! `models()`: what a provider lists, read into one shape (solid #3980).
//!
//! The pins are on the bytes, as every wire's are: which path, which method,
//! which headers went out, and what came back from a recorded list.

use std::collections::BTreeMap;

use llm_wires::testing::{Reply, fixture, fixture_seq};
use llm_wires::{Error, ModelInfo, Wire, models};
use wire_secret::Secret;

/// OpenRouter's shape: the OpenAI envelope, each entry carrying a name, a
/// context length, per-token prices as strings, the parameters it takes and
/// what it reads. The second is a plain OpenAI entry, an id and a date.
const LIST: &str = r#"{"data":[
  {"id":"anthropic/claude-sonnet-4.5","name":"Anthropic: Claude Sonnet 4.5","created":1759161676,
   "context_length":1000000,
   "pricing":{"prompt":"0.000003","completion":"0.000015"},
   "supported_parameters":["max_tokens","tools","reasoning","temperature"],
   "architecture":{"input_modalities":["text","image"]}},
  {"id":"gpt-4o-mini","object":"model","created":1721172741,"owned_by":"system"}
]}"#;

/// **Pin: the OpenAI wire lists at `{endpoint}/models`, with its key and
/// headers, and reads what the list carries — no more.** The OpenRouter
/// entry's price is per million on the way out, and what it takes and reads
/// is said; the plain entry says none of that, as `None` and never `false`.
#[tokio::test]
async fn the_openai_wire_lists_its_models_with_the_key_and_what_each_carries() {
    let f = fixture(Reply::Json(LIST)).await;
    let mut headers = BTreeMap::new();
    headers.insert("X-Title".to_string(), "solid".to_string());
    let wire = Wire::OpenAi {
        endpoint: f.endpoint(),
        model: String::new(),
        headers,
    };
    let list = models(&wire, Some(Secret::from("sk-test-key")))
        .await
        .unwrap();

    let seen = f.request();
    assert_eq!(seen.method, "GET");
    assert_eq!(seen.path, "/v1/models");
    assert_eq!(seen.header("authorization"), Some("Bearer sk-test-key"));
    assert_eq!(seen.header("x-title"), Some("solid"));

    assert_eq!(list.len(), 2);
    let routed = &list[0];
    assert_eq!(routed.id, "anthropic/claude-sonnet-4.5");
    assert_eq!(routed.name.as_deref(), Some("Anthropic: Claude Sonnet 4.5"));
    assert_eq!(routed.context, Some(1_000_000));
    assert_eq!(routed.price_in.map(|p| (p * 1000.0).round()), Some(3000.0));
    assert_eq!(
        routed.price_out.map(|p| (p * 1000.0).round()),
        Some(15000.0)
    );
    assert_eq!(
        (routed.tools, routed.reasoning, routed.vision),
        (Some(true), Some(true), Some(true))
    );
    assert_eq!(
        list[1],
        ModelInfo {
            id: "gpt-4o-mini".into(),
            created: Some(1_721_172_741),
            ..ModelInfo::default()
        }
    );
}

const PAGE_ONE: &str = r#"{"data":[
  {"type":"model","id":"claude-opus-4-5-20251101","display_name":"Claude Opus 4.5","created_at":"2025-11-01T00:00:00Z"}
],"has_more":true,"first_id":"claude-opus-4-5-20251101","last_id":"claude-opus-4-5-20251101"}"#;

const PAGE_TWO: &str = r#"{"data":[
  {"type":"model","id":"claude-haiku-4-5-20251001","display_name":"Claude Haiku 4.5","created_at":"2025-10-01T00:00:00Z"}
],"has_more":false,"first_id":"claude-haiku-4-5-20251001","last_id":"claude-haiku-4-5-20251001"}"#;

/// **Pin: the Anthropic wire lists at `{endpoint}/v1/models`, with
/// `x-api-key` and `anthropic-version`, and follows `has_more` by
/// `after_id`** until the list says it is done.
#[tokio::test]
async fn the_anthropic_wire_lists_every_page() {
    let f = fixture_seq(&[PAGE_ONE, PAGE_TWO]).await;
    let wire = Wire::anthropic(f.root(), "");
    let list = models(&wire, Some(Secret::from("sk-ant-test")))
        .await
        .unwrap();

    let seen = f.requests();
    assert_eq!(seen.len(), 2, "two pages, two requests");
    assert_eq!(seen[0].method, "GET");
    assert_eq!(seen[0].path, "/v1/models");
    assert_eq!(seen[0].query, "limit=1000");
    assert_eq!(seen[0].header("x-api-key"), Some("sk-ant-test"));
    assert!(seen[0].header("anthropic-version").is_some());
    assert_eq!(
        seen[1].query,
        "limit=1000&after_id=claude-opus-4-5-20251101"
    );

    let ids: Vec<&str> = list.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(
        ids,
        ["claude-opus-4-5-20251101", "claude-haiku-4-5-20251001"]
    );
    assert_eq!(list[0].name.as_deref(), Some("Claude Opus 4.5"));
}

/// **Pin: a refused list is the provider's error, and the key is in none of
/// it**; a wire that cannot list says so; no key is refused before a socket.
#[tokio::test]
async fn a_refused_list_is_the_providers_error_and_never_the_key() {
    let f = fixture(Reply::Status(
        401,
        r#"{"error":{"message":"Incorrect API key provided","type":"invalid_request_error"}}"#,
    ))
    .await;
    let wire = Wire::openai(f.endpoint(), "");
    let err = models(&wire, Some(Secret::from("sk-secret-body")))
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Api { status: 401, .. }), "{err:?}");
    assert!(!format!("{err} {err:?}").contains("sk-secret-body"));

    let azure = Wire::Azure {
        endpoint: "https://x.openai.azure.com".into(),
        deployment: "d".into(),
        api_version: String::new(),
    };
    let err = models(&azure, Some(Secret::from("k"))).await.unwrap_err();
    assert!(
        matches!(err, Error::Cannot { wire: "azure", .. }),
        "{err:?}"
    );

    let err = models(&Wire::openai("http://127.0.0.1:1/v1", ""), None)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NoKey("openai")), "{err:?}");
}
