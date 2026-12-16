//! **What a provider lists**: `GET …/models`, read into one shape.
//!
//! A card that names a model by hand names it wrong: a typo, a retired id, an
//! alias that now means something else. Every provider an operator is likely
//! to configure answers a list — OpenAI, OpenRouter, subq and a local ollama
//! at `{endpoint}/models` in OpenAI's shape, Anthropic at `{endpoint}/v1/models`
//! in its own — so the picker can be filled from the provider and not from
//! memory.
//!
//! **What the list says, and nothing it does not.** OpenRouter's entries carry
//! a name, a context length, a price and the parameters a model takes; OpenAI's
//! carry an id and a date; Anthropic's an id, a display name and a date. A
//! field the provider did not send is `None`, never a guess, so a caller can
//! tell "no tools" from "the list does not say".
//!
//! Beside the traits and part of none: a list is one GET, made with the same
//! key and headers the wire's clients carry, and it is a function of the
//! [`Wire`] rather than a method, because the wires that cannot list (Azure,
//! whose deployments are the operator's own names; the deciders; Workers AI)
//! answer [`Error::Cannot`] here and nowhere else.

use reqwest::header::{AUTHORIZATION, HeaderValue};
use serde::{Deserialize, Serialize};
use wire_secret::Secret;

use crate::{Error, Result, Wire, http};

/// One model a provider lists.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// What a card names: the id the provider takes in a request.
    pub id: String,
    /// The provider's own name for it, where it gives one.
    pub name: Option<String>,
    /// The context window in tokens, where the list carries one.
    pub context: Option<u64>,
    /// USD per million input tokens, where the list carries a price.
    pub price_in: Option<f64>,
    /// USD per million output tokens, where the list carries a price.
    pub price_out: Option<f64>,
    /// When the provider published it, in seconds since the epoch.
    pub created: Option<i64>,
    /// Whether it takes tools, where the list says.
    pub tools: Option<bool>,
    /// Whether it reasons, where the list says.
    pub reasoning: Option<bool>,
    /// Whether it reads images, where the list says.
    pub vision: Option<bool>,
}

/// How many pages of Anthropic's list are read before stopping: a thousand
/// models a page, so a list that pages past this is not a list of models.
const ANTHROPIC_PAGES: usize = 20;

/// **Every model `wire`'s provider lists**, in the order it lists them.
///
/// The key rule is [`build`](crate::build)'s: `None` is refused, and a local
/// ollama is listed with the constant key it ignores. The wire's model field
/// is not read — a list is of every model, not of the one the card names.
pub async fn models(wire: &Wire, key: Option<Secret>) -> Result<Vec<ModelInfo>> {
    let name = wire.name();
    let key = key.ok_or(Error::NoKey(name))?;
    match wire {
        Wire::OpenAi {
            endpoint, headers, ..
        } => {
            require(name, endpoint)?;
            let mut map = http::extra(name, headers)?;
            map.insert(AUTHORIZATION, http::key_header(name, &key, "Bearer ")?);
            let client = http::client(map, &crate::Options::default())?;
            let url = http::join(endpoint, "models", None)?;
            let body: OpenAiList = http::get_json(&client, &url).await?.json().await?;
            Ok(body.data.into_iter().map(OpenAiModel::into_info).collect())
        }
        Wire::Anthropic {
            endpoint, headers, ..
        } => {
            require(name, endpoint)?;
            let mut map = http::extra(name, headers)?;
            if !map.contains_key(&crate::anthropic::VERSION_HEADER) {
                map.insert(
                    crate::anthropic::VERSION_HEADER,
                    HeaderValue::from_static(crate::anthropic::VERSION),
                );
            }
            map.insert(crate::anthropic::API_KEY, http::key_header(name, &key, "")?);
            let client = http::client(map, &crate::Options::default())?;
            let mut out = Vec::new();
            let mut after: Option<String> = None;
            for _ in 0..ANTHROPIC_PAGES {
                let mut url = http::join(endpoint, "v1/models", Some(("limit", "1000")))?;
                if let Some(id) = &after {
                    url.query_pairs_mut().append_pair("after_id", id);
                }
                let page: AnthropicPage = http::get_json(&client, &url).await?.json().await?;
                out.extend(page.data.into_iter().map(|m| ModelInfo {
                    id: m.id,
                    name: m.display_name,
                    ..ModelInfo::default()
                }));
                match (page.has_more, page.last_id) {
                    (true, Some(last)) => after = Some(last),
                    _ => break,
                }
            }
            Ok(out)
        }
        Wire::Azure { .. }
        | Wire::TypeSafe { .. }
        | Wire::OpenRouterDecisions { .. }
        | Wire::WorkersAi { .. } => Err(Error::Cannot {
            wire: name,
            verb: "list models",
        }),
    }
}

fn require(wire: &'static str, endpoint: &str) -> Result<()> {
    match endpoint.trim().is_empty() {
        true => Err(Error::Missing {
            wire,
            field: "endpoint",
        }),
        false => Ok(()),
    }
}

/// OpenAI's list, and OpenRouter's, which is the same envelope with more in
/// each entry.
#[derive(Deserialize)]
struct OpenAiList {
    #[serde(default)]
    data: Vec<OpenAiModel>,
}

#[derive(Deserialize)]
struct OpenAiModel {
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    created: Option<i64>,
    /// OpenRouter's.
    #[serde(default)]
    context_length: Option<u64>,
    /// OpenRouter's: USD per token, as decimal strings.
    #[serde(default)]
    pricing: Option<Pricing>,
    /// OpenRouter's: the request parameters the model takes.
    #[serde(default)]
    supported_parameters: Option<Vec<String>>,
    /// OpenRouter's: what it reads.
    #[serde(default)]
    architecture: Option<Architecture>,
}

#[derive(Deserialize)]
struct Pricing {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    completion: Option<String>,
}

#[derive(Deserialize)]
struct Architecture {
    #[serde(default)]
    input_modalities: Option<Vec<String>>,
}

impl OpenAiModel {
    fn into_info(self) -> ModelInfo {
        // Per token in the list, per million on the card: the unit a person
        // compares prices in. A price the provider wrote as nonsense is none.
        let per_million = |p: Option<&String>| {
            p.and_then(|s| s.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map(|v| v * 1_000_000.0)
        };
        let takes = |what: &str| {
            self.supported_parameters
                .as_ref()
                .map(|p| p.iter().any(|x| x == what))
        };
        ModelInfo {
            price_in: per_million(self.pricing.as_ref().and_then(|p| p.prompt.as_ref())),
            price_out: per_million(self.pricing.as_ref().and_then(|p| p.completion.as_ref())),
            tools: takes("tools"),
            reasoning: takes("reasoning"),
            vision: self
                .architecture
                .as_ref()
                .and_then(|a| a.input_modalities.as_ref())
                .map(|m| m.iter().any(|x| x == "image")),
            id: self.id,
            name: self.name,
            context: self.context_length,
            created: self.created,
        }
    }
}

/// One page of Anthropic's list.
#[derive(Deserialize)]
struct AnthropicPage {
    #[serde(default)]
    data: Vec<AnthropicModel>,
    #[serde(default)]
    has_more: bool,
    #[serde(default)]
    last_id: Option<String>,
}

#[derive(Deserialize)]
struct AnthropicModel {
    id: String,
    #[serde(default)]
    display_name: Option<String>,
}
