//! The LLM wires.
//!
//! Four traits, one set of types, one switch. A caller names a [`Wire`] and a
//! key and gets back a `Box<dyn Provider>` that can be asked a question:
//!
//! ```no_run
//! # async fn go() -> llm_wires::Result<()> {
//! use llm_wires::{ChatRequest, Wire};
//!
//! let client = llm_wires::build(
//!     Wire::openai("https://api.openai.com/v1", "gpt-4o-mini"),
//!     Some(wire_secret::Secret::from("sk-…")),
//! )?;
//! let answer = client.chat(ChatRequest::ask("You are terse.", "Say hi")).await?;
//! println!("{}", answer.message.content);
//! # Ok(()) }
//! ```
//!
//! Or, on the TypeSafe wire, a `Box<dyn Judge>` that answers typed questions
//! about a state with calibrated probabilities rather than text:
//!
//! ```no_run
//! # async fn go() -> llm_wires::Result<()> {
//! use llm_wires::{Answer, Judgement, Question, Wire};
//!
//! let judge = llm_wires::build_judge(
//!     Wire::typesafe("https://api.typesafe.ai", "jev-latest"),
//!     Some(wire_secret::Secret::from("ts-…")),
//! )?;
//! let verdict = judge
//!     .judge(
//!         Judgement::of("Help! My payouts have been failing for 3 days.")
//!             .ask("is_urgent", Question::noul("Does this convey urgency?")),
//!     )
//!     .await?;
//! if let Answer::Noul { yes } = verdict.answers["is_urgent"] {
//!     println!("urgent with p={yes}");
//! }
//! # Ok(()) }
//! ```
//!
//! Or a `Box<dyn Embed>`, which turns a batch of texts into a vector each,
//! in the order they went out:
//!
//! ```no_run
//! # async fn go() -> llm_wires::Result<()> {
//! use llm_wires::{EmbedRequest, Wire};
//!
//! let embed = llm_wires::build_embed(
//!     Wire::openai("https://api.openai.com/v1", "text-embedding-3-small"),
//!     Some(wire_secret::Secret::from("sk-…")),
//! )?;
//! let answer = embed.embed(EmbedRequest::of(["the first row", "the second"])).await?;
//! assert_eq!(answer.vectors.len(), 2);
//! # Ok(()) }
//! ```
//!
//! Or, on Cloudflare's Workers AI, a `Box<dyn Extract>` that reads typed
//! values out of a state — each the declared type or `null`, never a string
//! to parse:
//!
//! ```no_run
//! # async fn go() -> llm_wires::Result<()> {
//! use llm_wires::{Extraction, Fact, FieldType, Wire};
//!
//! let extract = llm_wires::build_extract(
//!     Wire::workers_ai(
//!         "https://api.cloudflare.com/client/v4",
//!         "your-account-id",
//!         "@cf/cloudflare/clairic",
//!     ),
//!     Some(wire_secret::Secret::from("cf-…")),
//! )?;
//! let found = extract
//!     .extract(
//!         Extraction::of("I paid $649.00 plus $52.10 tax.")
//!             .field("amount_paid", FieldType::number())
//!             .field("tracking_number", FieldType::Text),
//!     )
//!     .await?;
//! if let Fact::Number { value: Some(paid), .. } = found.answers["amount_paid"] {
//!     println!("paid {paid}");
//! }
//! # Ok(()) }
//! ```
//!
//! Four traits and not one with more methods, because a deployment that
//! judges cannot chat, one that chats cannot judge, one that embeds does
//! neither, and one that extracts does none of the three: a single interface
//! would force every implementation to carry methods that always error. The
//! switch stays one — `Wire` names every wire — and the trait a wire speaks is
//! decided at [`build`], [`build_judge`], [`build_embed`] or
//! [`build_extract`], once. One wire may speak several: the OpenAI wire
//! chats, embeds and — through the Decisions API — judges, each a different
//! deployment, and which one a client is was the caller's choice of `build`.
//!
//! ## What this crate is not
//!
//! It knows **wires**, not kinds. There is no notion that `ollama` exists: an
//! ollama deployment is the OpenAI wire at a different endpoint with the
//! constant key `"ollama"`, and knowing that is the caller's job. The fence is
//! a Cargo edge — this crate depends on `wire-secret` and nothing else of its
//! own — because the wire drags HTTP, TLS and SSE in with it, and a caller that
//! only wants to hold a record should not have to link them.
//!
//! ## The stream has no `close`
//!
//! Go's `ChatStream` had `Recv()` (which took no context, so nothing could
//! interrupt it) and `Close()` (which for a long time only flipped a flag,
//! leaking the response body and a pooled connection on every early return).
//! Neither bug is writable here: [`Provider::chat_stream`] hands back a
//! `Stream`, so a caller `select!`s on it against a cancellation the way it
//! would any future, and **dropping the stream drops the response body**,
//! which is what closes the connection. There is nothing to remember to call.

mod anthropic;

/// Logs `what` the first time only for each model, and answers `false`: what
/// a wire leaves out of a request because the model would refuse it is said
/// once a process, never on every call.
pub(crate) fn said_once(model: &str, what: &'static str) -> bool {
    static SAID: std::sync::OnceLock<
        std::sync::Mutex<std::collections::BTreeSet<(String, &'static str)>>,
    > = std::sync::OnceLock::new();
    let said = SAID.get_or_init(Default::default);
    if said
        .lock()
        .map(|mut s| s.insert((model.to_string(), what)))
        .unwrap_or(false)
    {
        tracing::warn!(model, "{what}");
    }
    false
}

mod embedding;
mod error;
mod extraction;
mod http;
mod image;
mod judgement;
mod models;
mod openai;
mod sse;
#[cfg(feature = "test-support")]
pub mod testing;
mod tls;
mod types;
mod typesafe;
mod workers_ai;

use std::collections::BTreeMap;
use std::pin::Pin;

use async_trait::async_trait;
use futures_util::Stream;
use wire_secret::Secret;

/// **What each Anthropic model accepts**, by id: the table the anthropic
/// wire asks before it sends a parameter a model refuses, public so a caller
/// can tell an author the same before a request is made.
pub use anthropic::model as anthropic_model;
pub use embedding::{EmbedRequest, EmbedResponse};
pub use error::{Error, Result, Retry};
pub use extraction::{
    Distribution, DurationUnit, Extracted, Extraction, Fact, Field, FieldType, Interval, Item,
    ListItem, Point, Scale, Span, Step,
};
pub use http::Options;
pub use image::Image;
pub use judgement::{Answer, Judgement, Question, Verdict};
pub use models::{ModelInfo, models};
pub use openai::model as openai_model;
pub use tls::agreed as tls_agreed;
pub use tls::groups as tls_groups;
pub use types::{
    ChatRequest, ChatResponse, Chunk, Finish, Info, Message, Refusal, Replay, Role, Thinking, Tool,
    ToolCall, ToolCallDelta, Usage,
};

/// A streamed turn: chunks in order, then the end.
///
/// Boxed because [`Provider`] is a trait object — the registry above this
/// crate holds one client per configured model and calls them through `dyn`.
pub type ChunkStream = Pin<Box<dyn Stream<Item = Result<Chunk>> + Send>>;

/// One deployment, asked a question.
///
/// A client is one wire at one endpoint for one model: the model is not a
/// request field, so a caller holding a client cannot address a model the
/// operator did not configure.
#[async_trait]
pub trait Provider: Send + Sync {
    /// The whole turn, when it is done.
    async fn chat(&self, req: ChatRequest) -> Result<ChatResponse>;

    /// The turn as it arrives. Dropping the returned stream closes the body.
    async fn chat_stream(&self, req: ChatRequest) -> Result<ChunkStream>;

    /// What this client is, for a pane and a log line. Never a key.
    fn info(&self) -> Info;
}

/// One deployment, asked to judge.
///
/// Beside [`Provider`] and not part of it: a [`Judgement`] is a state and a
/// map of typed questions, a [`Verdict`] is one calibrated answer per
/// question, and nothing in that is a chat. The model is the [`Wire`]'s, as
/// it is for a chat client.
#[async_trait]
pub trait Judge: Send + Sync {
    /// Every question, answered.
    async fn judge(&self, req: Judgement) -> Result<Verdict>;

    /// What this client is, for a pane and a log line. Never a key.
    fn info(&self) -> Info;
}

/// One deployment, asked for vectors.
///
/// Beside [`Provider`] and [`Judge`] and part of neither: a batch of texts
/// goes out and one vector per text comes back, **in the order the texts went
/// out**, and nothing in that is a turn. The model is the [`Wire`]'s, as it is
/// for a chat client — and it matters more here, because a vector is only
/// comparable with vectors from the same model, so an index is one model's and
/// a request field would let a typo mix two of them.
#[async_trait]
pub trait Embed: Send + Sync {
    /// The whole batch, vectorised.
    async fn embed(&self, req: EmbedRequest) -> Result<EmbedResponse>;

    /// What this client is, for a pane and a log line. Never a key.
    fn info(&self) -> Info;
}

/// One deployment, asked to read typed values out of a state.
///
/// Beside [`Provider`], [`Judge`] and [`Embed`] and part of none: an
/// [`Extraction`] is a state and a map of typed fields, an [`Extracted`] is
/// one [`Fact`] per field — the declared type or `null`, with the model's
/// probability of `null` and a confidence — and nothing in that is a turn, a
/// verdict over options, or a vector. The model is the [`Wire`]'s, as it is
/// for every client.
#[async_trait]
pub trait Extract: Send + Sync {
    /// Every field, answered or null.
    async fn extract(&self, req: Extraction) -> Result<Extracted>;

    /// What this client is, for a pane and a log line. Never a key.
    fn info(&self) -> Info;
}

/// Extra headers sent on every request, in a stable order.
///
/// Sorted rather than insertion-ordered so a request is the same bytes twice —
/// which is what makes the request itself pinnable. What they are for: an
/// OpenAI-compatible gateway that needs one header and no new code (Bedrock's
/// `OpenAI-Project`, OpenRouter's `HTTP-Referer` / `X-Title`).
pub type Headers = BTreeMap<String, String>;

/// Which wire, where, and speaking for what.
///
/// The kinds an operator picks in the pane — `openai`, `azure`, `ollama`,
/// `openrouter`, `anthropic`, `typesafe`, `workers_ai` — collapse onto these
/// five; the mapping lives in `domains::llm`, one level up, where the card
/// is. Three of them chat and are built with [`build`]; one judges and is
/// built with [`build_judge`]; the two that speak OpenAI's shape also embed,
/// through [`build_embed`]; one extracts, through [`build_extract`]. The enum is one so that the card keeps one switch, and
/// which trait a wire speaks is settled at `build` rather than by a method
/// that answers [`Error::Cannot`] for ever.
///
/// **`Debug` names a card's headers and never prints their values**: a
/// value may be a key a card resolved from `secret:`, and `Debug` is what a
/// log line, a panic or a test's failure reaches for.
#[derive(Clone, PartialEq, Eq)]
pub enum Wire {
    /// `POST {endpoint}/chat/completions` with a bearer key, or
    /// `POST {endpoint}/embeddings` when it is built with [`build_embed`].
    /// Serves OpenAI itself, a local ollama, OpenRouter, and any gateway that
    /// speaks the same shape.
    ///
    /// **The caller supplies the endpoint; there is no default here.** Go
    /// treated an empty endpoint as "the SDK's base URL" and filled
    /// `https://api.openai.com` back in on the way out, which put one kind's
    /// address inside a switch that is supposed to know only wires.
    /// `domains::llm` already has the per-kind answer —
    /// `SubKind::default_endpoint` behind `effective_endpoint()` — so an
    /// empty endpoint reaching this far is a card that was never resolved,
    /// and [`Error::Missing`] says so at `build` rather than at the socket.
    OpenAi {
        endpoint: String,
        model: String,
        headers: Headers,
    },
    /// The same bodies at Azure's URL: the deployment is in the path, the
    /// api-version in the query, and the key in `Api-Key` rather than
    /// `Authorization`. Chat and embeddings both, the deployment saying which
    /// the operator configured.
    Azure {
        endpoint: String,
        deployment: String,
        api_version: String,
    },
    /// `POST {endpoint}/v1/messages` with the key in `x-api-key`. Anthropic's
    /// own API, and any gateway that speaks Messages at another host — the
    /// operator's `headers` reach every request, `anthropic-version` among
    /// them if the card spells it.
    Anthropic {
        endpoint: String,
        model: String,
        headers: Headers,
    },
    /// `POST {endpoint}/v1/systemone` with a bearer key: TypeSafe's System
    /// One, a [`Judge`] and not a [`Provider`]. The `/v1` is the wire's, as
    /// Anthropic's is; the endpoint on the card is the host.
    TypeSafe {
        endpoint: String,
        model: String,
        headers: Headers,
    },
    /// `POST {endpoint}/decisions` with a bearer key: OpenRouter's Decisions
    /// API, which speaks System One field for field — the same body, the same
    /// answers — so it is TypeSafe's converter at another path, a [`Judge`]
    /// built with [`build_judge`]. The model is OpenRouter's name for a
    /// decider: `typesafe/jev-1.14`, `cloudflare/clef-flash`,
    /// `openai/gpt-6-luna-decisions`. OpenAI's own Decisions API is a
    /// different shape, and is the [`Wire::OpenAi`] arm.
    ///
    /// The endpoint is required, as on every wire;
    /// [`OPENROUTER_DECISIONS_ENDPOINT`] is the one OpenRouter publishes, for
    /// the card to default to. Its `/alpha` is OpenRouter's and the operator's.
    OpenRouterDecisions {
        endpoint: String,
        model: String,
        headers: Headers,
    },
    /// `POST {endpoint}/accounts/{account}/ai/run/{model}` with a bearer
    /// token: Cloudflare Workers AI's REST route, unwrapping Cloudflare's
    /// `{result, success, errors}` envelope. An [`Extract`] today, for Clairic
    /// (`@cf/cloudflare/clairic`), built with [`build_extract`].
    ///
    /// The endpoint is `https://api.cloudflare.com/client/v4` on the card,
    /// the API's version being the operator's as OpenAI's `/v1` is, and a
    /// gateway that serves the same path stands in by being another
    /// endpoint. The model is a path, `@cf/…`, and goes in as written.
    ///
    /// Clef (`@cf/cloudflare/clef`), Cloudflare's decision model on the same
    /// route, would be a [`Judge`] over this variant — an arm in
    /// [`build_judge`] and a converter of its own. That is the next variant's
    /// job and not this one's.
    WorkersAi {
        endpoint: String,
        account: String,
        model: String,
        headers: Headers,
    },
}

impl std::fmt::Debug for Wire {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        /// A card's headers by name, each value shown as `http` shows a
        /// sensitive one.
        struct Names<'a>(&'a Headers);
        impl std::fmt::Debug for Names<'_> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_map()
                    .entries(self.0.keys().map(|k| (k, format_args!("Sensitive"))))
                    .finish()
            }
        }
        match self {
            Wire::OpenAi {
                endpoint,
                model,
                headers,
            } => f
                .debug_struct("OpenAi")
                .field("endpoint", endpoint)
                .field("model", model)
                .field("headers", &Names(headers))
                .finish(),
            Wire::Azure {
                endpoint,
                deployment,
                api_version,
            } => f
                .debug_struct("Azure")
                .field("endpoint", endpoint)
                .field("deployment", deployment)
                .field("api_version", api_version)
                .finish(),
            Wire::Anthropic {
                endpoint,
                model,
                headers,
            } => f
                .debug_struct("Anthropic")
                .field("endpoint", endpoint)
                .field("model", model)
                .field("headers", &Names(headers))
                .finish(),
            Wire::TypeSafe {
                endpoint,
                model,
                headers,
            } => f
                .debug_struct("TypeSafe")
                .field("endpoint", endpoint)
                .field("model", model)
                .field("headers", &Names(headers))
                .finish(),
            Wire::OpenRouterDecisions {
                endpoint,
                model,
                headers,
            } => f
                .debug_struct("OpenRouterDecisions")
                .field("endpoint", endpoint)
                .field("model", model)
                .field("headers", &Names(headers))
                .finish(),
            Wire::WorkersAi {
                endpoint,
                account,
                model,
                headers,
            } => f
                .debug_struct("WorkersAi")
                .field("endpoint", endpoint)
                .field("account", account)
                .field("model", model)
                .field("headers", &Names(headers))
                .finish(),
        }
    }
}

impl Wire {
    /// The name that reaches [`Info::wire`] and an error message.
    pub fn name(&self) -> &'static str {
        match self {
            Wire::OpenAi { .. } => "openai",
            Wire::Azure { .. } => "azure",
            Wire::Anthropic { .. } => "anthropic",
            Wire::TypeSafe { .. } => typesafe::WIRE,
            Wire::OpenRouterDecisions { .. } => typesafe::OPENROUTER,
            Wire::WorkersAi { .. } => workers_ai::WIRE,
        }
    }

    /// The common case: an endpoint and a model, no gateway headers.
    pub fn openai(endpoint: impl Into<String>, model: impl Into<String>) -> Wire {
        Wire::OpenAi {
            endpoint: endpoint.into(),
            model: model.into(),
            headers: Headers::new(),
        }
    }

    /// The common case for Anthropic.
    pub fn anthropic(endpoint: impl Into<String>, model: impl Into<String>) -> Wire {
        Wire::Anthropic {
            endpoint: endpoint.into(),
            model: model.into(),
            headers: Headers::new(),
        }
    }

    /// The common case for TypeSafe.
    pub fn typesafe(endpoint: impl Into<String>, model: impl Into<String>) -> Wire {
        Wire::TypeSafe {
            endpoint: endpoint.into(),
            model: model.into(),
            headers: Headers::new(),
        }
    }

    /// The common case for OpenRouter's Decisions API.
    pub fn openrouter_decisions(endpoint: impl Into<String>, model: impl Into<String>) -> Wire {
        Wire::OpenRouterDecisions {
            endpoint: endpoint.into(),
            model: model.into(),
            headers: Headers::new(),
        }
    }

    /// The common case for Workers AI.
    pub fn workers_ai(
        endpoint: impl Into<String>,
        account: impl Into<String>,
        model: impl Into<String>,
    ) -> Wire {
        Wire::WorkersAi {
            endpoint: endpoint.into(),
            account: account.into(),
            model: model.into(),
            headers: Headers::new(),
        }
    }
}

/// Where OpenRouter serves its Decisions API (alpha, 2026-11): the default
/// for the card that names [`Wire::OpenRouterDecisions`], which fills it in on
/// its side — this crate takes no endpoint it was not handed.
pub const OPENROUTER_DECISIONS_ENDPOINT: &str = "https://openrouter.ai/api/alpha";

/// Azure's version when the card leaves it blank. Go's default, kept: an
/// operator who has not thought about it gets a version that serves tools.
pub const AZURE_DEFAULT_API_VERSION: &str = "2024-08-01-preview";

/// The ONE switch over wires that chat.
///
/// `key` is a [`wire_secret::Secret`] and not a `String` so that a client cannot
/// carry a key anything could print: the body reaches a header value marked
/// sensitive and is never cloned into the struct. `None` is refused for every
/// wire — a local ollama is served by passing the constant `"ollama"`, which
/// is what the server accepts and ignores, so "needs no credential" is a
/// sentence `domains::llm` says about a card and not one this crate has to
/// have an arm for.
pub fn build(wire: Wire, key: Option<Secret>) -> Result<Box<dyn Provider>> {
    build_with(wire, key, &Options::default())
}

/// [`build`], with how long the client waits ([`Options`]).
pub fn build_with(wire: Wire, key: Option<Secret>, opts: &Options) -> Result<Box<dyn Provider>> {
    let name = wire.name();
    let key = key.ok_or(Error::NoKey(name))?;
    match wire {
        Wire::OpenAi {
            endpoint,
            model,
            headers,
        } => {
            require(name, "endpoint", &endpoint)?;
            require(name, "model", &model)?;
            Ok(Box::new(openai::OpenAi::chat_completions(
                &endpoint, &model, &headers, &key, opts,
            )?))
        }
        Wire::Azure {
            endpoint,
            deployment,
            api_version,
        } => {
            require(name, "endpoint", &endpoint)?;
            require(name, "deployment", &deployment)?;
            let version = if api_version.trim().is_empty() {
                AZURE_DEFAULT_API_VERSION
            } else {
                api_version.trim()
            };
            Ok(Box::new(openai::OpenAi::azure(
                &endpoint,
                &deployment,
                version,
                &key,
                opts,
            )?))
        }
        Wire::Anthropic {
            endpoint,
            model,
            headers,
        } => {
            require(name, "endpoint", &endpoint)?;
            require(name, "model", &model)?;
            Ok(Box::new(anthropic::Anthropic::messages(
                &endpoint, &model, &headers, &key, opts,
            )?))
        }
        Wire::TypeSafe { .. } | Wire::OpenRouterDecisions { .. } | Wire::WorkersAi { .. } => {
            Err(Error::Cannot {
                wire: name,
                verb: "chat",
            })
        }
    }
}

/// The switch over wires that judge: TypeSafe's System One, and OpenAI's
/// Decisions API on the OpenAI wire (`POST {endpoint}/decisions`, the way
/// [`build_embed`] reaches `/embeddings` on the same wire).
///
/// The key rule is [`build`]'s: `None` is refused, every wire authenticates.
pub fn build_judge(wire: Wire, key: Option<Secret>) -> Result<Box<dyn Judge>> {
    build_judge_with(wire, key, &Options::default())
}

/// [`build_judge`], with how long the client waits ([`Options`]).
pub fn build_judge_with(wire: Wire, key: Option<Secret>, opts: &Options) -> Result<Box<dyn Judge>> {
    let name = wire.name();
    let key = key.ok_or(Error::NoKey(name))?;
    match wire {
        Wire::TypeSafe {
            endpoint,
            model,
            headers,
        } => {
            require(name, "endpoint", &endpoint)?;
            require(name, "model", &model)?;
            Ok(Box::new(typesafe::TypeSafe::system_one(
                &endpoint, &model, &headers, &key, opts,
            )?))
        }
        // The same body at OpenRouter, so the same client at another path.
        Wire::OpenRouterDecisions {
            endpoint,
            model,
            headers,
        } => {
            require(name, "endpoint", &endpoint)?;
            require(name, "model", &model)?;
            Ok(Box::new(typesafe::TypeSafe::openrouter(
                &endpoint, &model, &headers, &key, opts,
            )?))
        }
        // OpenAI's Decisions API: the OpenAI wire's third body, beside chat
        // and embeddings (`openai/decisions.rs`).
        Wire::OpenAi {
            endpoint,
            model,
            headers,
        } => {
            require(name, "endpoint", &endpoint)?;
            require(name, "model", &model)?;
            Ok(Box::new(openai::Decisions::openai(
                &endpoint, &model, &headers, &key, opts,
            )?))
        }
        Wire::Azure { .. } | Wire::Anthropic { .. } | Wire::WorkersAi { .. } => {
            Err(Error::Cannot {
                wire: name,
                verb: "judge",
            })
        }
    }
}

/// The switch over wires that embed. OpenAI's shape and Azure's URL for it:
/// Anthropic publishes no embeddings API of its own, and TypeSafe judges.
///
/// The key rule is [`build`]'s: `None` is refused, every wire authenticates.
pub fn build_embed(wire: Wire, key: Option<Secret>) -> Result<Box<dyn Embed>> {
    build_embed_with(wire, key, &Options::default())
}

/// [`build_embed`], with how long the client waits ([`Options`]).
pub fn build_embed_with(wire: Wire, key: Option<Secret>, opts: &Options) -> Result<Box<dyn Embed>> {
    let name = wire.name();
    let key = key.ok_or(Error::NoKey(name))?;
    match wire {
        Wire::OpenAi {
            endpoint,
            model,
            headers,
        } => {
            require(name, "endpoint", &endpoint)?;
            require(name, "model", &model)?;
            Ok(Box::new(openai::Embeddings::openai(
                &endpoint, &model, &headers, &key, opts,
            )?))
        }
        Wire::Azure {
            endpoint,
            deployment,
            api_version,
        } => {
            require(name, "endpoint", &endpoint)?;
            require(name, "deployment", &deployment)?;
            let version = if api_version.trim().is_empty() {
                AZURE_DEFAULT_API_VERSION
            } else {
                api_version.trim()
            };
            Ok(Box::new(openai::Embeddings::azure(
                &endpoint,
                &deployment,
                version,
                &key,
                opts,
            )?))
        }
        Wire::Anthropic { .. }
        | Wire::TypeSafe { .. }
        | Wire::OpenRouterDecisions { .. }
        | Wire::WorkersAi { .. } => Err(Error::Cannot {
            wire: name,
            verb: "embed",
        }),
    }
}

/// The switch over wires that extract. One arm today, Workers AI for
/// Clairic, in [`build`]'s shape so that a second is an arm.
///
/// The key rule is [`build`]'s: `None` is refused, every wire authenticates.
pub fn build_extract(wire: Wire, key: Option<Secret>) -> Result<Box<dyn Extract>> {
    build_extract_with(wire, key, &Options::default())
}

/// [`build_extract`], with how long the client waits ([`Options`]).
pub fn build_extract_with(
    wire: Wire,
    key: Option<Secret>,
    opts: &Options,
) -> Result<Box<dyn Extract>> {
    let name = wire.name();
    let key = key.ok_or(Error::NoKey(name))?;
    match wire {
        Wire::WorkersAi {
            endpoint,
            account,
            model,
            headers,
        } => {
            require(name, "endpoint", &endpoint)?;
            require(name, "account", &account)?;
            require(name, "model", &model)?;
            Ok(Box::new(workers_ai::WorkersAi::run(
                &endpoint, &account, &model, &headers, &key, opts,
            )?))
        }
        Wire::OpenAi { .. }
        | Wire::Azure { .. }
        | Wire::Anthropic { .. }
        | Wire::TypeSafe { .. }
        | Wire::OpenRouterDecisions { .. } => Err(Error::Cannot {
            wire: name,
            verb: "extract",
        }),
    }
}

fn require(wire: &'static str, field: &'static str, value: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(Error::Missing { wire, field });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_wire_needs_a_key() {
        for wire in [
            Wire::openai("https://api.openai.com/v1", "gpt-4o"),
            Wire::Azure {
                endpoint: "https://x.openai.azure.com".into(),
                deployment: "gpt-4o".into(),
                api_version: String::new(),
            },
            Wire::anthropic("https://api.anthropic.com", "claude-sonnet-4"),
        ] {
            let name = wire.name();
            match build(wire, None) {
                Err(Error::NoKey(got)) => assert_eq!(got, name),
                other => panic!("{name}: expected NoKey, got {other:?}", other = other.err()),
            }
        }
        match build_judge(
            Wire::typesafe("https://api.typesafe.ai", "jev-latest"),
            None,
        ) {
            Err(Error::NoKey(got)) => assert_eq!(got, "typesafe"),
            other => panic!("typesafe: expected NoKey, got {:?}", other.err()),
        }
        match build_embed(
            Wire::openai("https://api.openai.com/v1", "text-embedding-3-small"),
            None,
        ) {
            Err(Error::NoKey(got)) => assert_eq!(got, "openai"),
            other => panic!("openai embeddings: expected NoKey, got {:?}", other.err()),
        }
        match build_extract(clairic(), None) {
            Err(Error::NoKey(got)) => assert_eq!(got, "workers_ai"),
            other => panic!("workers_ai: expected NoKey, got {:?}", other.err()),
        }
    }

    fn clairic() -> Wire {
        Wire::workers_ai(
            "https://api.cloudflare.com/client/v4",
            "acc123",
            "@cf/cloudflare/clairic",
        )
    }

    #[test]
    fn a_wire_built_for_the_trait_it_does_not_speak_is_refused_by_name() {
        // The whole of "a separate trait, never extra methods on Provider":
        // the refusal is one error at build, not a method that always fails.
        match build(
            Wire::typesafe("https://api.typesafe.ai", "jev-latest"),
            Some(Secret::from("k")),
        ) {
            Err(Error::Cannot { wire, verb }) => {
                assert_eq!((wire, verb), ("typesafe", "chat"));
            }
            other => panic!("expected Cannot, got {:?}", other.err()),
        }
        // OpenAI judges through its Decisions API; the deployment says
        // which body, as it says embeddings on the same wire.
        assert!(
            build_judge(
                Wire::openai("https://api.openai.com/v1", "gpt-6-luna"),
                Some(Secret::from("k"))
            )
            .is_ok()
        );
        for wire in [
            Wire::anthropic("https://api.anthropic.com", "claude-sonnet-4"),
            Wire::Azure {
                endpoint: "https://x.openai.azure.com".into(),
                deployment: "gpt-4o".into(),
                api_version: String::new(),
            },
        ] {
            let name = wire.name();
            match build_judge(wire, Some(Secret::from("k"))) {
                Err(Error::Cannot { wire, verb }) => assert_eq!((wire, verb), (name, "judge")),
                other => panic!("{name}: expected Cannot, got {:?}", other.err()),
            }
        }
        // And the third trait keeps the same shape: the wires that do not
        // publish an embeddings endpoint say so once, at build.
        for wire in [
            Wire::anthropic("https://api.anthropic.com", "claude-sonnet-4"),
            Wire::typesafe("https://api.typesafe.ai", "jev-latest"),
        ] {
            let name = wire.name();
            match build_embed(wire, Some(Secret::from("k"))) {
                Err(Error::Cannot { wire, verb }) => assert_eq!((wire, verb), (name, "embed")),
                other => panic!("{name}: expected Cannot, got {:?}", other.err()),
            }
        }
        assert_eq!(
            Error::Cannot {
                wire: "typesafe",
                verb: "chat"
            }
            .to_string(),
            "the typesafe wire cannot chat"
        );
        assert_eq!(
            Error::Cannot {
                wire: "anthropic",
                verb: "embed"
            }
            .to_string(),
            "the anthropic wire cannot embed"
        );
        // The fourth: Workers AI extracts and does nothing else, and nothing
        // else extracts.
        type Door = fn(Wire) -> Result<()>;
        let doors: [(&str, Door); 3] = [
            ("chat", |w| build(w, Some(Secret::from("k"))).map(drop)),
            ("judge", |w| {
                build_judge(w, Some(Secret::from("k"))).map(drop)
            }),
            ("embed", |w| {
                build_embed(w, Some(Secret::from("k"))).map(drop)
            }),
        ];
        for (want, door) in doors {
            match door(clairic()) {
                Err(Error::Cannot { wire, verb }) => assert_eq!((wire, verb), ("workers_ai", want)),
                other => panic!("workers_ai {want}: expected Cannot, got {:?}", other.err()),
            }
        }
        for wire in [
            Wire::openai("https://api.openai.com/v1", "gpt-4o"),
            Wire::anthropic("https://api.anthropic.com", "claude-sonnet-4"),
            Wire::typesafe("https://api.typesafe.ai", "jev-latest"),
            Wire::Azure {
                endpoint: "https://x.openai.azure.com".into(),
                deployment: "gpt-4o".into(),
                api_version: String::new(),
            },
        ] {
            let name = wire.name();
            match build_extract(wire, Some(Secret::from("k"))) {
                Err(Error::Cannot { wire, verb }) => assert_eq!((wire, verb), (name, "extract")),
                other => panic!("{name}: expected Cannot, got {:?}", other.err()),
            }
        }
    }

    #[test]
    fn ollama_is_the_openai_wire_with_a_constant_key() {
        // The whole of "a local ollama needs no credential", from this crate's
        // side: there is no arm for it.
        let client = build(
            Wire::openai("http://localhost:11434/v1", "llama3.2:3b"),
            Some(Secret::from("ollama")),
        )
        .expect("a local ollama builds");
        assert_eq!(client.info().wire, "openai");
        assert_eq!(client.info().model, "llama3.2:3b");
        assert_eq!(client.info().endpoint, "http://localhost:11434/v1");
    }

    #[test]
    fn each_wire_reports_what_it_was_built_from() {
        let client = build(
            Wire::anthropic("https://api.anthropic.com", "claude-sonnet-4"),
            Some(Secret::from("sk-ant-x")),
        )
        .expect("the anthropic wire is built");
        assert_eq!(client.info().wire, "anthropic");
        assert_eq!(client.info().model, "claude-sonnet-4");
        assert_eq!(client.info().endpoint, "https://api.anthropic.com");

        let judge = build_judge(
            Wire::typesafe("https://api.typesafe.ai", "jev-latest"),
            Some(Secret::from("ts-x")),
        )
        .expect("the typesafe wire is built");
        assert_eq!(judge.info().wire, "typesafe");
        assert_eq!(judge.info().model, "jev-latest");
        assert_eq!(judge.info().endpoint, "https://api.typesafe.ai");

        let extract = build_extract(clairic(), Some(Secret::from("cf-x")))
            .expect("the workers_ai wire is built");
        assert_eq!(extract.info().wire, "workers_ai");
        assert_eq!(extract.info().model, "@cf/cloudflare/clairic");
        assert_eq!(
            extract.info().endpoint,
            "https://api.cloudflare.com/client/v4"
        );
    }

    #[test]
    fn a_wire_missing_a_field_is_refused_before_a_socket_is_opened() {
        let cases: Vec<(Wire, &str)> = vec![
            (Wire::openai("", "gpt-4o"), "endpoint"),
            (Wire::anthropic("", "claude-sonnet-4"), "endpoint"),
            (Wire::anthropic("https://api.anthropic.com", ""), "model"),
            (Wire::openai("https://api.openai.com/v1", "  "), "model"),
            (Wire::typesafe("", "jev-latest"), "endpoint"),
            (Wire::typesafe("https://api.typesafe.ai", ""), "model"),
            (
                Wire::workers_ai("", "acc123", "@cf/cloudflare/clairic"),
                "endpoint",
            ),
            (
                Wire::workers_ai(
                    "https://api.cloudflare.com/client/v4",
                    " ",
                    "@cf/cloudflare/clairic",
                ),
                "account",
            ),
            (
                Wire::workers_ai("https://api.cloudflare.com/client/v4", "acc123", ""),
                "model",
            ),
            (
                Wire::Azure {
                    // Azure's default endpoint is empty on the card: there is
                    // no host to guess, so it must be asked for.
                    endpoint: String::new(),
                    deployment: "gpt-4o".into(),
                    api_version: String::new(),
                },
                "endpoint",
            ),
            (
                Wire::Azure {
                    endpoint: "https://x.openai.azure.com".into(),
                    deployment: String::new(),
                    api_version: String::new(),
                },
                "deployment",
            ),
        ];
        for (wire, want) in cases {
            // Every door the wire has: an empty endpoint is a card nobody
            // resolved whichever trait it was built for, so each build that
            // accepts this wire must refuse it by the same field name.
            let doors: Vec<Result<()>> = match wire {
                Wire::TypeSafe { .. } | Wire::OpenRouterDecisions { .. } => {
                    vec![build_judge(wire, Some(Secret::from("k"))).map(drop)]
                }
                Wire::WorkersAi { .. } => {
                    vec![build_extract(wire, Some(Secret::from("k"))).map(drop)]
                }
                // Anthropic has one door here; the two that speak OpenAI's
                // shape have both, and the field is refused on each.
                Wire::Anthropic { .. } => vec![build(wire, Some(Secret::from("k"))).map(drop)],
                _ => vec![
                    build(wire.clone(), Some(Secret::from("k"))).map(drop),
                    build_embed(wire, Some(Secret::from("k"))).map(drop),
                ],
            };
            for got in doors {
                match got {
                    Err(Error::Missing { field, .. }) => assert_eq!(field, want),
                    other => panic!("expected Missing {want}, got {:?}", other.err()),
                }
            }
        }
    }
}
