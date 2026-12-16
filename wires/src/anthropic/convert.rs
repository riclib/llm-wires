//! `ChatRequest` → the messages body, and back.
//!
//! The port of Go's `anthropic/convert.go`, which was a mapping onto the
//! vendor SDK's types; here it is the JSON itself, because that is what the
//! pins are about.
//!
//! Four things this wire does that the OpenAI one does not, and they are the
//! whole of why it is a second wire rather than a flag:
//!
//! - the **system prompt is its own field**, a list of text blocks, not the
//!   first message;
//! - **`max_tokens` is required**, so there is a default here and nowhere else;
//! - a tool call is a **`tool_use` content block** whose input is a JSON
//!   object, and its answer a `tool_result` block on a *user* turn;
//! - **`cache_stable_prefix` is acted on**: it becomes a `cache_control`
//!   breakpoint, and this is the only wire where the flag changes a byte —
//!   on the last stable system block, with `system_volatile` its own block
//!   after it.

use serde::{Deserialize, Serialize};

use crate::{
    ChatRequest, ChatResponse, Error, Finish, Message, Replay, Result, Role, Thinking, ToolCall,
    Usage, http,
};

use super::DEFAULT_MAX_TOKENS;

// ---------------------------------------------------------------- the request

/// The body, exactly as it goes out.
#[derive(Debug, Serialize)]
pub(crate) struct Request {
    model: String,
    /// Required by this wire, always sent.
    max_tokens: u32,
    messages: Vec<WireMessage>,
    /// A list of text blocks, not a string: a `cache_control` breakpoint has
    /// to land on a block, and the last one is where it lands.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    system: Vec<TextBlock>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    /// **[`ChatRequest::thinking`]**, half of it (solid #3783): `disabled`
    /// for `off` where the model takes it, `adaptive` for the others where it
    /// thinks adaptively ([`super::model`]); nothing otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<ThinkingMode>,
    /// The other half: `low`, `medium` or `high` as `effort`, where the
    /// model takes it.
    #[serde(skip_serializing_if = "Option::is_none")]
    output_config: Option<OutputConfig>,
    #[serde(skip_serializing_if = "is_false")]
    stream: bool,
}

impl Request {
    /// The `anthropic-beta` this body needs, if any: [`BINDING_BETA`] when a
    /// turn goes back with its thinking.
    pub(crate) fn beta(&self) -> Option<&'static str> {
        self.thinking
            .as_ref()
            .and_then(|t| t.block_binding.as_ref())
            .map(|_| BINDING_BETA)
    }
}

#[derive(Debug, Serialize)]
struct ThinkingMode {
    #[serde(rename = "type")]
    kind: &'static str,
    /// **`summarized`, where the model takes it** (solid #3979): from 4.7
    /// the default is `omitted`, which streams thinking blocks with no text,
    /// and a caller that shows the reasoning shows nothing.
    #[serde(skip_serializing_if = "Option::is_none")]
    display: Option<&'static str>,
    /// **`drop_block` beside a turn sent back as it came** (solid #3979, S2
    /// of llm-wires#8's read): a block the provider will not take back — a
    /// prefix the caller edited, a turn the model cannot read — is dropped,
    /// the request going on without that reasoning as it did before any was
    /// sent, rather than refused with a 400. Rides [`BINDING_BETA`].
    #[serde(skip_serializing_if = "Option::is_none")]
    block_binding: Option<BlockBinding>,
}

#[derive(Debug, Serialize)]
struct BlockBinding {
    prefix_mismatch_behavior: &'static str,
}

/// The beta [`ThinkingMode::block_binding`] needs, on a request that carries
/// it and no other.
pub(crate) const BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";

impl ThinkingMode {
    fn disabled() -> ThinkingMode {
        ThinkingMode {
            kind: "disabled",
            display: None,
            block_binding: None,
        }
    }

    /// Adaptive, asking for the reasoning's text where `model` can be asked.
    fn adaptive(model: &str) -> ThinkingMode {
        ThinkingMode {
            kind: "adaptive",
            display: super::model::takes_display(model).then_some("summarized"),
            block_binding: None,
        }
    }
}

#[derive(Debug, Serialize)]
struct OutputConfig {
    effort: &'static str,
}

#[allow(clippy::trivially_copy_pass_by_ref)] // serde's skip_serializing_if shape
fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Debug, Serialize)]
struct TextBlock {
    #[serde(rename = "type")]
    kind: &'static str,
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<CacheControl>,
}

impl TextBlock {
    fn new(text: String) -> TextBlock {
        TextBlock {
            kind: "text",
            text,
            cache_control: None,
        }
    }
}

/// The one prompt-cache breakpoint shape this wire has.
#[derive(Debug, Serialize)]
struct CacheControl {
    #[serde(rename = "type")]
    kind: &'static str,
}

impl CacheControl {
    fn ephemeral() -> CacheControl {
        CacheControl { kind: "ephemeral" }
    }
}

#[derive(Debug, Serialize)]
struct WireMessage {
    role: &'static str,
    content: Content,
}

/// A turn's content: built here, or sent back exactly as the wire returned
/// it ([`Replay`], solid #3979).
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum Content {
    Blocks(Vec<Block>),
    Verbatim(Vec<serde_json::Value>),
}

impl From<Vec<Block>> for Content {
    fn from(blocks: Vec<Block>) -> Content {
        Content::Blocks(blocks)
    }
}

/// A content block on the way out. One enum rather than three structs so a
/// turn's blocks keep their order in one `Vec`.
#[derive(Debug, Serialize)]
#[serde(tag = "type")]
enum Block {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        /// A JSON **object**, not the argument text: this wire takes the
        /// parsed input, which is why [`request`] can fail.
        input: serde_json::Value,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: String,
        content: String,
    },
    /// An image, as base64 with its media type: this wire takes no URL here.
    #[serde(rename = "image")]
    Image { source: ImageSource },
}

#[derive(Debug, Serialize)]
struct ImageSource {
    #[serde(rename = "type")]
    kind: &'static str,
    media_type: String,
    data: String,
}

#[derive(Debug, Serialize)]
struct WireTool {
    name: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    description: String,
    /// The caller's JSON Schema, verbatim. Go sent only `properties` and
    /// `required` and dropped everything else in the schema — `$defs`, nested
    /// object types, `additionalProperties` — which silently widened every
    /// tool this wire served.
    input_schema: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<CacheControl>,
}

#[derive(Debug, Serialize)]
struct ToolChoice {
    #[serde(rename = "type")]
    kind: &'static str,
    name: String,
}

/// The request, ready to serialize.
///
/// Fails only on a tool call whose arguments are not JSON — see
/// [`tool_use_input`].
pub(crate) fn request(req: ChatRequest, model: &str, stream: bool) -> Result<Request> {
    // The system prompt, plus any system message in the transcript. Go dropped
    // those messages on the floor; folding them in is the same content the
    // OpenAI wire would have sent, hoisted to where this wire keeps it.
    let mut system: Vec<TextBlock> = Vec::new();
    if !req.system.is_empty() {
        system.push(TextBlock::new(req.system));
    }
    // The volatile tail is pushed after the breakpoint below, so a hoisted
    // system message stays on the stable side of it.
    let volatile = req.system_volatile;

    let mut messages: Vec<WireMessage> = Vec::new();
    // Whether a turn went back as it came, so its thinking is checked.
    let mut replayed = false;
    for (i, m) in req.messages.into_iter().enumerate() {
        match m.role {
            Role::System => {
                if !m.content.is_empty() {
                    system.push(TextBlock::new(m.content));
                }
            }
            Role::User => {
                // Every turn in the transcript goes out, empty content and
                // all — the OpenAI wire sends it, and one `ChatRequest` must
                // not become a different conversation depending on which wire
                // takes it. This wire refuses an empty text block, and that
                // refusal is the provider's to make: dropping the turn here
                // would answer a question nobody asked it, silently.
                let mut content = Vec::with_capacity(m.images.len() + 1);
                for (j, img) in m.images.iter().enumerate() {
                    let (media_type, data) = img.base64_parts().ok_or_else(|| Error::Invalid {
                        wire: "anthropic",
                        what: format!(
                            "message {i}, image {j}: a data URL that is not base64; \
                             this wire takes the bytes"
                        ),
                    })?;
                    content.push(Block::Image {
                        source: ImageSource {
                            kind: "base64",
                            media_type: media_type.to_string(),
                            data: data.to_string(),
                        },
                    });
                }
                content.push(Block::Text { text: m.content });
                messages.push(WireMessage {
                    role: "user",
                    content: content.into(),
                });
            }
            Role::Assistant => {
                // **The turn as it came, when there is one** (solid #3979,
                // B1 of llm-wires#8's read): every block in the order the
                // model wrote it, thinking interleaved with its text and calls,
                // because a signature is made over the turn as it was. One
                // this wire cannot read is rebuilt from the fields below, its
                // thinking dropped, as before there was any.
                if let Some(blocks) = m.replay.as_ref().and_then(verbatim) {
                    replayed = true;
                    messages.push(WireMessage {
                        role: "assistant",
                        content: Content::Verbatim(blocks),
                    });
                    continue;
                }
                let has_calls = !m.tool_calls.is_empty();
                let mut content = Vec::with_capacity(m.tool_calls.len() + 1);
                // The same sentence, and its one exception: an assistant turn
                // that is ONLY tool calls has no text block at all, because an
                // empty one beside them is what this wire rejects. With no
                // calls beside it, an empty turn goes out like the user's.
                if !m.content.is_empty() || !has_calls {
                    content.push(Block::Text { text: m.content });
                }
                for tc in m.tool_calls {
                    content.push(Block::ToolUse {
                        input: tool_use_input(&tc)?,
                        id: tc.id,
                        name: tc.name,
                    });
                }
                messages.push(WireMessage {
                    role: "assistant",
                    content: content.into(),
                });
            }
            Role::Tool => {
                // A tool result is a user turn on this wire, and parallel
                // results belong in ONE turn: splitting them across
                // consecutive user messages is what teaches a model to stop
                // making parallel calls. The transcript spells one message per
                // result, so consecutive ones fold together here.
                let block = Block::ToolResult {
                    tool_use_id: m.tool_call_id.unwrap_or_default(),
                    content: m.content,
                };
                match messages.last_mut() {
                    Some(WireMessage {
                        role: "user",
                        content: Content::Blocks(last),
                    }) if last.iter().all(|b| matches!(b, Block::ToolResult { .. })) => {
                        last.push(block);
                    }
                    _ => messages.push(WireMessage {
                        role: "user",
                        content: vec![block].into(),
                    }),
                }
            }
        }
    }

    let has_tools = !req.tools.is_empty();
    let mut tools: Vec<WireTool> = req
        .tools
        .into_iter()
        .map(|t| WireTool {
            name: t.name,
            description: t.description,
            input_schema: if t.parameters.is_null() {
                serde_json::json!({"type": "object", "properties": {}})
            } else {
                t.parameters
            },
            cache_control: None,
        })
        .collect();

    // The prompt cache breakpoint, and the whole of it. This wire caches in
    // the order tools → system → messages, so a breakpoint on the LAST system
    // block caches the tools and the system prompt together; the last tool is
    // marked as well so a request with tools and no system prompt still caches
    // its definitions. The per-turn messages after it stay uncached, which is
    // the point — they are what changes.
    if req.cache_stable_prefix {
        if let Some(last) = system.last_mut() {
            last.cache_control = Some(CacheControl::ephemeral());
        }
        if let Some(last) = tools.last_mut() {
            last.cache_control = Some(CacheControl::ephemeral());
        }
    }
    // **The volatile tail, a block of its own past the breakpoint**: read at
    // full price on every request, and never a reason the stable prefix in
    // front of it misses.
    if !volatile.is_empty() {
        system.push(TextBlock::new(volatile));
    }

    let (mut thinking, output_config) = thinking_of(model, req.thinking);
    // The fallback for a turn sent back as it came: adaptive is the one mode
    // that takes it, and the only one a replayed turn comes from.
    if replayed && let Some(mode) = thinking.as_mut().filter(|t| t.kind == "adaptive") {
        mode.block_binding = Some(BlockBinding {
            prefix_mismatch_behavior: "drop_block",
        });
    }
    Ok(Request {
        model: model.to_string(),
        max_tokens: req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        messages,
        system,
        tools,
        // Forcing a tool with no tools declared is not a request the wire
        // accepts, so the choice rides on there being tools — the OpenAI
        // wire's rule, and Go's.
        tool_choice: req
            .tool_choice
            .filter(|_| has_tools)
            .map(|name| ToolChoice { kind: "tool", name }),
        // A model that thinks takes no `temperature` on the versions that
        // still take one (4.6 and before): left out, said once.
        temperature: req.temperature.filter(|_| {
            (super::model::takes_temperature(model) || refused_once(model))
                && (thinking.as_ref().is_none_or(|t| t.kind == "disabled")
                    || said_once(
                        model,
                        "thinking is on, which takes no `temperature`: the request goes without it",
                    ))
        }),
        thinking,
        output_config,
        stream,
    })
}

/// **What a chat request's `thinking` is on this wire** (solid #3783), as
/// [`super::model`] says the model takes it: `off` is `disabled`; `low`,
/// `medium` and `high` are that `effort` and, from 4.6, `adaptive` thinking —
/// so a model whose default is off thinks when asked to. What the model has
/// no word for is left out and said once, never sent to be refused.
fn thinking_of(
    model: &str,
    thinking: Option<Thinking>,
) -> (Option<ThinkingMode>, Option<OutputConfig>) {
    match thinking {
        // **Unset is the model's default, and a model that thinks by default
        // is asked for the text of it** (solid #3979): `adaptive` is that
        // default's own wire value, so the only change is `display`. A model
        // whose default is not to think is sent nothing, as before.
        None => {
            match super::model::thinks_by_default(model) && super::model::takes_display(model) {
                true => (Some(ThinkingMode::adaptive(model)), None),
                false => (None, None),
            }
        }
        Some(Thinking::Off) => match super::model::takes_thinking_off(model) {
            true => (Some(ThinkingMode::disabled()), None),
            false => {
                said_once(
                    model,
                    "this model cannot be told not to think: `thinking: off` is not sent",
                );
                (None, None)
            }
        },
        Some(level) => {
            let effort = super::model::takes_effort(model).then(|| OutputConfig {
                effort: level.as_str(),
            });
            let mode = super::model::takes_adaptive(model).then(|| ThinkingMode::adaptive(model));
            if effort.is_none() && mode.is_none() {
                said_once(
                    model,
                    "this model takes neither an effort nor adaptive thinking: `thinking:` is not sent",
                );
            }
            (mode, effort)
        }
    }
}

/// **Says, once per reason, that a thinking block sent back was dropped**
/// (S3 of llm-wires#8's read): under `drop_block` a turn the provider would
/// not take back costs its reasoning silently, and a loop that loses it on
/// every pass reads exactly like one that works. The reasons are the
/// provider's (`prefix_binding_mismatch`, `model_binding_mismatch`, …); the
/// warning names the first time each is seen in this process. Returns the
/// reasons found, for a pin.
pub(crate) fn dropped(transformations: Option<&serde_json::Value>) -> Vec<String> {
    static SAID: std::sync::OnceLock<std::sync::Mutex<std::collections::BTreeSet<String>>> =
        std::sync::OnceLock::new();
    let reasons: Vec<String> = transformations
        .and_then(|t| t.as_array())
        .into_iter()
        .flatten()
        .filter(|t| t.get("type").and_then(|k| k.as_str()) == Some("thinking_dropped"))
        .map(|t| {
            t.get("reason")
                .and_then(|r| r.as_str())
                .unwrap_or("unstated")
                .to_string()
        })
        .collect();
    for reason in &reasons {
        let first = SAID
            .get_or_init(Default::default)
            .lock()
            .map(|mut s| s.insert(reason.clone()))
            .unwrap_or(false);
        if first {
            tracing::warn!(
                reason = reason.as_str(),
                "a thinking block sent back was dropped: the model went on without that \
                 reasoning (said once per reason)"
            );
        }
    }
    reasons
}

/// A kept turn's blocks, when this wire can read them: a JSON array of
/// objects, each with a `type`. Anything else is `None`, and the turn is
/// rebuilt from its fields instead.
fn verbatim(replay: &Replay) -> Option<Vec<serde_json::Value>> {
    let blocks: Vec<serde_json::Value> = serde_json::from_str(replay.as_json()).ok()?;
    blocks
        .iter()
        .all(|b| b.get("type").is_some_and(|t| t.is_string()))
        .then_some(blocks)
        .filter(|b| !b.is_empty())
}

/// **The turn to keep, out of its blocks in order** (solid #3979): `None`
/// unless it carried thinking, since a turn without any gains nothing from
/// going back as it came. A thinking block with no signature — one a
/// `max_tokens` cut mid-thought — is left out (N4 of llm-wires#8's read):
/// it would go back as a signature the provider refuses.
pub(crate) fn replay_of(blocks: Vec<serde_json::Value>) -> Option<Replay> {
    let kind = |b: &serde_json::Value| {
        b.get("type")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string()
    };
    let blocks: Vec<serde_json::Value> = blocks
        .into_iter()
        .filter(|b| {
            kind(b) != "thinking"
                || b.get("signature")
                    .and_then(|s| s.as_str())
                    .is_some_and(|s| !s.is_empty())
        })
        .filter(|b| {
            kind(b) != "text"
                || b.get("text")
                    .and_then(|t| t.as_str())
                    .is_some_and(|t| !t.is_empty())
        })
        .collect();
    blocks
        .iter()
        .any(|b| matches!(kind(b).as_str(), "thinking" | "redacted_thinking"))
        .then(|| Replay::from_json(serde_json::Value::Array(blocks).to_string()))
}

use crate::said_once;

/// Logs, the first time only for each model, that its `temperature` is left
/// out, and answers `false`: the request goes without it.
fn refused_once(model: &str) -> bool {
    static SAID: std::sync::OnceLock<std::sync::Mutex<std::collections::BTreeSet<String>>> =
        std::sync::OnceLock::new();
    let said = SAID.get_or_init(Default::default);
    if said
        .lock()
        .map(|mut s| s.insert(model.to_string()))
        .unwrap_or(false)
    {
        tracing::warn!(
            model,
            "this model refuses `temperature`: the request goes without it"
        );
    }
    false
}

/// A replayed tool call's arguments as this wire wants them: an object.
///
/// [`ToolCall::arguments`] is the JSON **text** the model produced, because a
/// stream assembles it from fragments and a model that emits invalid JSON is a
/// fact the caller should see. This wire cannot carry text: `input` is a JSON
/// value. So empty arguments become `{}` — a call that takes none — and
/// anything that does not parse is refused by name rather than sent as `null`,
/// which is what Go did and what makes a model answer a call it cannot read.
fn tool_use_input(tc: &ToolCall) -> Result<serde_json::Value> {
    let text = tc.arguments.trim();
    if text.is_empty() {
        return Ok(serde_json::json!({}));
    }
    serde_json::from_str(text).map_err(|e| {
        Error::Decode(format!(
            "the arguments of tool call {} ({}) are not JSON: {e}",
            tc.name, tc.id
        ))
    })
}

// --------------------------------------------------------------- the response

#[derive(Debug, Deserialize)]
struct Response {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    content: Vec<ResponseBlock>,
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    stop_details: Option<WireStopDetails>,
    #[serde(default)]
    usage: Option<WireUsage>,
}

/// `stop_details`, on the message or a `message_delta`'s delta: today only
/// a `refusal`'s category and explanation.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WireStopDetails {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    explanation: Option<String>,
}

/// A refusal's details, when the stop said it was one.
pub(crate) fn refusal(details: Option<WireStopDetails>) -> Option<crate::Refusal> {
    let d = details.filter(|d| d.kind == "refusal")?;
    Some(crate::Refusal {
        category: d.category.filter(|c| !c.is_empty()),
        explanation: d.explanation.filter(|e| !e.is_empty()),
    })
}

#[derive(Debug, Deserialize)]
struct ResponseBlock {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    input: Option<serde_json::Value>,
    /// A `thinking` block's text (solid #3979). The block itself, signature
    /// and all, is kept from the raw JSON ([`replay_of`]).
    #[serde(default)]
    thinking: String,
}

/// A completed turn.
///
/// There is no `choices` here and so no empty-choices trap: a message with no
/// content blocks is an answer that said nothing, which is a turn the caller
/// can report, not a body that failed to parse.
pub(crate) fn response(text: &str) -> Result<ChatResponse> {
    let resp: Response = serde_json::from_str(text)
        .map_err(|e| Error::Decode(format!("{e} in {}", http::clip(text))))?;

    // The blocks as they came, for the turn to keep (solid #3979): read
    // again as plain JSON, so nothing this file does not model is lost.
    let whole = serde_json::from_str::<serde_json::Value>(text).ok();
    // A WARN and nothing else: unobservable to a pin, as on the stream.
    dropped(whole.as_ref().and_then(|v| v.get("input_transformations")));
    let raw: Vec<serde_json::Value> = whole
        .as_ref()
        .and_then(|v| v.get("content").and_then(|c| c.as_array()).cloned())
        .unwrap_or_default();
    let mut content = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut reasoning: Vec<String> = Vec::new();
    for block in resp.content {
        match block.kind.as_str() {
            "text" => content.push_str(&block.text),
            // The reasoning's text, a block to a paragraph (solid #3979).
            "thinking" if !block.thinking.is_empty() => reasoning.push(block.thinking),
            "tool_use" => tool_calls.push(ToolCall {
                id: block.id,
                name: block.name,
                // Back to the text the rest of the crate carries. `input` is
                // an object here, so this always round-trips.
                arguments: block
                    .input
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "{}".into()),
            }),
            // A kind nobody has seen yet: not an error. A wire that adds a
            // block type must not end a turn with one.
            _ => {}
        }
    }

    let stopped = resp
        .stop_reason
        .filter(|s| !s.is_empty())
        .map(|s| finish(&s));
    // A turn cut at a limit hands on no call ([`Finish::at_limit`]).
    if stopped.as_ref().is_some_and(Finish::at_limit) {
        tool_calls.clear();
    }
    Ok(ChatResponse {
        refusal: refusal(resp.stop_details),
        message: Message {
            role: Role::Assistant,
            content,
            images: Vec::new(),
            tool_calls: tool_calls.clone(),
            tool_call_id: None,
            reasoning: reasoning.join("\n\n"),
            replay: replay_of(raw),
        },
        tool_calls,
        usage: resp.usage.map(usage).unwrap_or_default(),
        finish: stopped,
        model: resp.model.filter(|m| !m.trim().is_empty()),
    })
}

/// This wire's spellings for why generation stopped.
///
/// Everything it does not name falls through to [`Finish::parse`], so a reason
/// nobody has seen yet — `pause_turn`, whatever comes next — stays readable
/// rather than ending a run with a parse failure.
pub(crate) fn finish(reason: &str) -> Finish {
    match reason {
        // A stop sequence is a stop: the caller asked for the turn to end
        // there, and it did.
        "end_turn" | "stop_sequence" => Finish::Stop,
        "tool_use" => Finish::ToolCalls,
        // The classifiers declined. It is not the model's own `end_turn`, and
        // a caller that re-prompts on `Length` must not re-prompt on this.
        "refusal" => Finish::ContentFilter,
        "model_context_window_exceeded" => Finish::ContextWindow,
        other => Finish::parse(other),
    }
}

// -------------------------------------------------------------------- usage

#[derive(Debug, Default, Clone, Copy, Deserialize)]
pub(crate) struct WireUsage {
    #[serde(default, deserialize_with = "crate::types::count")]
    pub(crate) input_tokens: u32,
    #[serde(default, deserialize_with = "crate::types::count")]
    pub(crate) output_tokens: u32,
    /// A cache HIT, billed at a discount.
    #[serde(default, deserialize_with = "crate::types::count")]
    pub(crate) cache_read_input_tokens: u32,
    /// A cache WRITE — the first call's price for a cached prefix, billed
    /// above the input rate. This is the wire that has one.
    #[serde(default, deserialize_with = "crate::types::count")]
    pub(crate) cache_creation_input_tokens: u32,
    /// The thinking inside `output_tokens`, counted apart.
    #[serde(default)]
    pub(crate) output_tokens_details: Option<OutputDetails>,
}

#[derive(Debug, Default, Clone, Copy, Deserialize)]
pub(crate) struct OutputDetails {
    #[serde(default, deserialize_with = "crate::types::count")]
    pub(crate) thinking_tokens: u32,
}

/// The one seat for this wire's counters, shared by the blocking and the
/// streaming path.
///
/// The asymmetry to know, because it is not a bug: here `input` **excludes**
/// the cached tokens and `cached` is added on top, where the OpenAI wire's
/// `input` includes them. Each call is billed as reported either way.
/// `reasoning` is `output_tokens_details.thinking_tokens`, the thinking the
/// model generated, which `output` already includes; 0 when the answer did
/// not count it apart.
pub(crate) fn usage(u: WireUsage) -> Usage {
    Usage {
        input: u.input_tokens,
        output: u.output_tokens,
        cached: u.cache_read_input_tokens,
        cache_creation: u.cache_creation_input_tokens,
        reasoning: u.output_tokens_details.map_or(0, |d| d.thinking_tokens),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Pin: a turn cut at its limit hands on no call**, not streamed: a
    /// `tool_use` at `max_tokens` is not known to be whole. **Mutated**: the
    /// `at_limit` clear dropped — red.
    #[test]
    fn a_blocking_turn_cut_at_its_limit_hands_on_no_call() {
        let r = response(
            r#"{"content":[{"type":"tool_use","id":"toolu_a","name":"delete_rows","input":{}}],"stop_reason":"max_tokens"}"#,
        )
        .unwrap();
        assert_eq!(r.finish, Some(Finish::Length));
        assert!(r.tool_calls.is_empty() && r.message.tool_calls.is_empty());
    }

    /// **Pin: a refusal says why, and a full window is its own finish.**
    /// `stop_details`' category and explanation ride the response; a
    /// `model_context_window_exceeded` stop is [`Finish::ContextWindow`],
    /// never [`Finish::Length`] or an unknown. **Mutated**: the details
    /// unread — red at the category.
    #[test]
    fn a_refusal_says_why_and_a_full_window_is_its_own_finish() {
        let r = response(
            r#"{"content":[],"stop_reason":"refusal",
                "stop_details":{"type":"refusal","category":"cyber","explanation":"Declined."}}"#,
        )
        .unwrap();
        assert_eq!(r.finish, Some(Finish::ContentFilter));
        let why = r.refusal.expect("the refusal's details");
        assert_eq!(why.category.as_deref(), Some("cyber"));
        assert_eq!(why.explanation.as_deref(), Some("Declined."));

        let r = response(
            r#"{"content":[{"type":"text","text":"Half"}],"stop_reason":"model_context_window_exceeded"}"#,
        )
        .unwrap();
        assert_eq!(r.finish, Some(Finish::ContextWindow));
        assert_eq!(r.refusal, None);
    }

    /// **Pin: a `null` count is none sent, and the thinking is counted
    /// apart.** A gateway's `"output_tokens": null` reads as 0 rather than
    /// failing the turn; `output_tokens_details.thinking_tokens` is the
    /// usage's `reasoning`. **Mutated**: the counter's reader dropped — the
    /// parse fails, red; the details unread — red at `reasoning`.
    #[test]
    fn a_null_count_is_none_sent_and_thinking_is_counted_apart() {
        let u: WireUsage = serde_json::from_str(
            r#"{"input_tokens": 12, "output_tokens": null, "cache_read_input_tokens": null}"#,
        )
        .unwrap();
        assert_eq!(
            (usage(u).input, usage(u).output, usage(u).cached),
            (12, 0, 0)
        );
        let u: WireUsage = serde_json::from_str(
            r#"{"input_tokens": 12, "output_tokens": 90, "output_tokens_details": {"thinking_tokens": 70}}"#,
        )
        .unwrap();
        assert_eq!((usage(u).output, usage(u).reasoning), (90, 70));
    }
    use crate::{Message, Tool};

    fn json(req: Request) -> serde_json::Value {
        serde_json::to_value(req).unwrap()
    }

    fn build(req: ChatRequest) -> serde_json::Value {
        json(request(req, "claude-sonnet-4", false).unwrap())
    }

    #[test]
    fn the_system_prompt_is_its_own_field_and_max_tokens_is_always_sent() {
        let out = build(ChatRequest::ask("You are terse.", "Say hi"));
        assert_eq!(
            out,
            serde_json::json!({
                "model": "claude-sonnet-4",
                // Required by this wire: a request without it is a 400.
                "max_tokens": DEFAULT_MAX_TOKENS,
                "system": [{"type": "text", "text": "You are terse."}],
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "Say hi"}]},
                ],
            }),
            "a plain ask sends nothing it was not given"
        );
    }

    #[test]
    fn a_system_message_in_the_transcript_is_hoisted_and_not_dropped() {
        // Go skipped `system` messages in the loop and sent only the field,
        // so a caller that put its prompt in the transcript — which is what
        // the OpenAI wire takes — got a turn with no instructions at all.
        let req = ChatRequest {
            messages: vec![Message::system("Answer in French."), Message::user("hi")],
            system: "You are terse.".into(),
            ..ChatRequest::default()
        };
        let out = build(req);
        assert_eq!(
            out["system"],
            serde_json::json!([
                {"type": "text", "text": "You are terse."},
                {"type": "text", "text": "Answer in French."},
            ])
        );
        assert_eq!(out["messages"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn a_tool_turn_becomes_tool_use_and_tool_result_blocks() {
        let req = ChatRequest {
            messages: vec![
                Message::user("weather in NYC?"),
                Message::assistant("Looking.").with_tool_calls(vec![ToolCall {
                    id: "toolu_1".into(),
                    name: "get_weather".into(),
                    arguments: r#"{"location":{"city":"NYC"}}"#.into(),
                }]),
                Message::tool("toolu_1", "17C"),
            ],
            // Not a flat schema: a `$defs` entry, a property that `$ref`s it,
            // and `additionalProperties: false` on both objects. Go sent only
            // `properties` and `required`, so every one of these was dropped
            // and the tool the model saw accepted anything — which is what the
            // assertion below is actually about.
            tools: vec![Tool {
                name: "get_weather".into(),
                description: "the weather".into(),
                parameters: serde_json::json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {"location": {"$ref": "#/$defs/place"}},
                    "required": ["location"],
                    "$defs": {
                        "place": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "city": {"type": "string"},
                                "unit": {"type": "string", "enum": ["C", "F"]},
                            },
                            "required": ["city"],
                        },
                    },
                }),
            }],
            tool_choice: Some("get_weather".into()),
            temperature: Some(0.2),
            max_tokens: Some(256),
            thinking: None,
            ..ChatRequest::default()
        };
        let out = build(req);
        assert_eq!(
            out,
            serde_json::json!({
                "model": "claude-sonnet-4",
                "max_tokens": 256,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "weather in NYC?"}]},
                    {"role": "assistant", "content": [
                        {"type": "text", "text": "Looking."},
                        {"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                         // The arguments arrive as text and go out as an object.
                         "input": {"location": {"city": "NYC"}}},
                    ]},
                    // A tool result is a USER turn on this wire.
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "17C"},
                    ]},
                ],
                "tools": [{
                    "name": "get_weather",
                    "description": "the weather",
                    // Verbatim, to the last key: the `$defs`, the `$ref` into
                    // it, and both `additionalProperties: false`. Reaching for
                    // `properties` and `required` again — it does look like
                    // less JSON — fails here.
                    "input_schema": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {"location": {"$ref": "#/$defs/place"}},
                        "required": ["location"],
                        "$defs": {
                            "place": {
                                "type": "object",
                                "additionalProperties": false,
                                "properties": {
                                    "city": {"type": "string"},
                                    "unit": {"type": "string", "enum": ["C", "F"]},
                                },
                                "required": ["city"],
                            },
                        },
                    },
                }],
                "tool_choice": {"type": "tool", "name": "get_weather"},
                "temperature": 0.2,
            })
        );
    }

    #[test]
    fn parallel_tool_results_ride_in_one_user_turn() {
        // Two results, one message. Go sent a user message each, and splitting
        // them is what teaches a model to stop making parallel calls.
        let req = ChatRequest {
            messages: vec![
                Message::assistant("").with_tool_calls(vec![
                    ToolCall {
                        id: "toolu_a".into(),
                        name: "a".into(),
                        arguments: String::new(),
                    },
                    ToolCall {
                        id: "toolu_b".into(),
                        name: "b".into(),
                        arguments: r#"{"x":1}"#.into(),
                    },
                ]),
                Message::tool("toolu_a", "one"),
                Message::tool("toolu_b", "two"),
                Message::user("and now?"),
            ],
            ..ChatRequest::default()
        };
        let out = build(req);
        assert_eq!(
            out["messages"],
            serde_json::json!([
                {"role": "assistant", "content": [
                    // No text block at all: an assistant turn that is only
                    // tool calls must not send an empty one, which this wire
                    // rejects.
                    {"type": "tool_use", "id": "toolu_a", "name": "a", "input": {}},
                    {"type": "tool_use", "id": "toolu_b", "name": "b", "input": {"x": 1}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_a", "content": "one"},
                    {"type": "tool_result", "tool_use_id": "toolu_b", "content": "two"},
                ]},
                {"role": "user", "content": [{"type": "text", "text": "and now?"}]},
            ])
        );
    }

    /// **Pin: a turn goes back as it came** (solid #3979, B1 of
    /// llm-wires#8's read). An assistant turn with a replay of an
    /// interleaved answer — `[thinking, tool_use, thinking, tool_use]` —
    /// sends those blocks verbatim and in that order, not rebuilt from its
    /// fields; and the request carries the net (S2): `drop_block` on the
    /// adaptive thinking, and the beta that reads it.
    #[test]
    fn a_turn_with_a_replay_goes_back_as_it_came() {
        let blocks = serde_json::json!([
            {"type": "thinking", "thinking": "Read the rows.", "signature": "sig-a"},
            {"type": "tool_use", "id": "toolu_a", "name": "query", "input": {"n": 1}},
            {"type": "thinking", "thinking": "", "signature": "sig-b"},
            {"type": "tool_use", "id": "toolu_b", "name": "query", "input": {}},
        ]);
        let calls = vec![
            ToolCall {
                id: "toolu_a".into(),
                name: "query".into(),
                arguments: r#"{"n":1}"#.into(),
            },
            ToolCall {
                id: "toolu_b".into(),
                name: "query".into(),
                arguments: "{}".into(),
            },
        ];
        let turn = |replay: Option<Replay>| ChatRequest {
            messages: vec![
                Message::user("count"),
                Message::assistant("")
                    .with_tool_calls(calls.clone())
                    .with_replay(replay),
                Message::tool("toolu_a", "3"),
                Message::tool("toolu_b", "4"),
            ],
            ..ChatRequest::default()
        };
        let req = request(
            turn(Some(Replay::from_json(blocks.to_string()))),
            "claude-opus-5-5",
            true,
        )
        .unwrap();
        assert_eq!(req.beta(), Some(BINDING_BETA));
        let out = serde_json::to_value(&req).unwrap();
        assert_eq!(out["messages"][1]["content"], blocks);
        assert_eq!(
            out["thinking"]["block_binding"],
            serde_json::json!({"prefix_mismatch_behavior": "drop_block"})
        );
        // The results that follow still fold into one user turn.
        assert_eq!(out["messages"][2]["content"].as_array().unwrap().len(), 2);

        // No replay, or one this wire cannot read: rebuilt, no thinking,
        // no net, no beta.
        for replay in [None, Some(Replay::from_json("not json"))] {
            let req = request(turn(replay), "claude-opus-5-5", true).unwrap();
            assert_eq!(req.beta(), None);
            let out = serde_json::to_value(&req).unwrap();
            assert_eq!(
                out["messages"][1]["content"],
                serde_json::json!([
                    {"type": "tool_use", "id": "toolu_a", "name": "query", "input": {"n": 1}},
                    {"type": "tool_use", "id": "toolu_b", "name": "query", "input": {}},
                ])
            );
            assert!(out["thinking"].get("block_binding").is_none(), "{out}");
        }
    }

    /// **Pin: a dropped thinking block is read** (S3): only a
    /// `thinking_dropped` entry counts, its reason named; any other shape is
    /// nothing.
    #[test]
    fn a_dropped_thinking_block_is_read() {
        let t = serde_json::json!([
            {"type": "thinking_dropped", "reason": "prefix_binding_mismatch"},
            {"type": "something_else", "reason": "x"},
        ]);
        assert_eq!(dropped(Some(&t)), ["prefix_binding_mismatch"]);
        assert!(dropped(Some(&serde_json::json!({"x": 1}))).is_empty());
        assert!(dropped(None).is_empty());
    }

    /// **Pin: a non-streamed answer is kept in its order, its reasoning
    /// joined** (solid #3979): the replay is the content blocks as they came,
    /// interleaved; the reasoning is each thinking block's text, a blank line
    /// between; and an answer with no thinking keeps no replay.
    #[test]
    fn an_answer_is_kept_in_order_and_its_reasoning_read() {
        let said = response(
            r#"{"content":[{"type":"thinking","thinking":"Rows.","signature":"sig-1"},
                {"type":"text","text":"Counting."},
                {"type":"thinking","thinking":"Totals.","signature":"sig-2"},
                {"type":"tool_use","id":"toolu_a","name":"query","input":{}}],
                "stop_reason":"tool_use"}"#,
        )
        .unwrap();
        assert_eq!(said.message.content, "Counting.");
        assert_eq!(said.message.reasoning, "Rows.\n\nTotals.");
        let kept: serde_json::Value =
            serde_json::from_str(said.message.replay.as_ref().unwrap().as_json()).unwrap();
        let kinds: Vec<&str> = kept
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["type"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, ["thinking", "text", "thinking", "tool_use"]);
        assert_eq!(kept[2]["signature"], "sig-2");
        let plain =
            response(r#"{"content":[{"type":"text","text":"Hi."}],"stop_reason":"end_turn"}"#)
                .unwrap();
        assert_eq!(plain.message.replay, None);
    }

    /// **Pin: an answer names the model that answered** (solid #3980): the
    /// dated id behind `-latest`, as Anthropic sent it; none is `None`.
    #[test]
    fn an_answer_names_the_model_that_answered() {
        let said = response(
            r#"{"model":"claude-sonnet-4-5-20250929","content":[{"type":"text","text":"Hi."}],"stop_reason":"end_turn"}"#,
        )
        .unwrap();
        assert_eq!(said.model.as_deref(), Some("claude-sonnet-4-5-20250929"));
        let plain =
            response(r#"{"content":[{"type":"text","text":"Hi."}],"stop_reason":"end_turn"}"#)
                .unwrap();
        assert_eq!(plain.model, None);
    }

    #[test]
    fn the_cache_breakpoint_lands_on_the_last_system_block_and_the_last_tool() {
        let tools = |n: usize| {
            (0..n)
                .map(|i| Tool {
                    name: format!("t{i}"),
                    description: String::new(),
                    parameters: serde_json::json!({"type": "object"}),
                })
                .collect::<Vec<_>>()
        };
        let req = |cache: bool| ChatRequest {
            messages: vec![Message::system("second"), Message::user("hi")],
            tools: tools(2),
            system: "first".into(),
            cache_stable_prefix: cache,
            ..ChatRequest::default()
        };

        // Off: the request is byte-identical to one that never heard of the
        // flag, which is what makes it safe to default off.
        let out = build(req(false));
        assert!(!out.to_string().contains("cache_control"), "{out}");

        let out = build(req(true));
        let breakpoint = serde_json::json!({"type": "ephemeral"});
        // The LAST system block, and only it: this wire caches
        // tools → system → messages, so one breakpoint there covers both.
        assert!(out["system"][0].get("cache_control").is_none(), "{out}");
        assert_eq!(out["system"][1]["cache_control"], breakpoint);
        // And the last tool, so a request with tools and no system prompt
        // still caches its definitions.
        assert!(out["tools"][0].get("cache_control").is_none(), "{out}");
        assert_eq!(out["tools"][1]["cache_control"], breakpoint);
        // Nowhere else — the per-turn messages are what changes.
        assert_eq!(out.to_string().matches("cache_control").count(), 2, "{out}");
    }

    #[test]
    fn the_volatile_system_text_is_a_block_after_the_breakpoint() {
        // Stable, then the hoisted system message (still stable), then the
        // volatile block. The breakpoint is on the last STABLE block, so the
        // clock or the row in the volatile one never moves it.
        let req = |cache: bool| ChatRequest {
            messages: vec![Message::system("second"), Message::user("hi")],
            system: "first".into(),
            system_volatile: "It is 10:00.".into(),
            cache_stable_prefix: cache,
            ..ChatRequest::default()
        };
        let out = build(req(true));
        assert_eq!(
            out["system"],
            serde_json::json!([
                {"type": "text", "text": "first"},
                {"type": "text", "text": "second", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "It is 10:00."},
            ])
        );
        // Off, the same three blocks and no breakpoint.
        let out = build(req(false));
        assert_eq!(out["system"].as_array().map(Vec::len), Some(3), "{out}");
        assert!(!out.to_string().contains("cache_control"), "{out}");

        // Volatile alone: its block, and no breakpoint on it.
        let out = build(ChatRequest {
            messages: vec![Message::user("hi")],
            system_volatile: "It is 10:00.".into(),
            cache_stable_prefix: true,
            ..ChatRequest::default()
        });
        assert_eq!(
            out["system"],
            serde_json::json!([{"type": "text", "text": "It is 10:00."}])
        );

        // Empty: the shape without the field, exactly — one system block carrying the
        // breakpoint, and no empty block after it.
        assert_eq!(
            build(ChatRequest {
                system_volatile: String::new(),
                cache_stable_prefix: true,
                ..ChatRequest::ask("You are terse.", "hi")
            }),
            serde_json::json!({
                "model": "claude-sonnet-4",
                "max_tokens": DEFAULT_MAX_TOKENS,
                "system": [{"type": "text", "text": "You are terse.",
                            "cache_control": {"type": "ephemeral"}}],
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                ],
            })
        );
    }

    #[test]
    fn an_empty_turn_goes_out_as_it_was_given_and_is_not_dropped() {
        // The OpenAI wire pushes every message in the transcript, so this one
        // does too: one `ChatRequest` must not become a different conversation
        // depending on which wire takes it. `ask(system, "")` coming out as
        // `messages: []` would be a 400 answering a question nobody asked.
        let out = build(ChatRequest::ask("You are terse.", ""));
        assert_eq!(
            out["messages"],
            serde_json::json!([
                {"role": "user", "content": [{"type": "text", "text": ""}]},
            ])
        );

        // And an assistant turn with nothing in it, for the same reason. The
        // one exception is the turn that is only tool calls, where the empty
        // text block would sit beside them — that is the wire's rule, and it
        // has its own pin above.
        let out = build(ChatRequest {
            messages: vec![Message::assistant(""), Message::user("go on")],
            ..ChatRequest::default()
        });
        assert_eq!(
            out["messages"][0],
            serde_json::json!({"role": "assistant", "content": [{"type": "text", "text": ""}]})
        );
    }

    #[test]
    fn a_tool_choice_without_tools_is_not_sent() {
        let req = ChatRequest {
            messages: vec![Message::user("hi")],
            tool_choice: Some("get_weather".into()),
            ..ChatRequest::default()
        };
        assert!(build(req).get("tool_choice").is_none());
    }

    /// **`thinking` as each Claude takes it** (solid #3783, Anthropic's model
    /// table): `off` is `disabled` where the model can stop thinking and
    /// nothing where it cannot (Opus 5.5, Sonnet 5.5, Fable, Mythos); a level
    /// is that `effort` (Opus 4.5, and 4.6 on) and, from 4.6, `adaptive`
    /// thinking; a 4.6 that thinks is sent no `temperature`; and an id that is
    /// not Claude's, or an unset `thinking`, sends nothing new at all.
    #[test]
    fn thinking_is_said_as_each_claude_takes_it() {
        use super::super::model::{takes_adaptive, takes_effort, takes_thinking_off};
        for model in [
            "claude-opus-5",
            "claude-sonnet-5",
            "claude-haiku-5-5",
            "claude-opus-4-8",
            "claude-opus-4-7",
            "claude-sonnet-4-6",
            "claude-opus-4-5",
            "claude-haiku-4-5",
            "claude-opus-4-20250514",
        ] {
            assert!(
                takes_thinking_off(model),
                "{model} cannot be told not to think"
            );
        }
        for model in [
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-fable-5-2",
            "claude-mythos-5",
            "claude-opus-6",
            "claude-sonnet-5-6",
            "claude-3-5-sonnet-20241022",
            "gpt-4o",
        ] {
            assert!(!takes_thinking_off(model), "{model} is told disabled");
        }
        // A Vertex id says its date after an `@`; the next generation is not
        // assumed to take `disabled` (#3783's read, S1).
        assert!(takes_thinking_off("claude-sonnet-4-5@20250929"));
        for model in [
            "claude-opus-4-5",
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "claude-opus-5-5",
            "claude-haiku-5-5",
            "claude-fable-5-2",
        ] {
            assert!(takes_effort(model), "{model} takes no effort");
        }
        for model in [
            "claude-sonnet-4-5-20250929",
            "claude-haiku-4-5",
            "claude-opus-4-20250514",
            "gpt-4o",
        ] {
            assert!(!takes_effort(model), "{model} takes an effort");
        }
        assert!(takes_adaptive("claude-sonnet-4-6") && takes_adaptive("anthropic.claude-opus-5-5"));
        assert!(!takes_adaptive("claude-opus-4-5") && !takes_adaptive("gpt-4o"));

        let sent = |model: &str, t: Option<Thinking>, temperature: Option<f64>| {
            let req = ChatRequest {
                messages: vec![Message::user("hi")],
                thinking: t,
                temperature,
                ..Default::default()
            };
            json(request(req, model, false).unwrap())
        };
        let unset = sent("claude-sonnet-4-6", None, Some(0.0));
        assert!(
            unset.get("thinking").is_none() && unset.get("output_config").is_none(),
            "{unset}"
        );
        assert_eq!(unset["temperature"], 0.0, "{unset}");

        let off = sent("claude-sonnet-5", Some(Thinking::Off), None);
        assert_eq!(
            off["thinking"],
            serde_json::json!({"type": "disabled"}),
            "{off}"
        );
        assert!(off.get("output_config").is_none(), "{off}");
        let always = sent("claude-opus-5-5", Some(Thinking::Off), None);
        assert!(
            always.get("thinking").is_none(),
            "Opus 5.5 is never sent disabled: {always}"
        );

        let high = sent("claude-opus-5-5", Some(Thinking::High), None);
        assert_eq!(
            high["thinking"],
            serde_json::json!({"type": "adaptive", "display": "summarized"}),
            "{high}"
        );
        assert_eq!(
            high["output_config"],
            serde_json::json!({"effort": "high"}),
            "{high}"
        );
        let low46 = sent("claude-sonnet-4-6", Some(Thinking::Low), Some(0.0));
        assert_eq!(low46["output_config"]["effort"], "low", "{low46}");
        assert!(
            low46.get("temperature").is_none(),
            "a 4.6 that thinks takes no temperature: {low46}"
        );
        let off46 = sent("claude-sonnet-4-6", Some(Thinking::Off), Some(0.0));
        assert_eq!(
            off46["temperature"], 0.0,
            "off keeps a 4.6's temperature: {off46}"
        );
        // **The reasoning's text is asked for** (solid #3979): an unset
        // `thinking` on a model that thinks by default is its own default,
        // `adaptive`, with `display: summarized`; a 4.x that does not think
        // by default is sent nothing; a 4.6 that thinks is not sent `display`
        // (it summarises by default), and a 4.7 is.
        let unset55 = sent("claude-opus-5-5", None, None);
        assert_eq!(
            unset55["thinking"],
            serde_json::json!({"type": "adaptive", "display": "summarized"}),
            "{unset55}"
        );
        assert!(unset55.get("output_config").is_none(), "{unset55}");
        // The boundary is 5.0, not 5.5 (N6): the first 5s think by default.
        for five in ["claude-opus-5", "claude-sonnet-5"] {
            assert_eq!(
                sent(five, None, None)["thinking"]["type"],
                "adaptive",
                "{five}"
            );
        }
        let unset48 = sent("claude-opus-4-8", None, None);
        assert!(
            unset48.get("thinking").is_none(),
            "4.8 is not turned on: {unset48}"
        );
        assert_eq!(
            low46["thinking"],
            serde_json::json!({"type": "adaptive"}),
            "{low46}"
        );
        let low47 = sent("claude-opus-4-7", Some(Thinking::Low), None);
        assert_eq!(low47["thinking"]["display"], "summarized", "{low47}");
        let opus45 = sent("claude-opus-4-5", Some(Thinking::Medium), None);
        assert_eq!(opus45["output_config"]["effort"], "medium", "{opus45}");
        assert!(
            opus45.get("thinking").is_none(),
            "4.5 has no adaptive: {opus45}"
        );
        let gateway = sent("gpt-4o", Some(Thinking::High), None);
        assert!(
            gateway.get("thinking").is_none() && gateway.get("output_config").is_none(),
            "{gateway}"
        );
    }

    #[test]
    fn a_model_that_refuses_temperature_is_sent_none_and_an_older_one_keeps_it() {
        for model in [
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            "claude-sonnet-5",
            "claude-opus-5",
            "claude-opus-4-8",
            "claude-opus-4-7",
            "claude-fable-5-2",
            "claude-mythos-5-2",
            "anthropic.claude-opus-5-5",
        ] {
            assert!(
                !super::super::model::takes_temperature(model),
                "{model} takes temperature"
            );
        }
        for model in [
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "claude-haiku-4-5",
            "claude-sonnet-4-5-20250929",
            "claude-opus-4-20250514",
            "claude-3-5-sonnet-20241022",
            "us.anthropic.claude-sonnet-4-6",
            "gpt-4o",
        ] {
            assert!(
                super::super::model::takes_temperature(model),
                "{model} does not take temperature"
            );
        }
        let asked = || ChatRequest {
            messages: vec![Message::user("hi")],
            temperature: Some(0.0),
            ..Default::default()
        };
        let sent = |model: &str| json(request(asked(), model, false).unwrap());
        assert!(sent("claude-sonnet-5-5").get("temperature").is_none());
        assert_eq!(sent("claude-sonnet-4-6")["temperature"], 0.0);
    }

    #[test]
    fn a_tool_with_no_arguments_still_gets_a_schema() {
        let req = ChatRequest {
            messages: vec![Message::user("hi")],
            tools: vec![Tool {
                name: "now".into(),
                description: "the time".into(),
                parameters: serde_json::Value::Null,
            }],
            ..ChatRequest::default()
        };
        assert_eq!(
            build(req)["tools"][0]["input_schema"],
            serde_json::json!({"type": "object", "properties": {}})
        );
    }

    #[test]
    fn a_replayed_tool_call_whose_arguments_are_not_json_is_refused_by_name() {
        // Go's `_ = json.Unmarshal` sent `input: null` and let the model
        // answer a call it could not read.
        let req = ChatRequest {
            messages: vec![Message::assistant("").with_tool_calls(vec![ToolCall {
                id: "toolu_1".into(),
                name: "search".into(),
                arguments: r#"{"query":"#.into(),
            }])],
            ..ChatRequest::default()
        };
        match request(req, "claude-sonnet-4", false) {
            Err(Error::Decode(why)) => {
                assert!(why.contains("search"), "{why}");
                assert!(why.contains("toolu_1"), "{why}");
            }
            other => panic!("{:?}", other.err()),
        }
    }

    #[test]
    fn a_blocking_reply_gives_up_its_text_tool_calls_and_both_cache_counters() {
        let answer = response(
            r#"{
              "id": "msg_1", "type": "message", "role": "assistant",
              "content": [
                {"type": "text", "text": "Looking it up."},
                {"type": "thinking", "thinking": "…"},
                {"type": "tool_use", "id": "toolu_1", "name": "search",
                 "input": {"query": "acme"}}
              ],
              "stop_reason": "tool_use",
              "usage": {"input_tokens": 100, "output_tokens": 25,
                        "cache_read_input_tokens": 1024,
                        "cache_creation_input_tokens": 512}
            }"#,
        )
        .unwrap();

        assert_eq!(answer.message.content, "Looking it up.");
        assert_eq!(answer.finish, Some(Finish::ToolCalls));
        assert_eq!(
            answer.tool_calls,
            vec![ToolCall {
                id: "toolu_1".into(),
                name: "search".into(),
                arguments: r#"{"query":"acme"}"#.into(),
            }]
        );
        assert_eq!(answer.message.tool_calls, answer.tool_calls);
        // input EXCLUDES cached on this wire — the asymmetry `Usage` names.
        assert_eq!(answer.usage.input, 100);
        assert_eq!(answer.usage.output, 25);
        assert_eq!(answer.usage.cached, 1024);
        assert_eq!(
            answer.usage.cache_creation, 512,
            "the wire that bills a cache write"
        );
        assert_eq!(
            answer.usage.reasoning, 0,
            "thinking tokens are inside output_tokens and are not guessed at"
        );
    }

    #[test]
    fn every_stop_reason_this_wire_sends_lands_on_an_arm_a_caller_branches_on() {
        assert_eq!(finish("end_turn"), Finish::Stop);
        assert_eq!(finish("stop_sequence"), Finish::Stop);
        assert_eq!(finish("max_tokens"), Finish::Length);
        assert_eq!(finish("tool_use"), Finish::ToolCalls);
        assert_eq!(finish("refusal"), Finish::ContentFilter);
        assert_eq!(
            finish("model_context_window_exceeded"),
            Finish::ContextWindow
        );
        // And one nobody has seen yet stays readable.
        assert_eq!(finish("pause_turn"), Finish::Other("pause_turn".into()));
    }
}
