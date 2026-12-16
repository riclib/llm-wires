//! `ChatRequest` → the wire's JSON, and back.
//!
//! The port of Go's `openai/convert.go`. The one seat for usage
//! ([`usage`]) is shared by the blocking and streaming paths, so a counter
//! the wire adds is read in one place.

use serde::{Deserialize, Serialize};

use crate::{
    ChatRequest, ChatResponse, Error, Finish, Message, Result, Role, ToolCall, Usage, http,
};

// ---------------------------------------------------------------- the request

/// The body, exactly as it goes out.
#[derive(Debug, Serialize)]
pub(crate) struct Request {
    model: String,
    messages: Vec<WireMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    /// **[`ChatRequest::thinking`]** as this wire says it, as the model takes
    /// it ([`super::model::effort`]): `none`, `low`, `medium`, `high` for
    /// gpt-5.1 on and for any id not OpenAI's own — an Ollama `/v1` endpoint
    /// reads `none` as no thinking (0.40.11: qwen3.6 from 136 tokens and
    /// 10.6 s to 2 and 0.1 s; its native `think: false` is not read on
    /// `/v1`) — `minimal` for `off` on the first gpt-5 line, nothing for `off`
    /// on the o-series, and nothing at all on a model that does not reason,
    /// which refuses the field. Unset sends no key.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'static str>,
    /// `max_tokens` was deprecated in favour of this on the chat wire, and
    /// reasoning models refuse the old name.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "is_false")]
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<StreamOptions>,
}

#[allow(clippy::trivially_copy_pass_by_ref)] // serde's skip_serializing_if shape
fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Debug, Serialize)]
struct StreamOptions {
    /// Without this there is no usage on a streamed turn at all, and every
    /// run logs zero tokens.
    include_usage: bool,
}

#[derive(Debug, Serialize)]
struct WireMessage {
    role: &'static str,
    /// Omitted only on an assistant turn that is nothing but tool calls;
    /// present, possibly empty, everywhere else.
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<Content>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<WireToolCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
}

/// A turn's content: the plain string every turn without an image sends,
/// so that those bytes do not move, or parts when it shows an image.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
enum Part {
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ImageUrl },
    #[serde(rename = "text")]
    Text {
        text: String,
        /// A breakpoint, sent only to a Claude behind OpenRouter (solid #4377).
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
}

/// OpenRouter's spelling of Anthropic's breakpoint, on a content part.
#[derive(Debug, Clone, Copy, Serialize)]
struct CacheControl {
    #[serde(rename = "type")]
    kind: &'static str,
}

const EPHEMERAL: CacheControl = CacheControl { kind: "ephemeral" };

#[derive(Debug, Serialize)]
struct ImageUrl {
    url: String,
}

#[derive(Debug, Serialize)]
struct WireToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: WireToolCallFunction,
}

#[derive(Debug, Serialize)]
struct WireToolCallFunction {
    name: String,
    arguments: String,
}

#[derive(Debug, Serialize)]
struct WireTool {
    #[serde(rename = "type")]
    kind: &'static str,
    function: WireFunction,
}

#[derive(Debug, Serialize)]
struct WireFunction {
    name: String,
    description: String,
    parameters: serde_json::Value,
}

#[derive(Debug, Serialize)]
struct ToolChoice {
    #[serde(rename = "type")]
    kind: &'static str,
    function: NamedTool,
}

#[derive(Debug, Serialize)]
struct NamedTool {
    name: String,
}

/// The request, ready to serialize.
///
/// **`cache_stable_prefix` is acted on for a Claude behind OpenRouter alone**
/// (solid #4377, [`super::model::caches_by_breakpoint`]). OpenAI and its
/// compatibles cache a stable prefix server-side with no flag, so for them it
/// is read and ignored and the request is byte-identical either way. Anthropic
/// caches only what is marked, and OpenRouter carries a content part's
/// `cache_control` through, so for an `anthropic/…` model it is two
/// breakpoints, as content parts:
///
/// - **the stable system text**, its own part ahead of the volatile one, so
///   the tools and the system prompt are read from cache across requests
///   (Anthropic's prefix runs tools, system, messages: OpenRouter documents
///   no `cache_control` on a tool, and none is needed for the tools to be in
///   the cached prefix);
/// - **the last message, once there is more than one** (solid #4151's R3,
///   measured on #4377): an agent's tool loop re-sends the whole transcript on
///   every pass, so the next pass reads it from cache. A one-message request (a
///   `complete:` over a varying row) is marked only at the system, so it pays
///   no cache write on text it will not send again.
pub(crate) fn request(req: ChatRequest, model: &str, stream: bool) -> Request {
    let mark = req.cache_stable_prefix && super::model::caches_by_breakpoint(model);
    let transcript = mark && req.messages.len() > 1;
    let mut messages = Vec::with_capacity(req.messages.len() + 1);
    // This wire has no system field: the system prompt is the first message,
    // the stable part leading so the server-side prefix match reaches past
    // it, and the volatile part after one blank line.
    if mark && !req.system.is_empty() {
        let mut parts = vec![Part::Text {
            text: req.system,
            cache_control: Some(EPHEMERAL),
        }];
        if !req.system_volatile.is_empty() {
            parts.push(Part::Text {
                text: req.system_volatile,
                cache_control: None,
            });
        }
        messages.push(WireMessage {
            role: Role::System.as_str(),
            content: Some(Content::Parts(parts)),
            tool_calls: Vec::new(),
            tool_call_id: None,
        });
    } else {
        let system = [req.system, req.system_volatile]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        if !system.is_empty() {
            messages.push(WireMessage {
                role: Role::System.as_str(),
                content: Some(Content::Text(system)),
                tool_calls: Vec::new(),
                tool_call_id: None,
            });
        }
    }
    let first_turn = messages.len();
    for m in req.messages {
        let has_calls = !m.tool_calls.is_empty();
        messages.push(WireMessage {
            role: m.role.as_str(),
            content: if has_calls && m.content.is_empty() {
                None
            } else if m.images.is_empty() {
                Some(Content::Text(m.content))
            } else {
                // Images first, then the text: OpenAI's own examples' order,
                // and Anthropic's, so one turn reads the same on both.
                let mut parts: Vec<Part> = m
                    .images
                    .iter()
                    .map(|img| Part::ImageUrl {
                        image_url: ImageUrl {
                            url: img.data_url().into_owned(),
                        },
                    })
                    .collect();
                parts.push(Part::Text {
                    text: m.content,
                    cache_control: None,
                });
                Some(Content::Parts(parts))
            },
            tool_calls: m
                .tool_calls
                .into_iter()
                .map(|tc| WireToolCall {
                    id: tc.id,
                    kind: "function",
                    function: WireToolCallFunction {
                        name: tc.name,
                        arguments: tc.arguments,
                    },
                })
                .collect(),
            tool_call_id: m.tool_call_id,
        });
    }

    if transcript {
        // The last turn that has text to carry it: an assistant turn of tool
        // calls alone has none, nor an image sent with no words, and
        // Anthropic refuses a breakpoint on an empty block.
        if let Some(last) = messages[first_turn..].iter_mut().rev().find(|m| {
            matches!(&m.content, Some(Content::Text(t)) if !t.is_empty())
                || matches!(&m.content, Some(Content::Parts(p))
                    if matches!(p.last(), Some(Part::Text { text, .. }) if !text.is_empty()))
        }) {
            last.content = match last.content.take() {
                Some(Content::Text(text)) => Some(Content::Parts(vec![Part::Text {
                    text,
                    cache_control: Some(EPHEMERAL),
                }])),
                Some(Content::Parts(mut parts)) => {
                    if let Some(Part::Text { cache_control, .. }) = parts.last_mut() {
                        *cache_control = Some(EPHEMERAL);
                    }
                    Some(Content::Parts(parts))
                }
                None => None,
            };
        }
    }

    let has_tools = !req.tools.is_empty();
    let tools = req
        .tools
        .into_iter()
        .map(|t| WireTool {
            kind: "function",
            function: WireFunction {
                name: t.name,
                description: t.description,
                parameters: if t.parameters.is_null() {
                    serde_json::json!({"type": "object", "properties": {}})
                } else {
                    t.parameters
                },
            },
        })
        .collect();

    Request {
        model: model.to_string(),
        messages,
        tools,
        // Forcing a tool with no tools declared is not a request the wire
        // accepts, so the choice rides on there being tools — Go's rule.
        tool_choice: req
            .tool_choice
            .filter(|_| has_tools)
            .map(|name| ToolChoice {
                kind: "function",
                function: NamedTool { name },
            }),
        // **A fixed temperature is sent none** (solid #3982): the model
        // refuses any value, so the request goes without it, said once.
        // **Mutated** (#611): `req.temperature` alone, and `tests/openai.rs`'s
        // `a_model_with_a_fixed_temperature_is_sent_none` is red.
        temperature: req.temperature.filter(|_| {
            super::model::takes_temperature(model)
                || crate::said_once(
                    model,
                    "this model's temperature is fixed: the request goes without one",
                )
        }),
        reasoning_effort: req.thinking.and_then(|t| super::model::effort(model, t)),
        max_completion_tokens: req.max_tokens,
        stream,
        stream_options: stream.then_some(StreamOptions {
            include_usage: true,
        }),
    }
}

// --------------------------------------------------------------- the response

#[derive(Debug, Deserialize)]
struct Response {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<WireUsage>,
}

#[derive(Debug, Deserialize)]
struct Choice {
    #[serde(default)]
    message: ChoiceMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ChoiceMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ResponseToolCall>,
    /// **The model's reasoning** (solid #3979), in either spelling a
    /// compatible server uses: `reasoning` (OpenRouter, vLLM's and SGLang's
    /// gateways) or `reasoning_content` (Ollama, DeepSeek). OpenAI's own
    /// models send neither. Read as any JSON, and taken only as a string
    /// (S1 of llm-wires#8's read): a gateway that puts an object there costs
    /// its reasoning, never the frame.
    #[serde(default)]
    reasoning: Option<serde_json::Value>,
    #[serde(default)]
    reasoning_content: Option<serde_json::Value>,
}

/// **The reasoning text of a message or a delta**, whichever field carried
/// it (solid #3979). Both present is a server that sends one twice; the
/// first non-empty string is the text, and anything that is not a string is
/// none.
pub(crate) fn reasoning_of(
    reasoning: Option<serde_json::Value>,
    reasoning_content: Option<serde_json::Value>,
) -> String {
    let text = |v: Option<serde_json::Value>| match v {
        Some(serde_json::Value::String(s)) if !s.is_empty() => Some(s),
        _ => None,
    };
    text(reasoning)
        .or_else(|| text(reasoning_content))
        .unwrap_or_default()
}

#[derive(Debug, Deserialize)]
struct ResponseToolCall {
    #[serde(default)]
    id: String,
    #[serde(default)]
    function: ResponseToolCallFunction,
}

#[derive(Debug, Default, Deserialize)]
struct ResponseToolCallFunction {
    #[serde(default)]
    name: String,
    #[serde(default)]
    arguments: String,
}

/// A completed turn.
///
/// An empty `choices` is an [`Error::Decode`] and not a panic: Go indexed
/// `Choices[0]` unconditionally and a gateway that answers 200 with no choice
/// took the process down with it.
pub(crate) fn response(text: &str) -> Result<ChatResponse> {
    let resp: Response = serde_json::from_str(text)
        .map_err(|e| Error::Decode(format!("{e} in {}", http::clip(text))))?;
    let Some(choice) = resp.choices.into_iter().next() else {
        return Err(Error::Decode("a 200 with no choices in it".into()));
    };

    let finish = choice
        .finish_reason
        .filter(|s| !s.is_empty())
        .map(|s| Finish::parse(&s));
    // A turn cut at a limit hands on no call ([`Finish::at_limit`]).
    let cut = finish.as_ref().is_some_and(Finish::at_limit);
    let tool_calls: Vec<ToolCall> = choice
        .message
        .tool_calls
        .into_iter()
        .filter(|_| !cut)
        .map(|tc| ToolCall {
            id: tc.id,
            name: tc.function.name,
            arguments: tc.function.arguments,
        })
        .collect();

    Ok(ChatResponse {
        refusal: None,
        message: Message {
            role: Role::Assistant,
            content: choice.message.content.unwrap_or_default(),
            images: Vec::new(),
            tool_calls: tool_calls.clone(),
            tool_call_id: None,
            reasoning: reasoning_of(choice.message.reasoning, choice.message.reasoning_content),
            // This wire signs nothing: there is nothing to send back.
            replay: None,
        },
        tool_calls,
        usage: resp.usage.map(usage).unwrap_or_default(),
        finish,
        model: resp.model.filter(|m| !m.trim().is_empty()),
    })
}

// -------------------------------------------------------------------- usage

#[derive(Debug, Default, Deserialize)]
pub(crate) struct WireUsage {
    #[serde(default, deserialize_with = "crate::types::count")]
    prompt_tokens: u32,
    #[serde(default, deserialize_with = "crate::types::count")]
    completion_tokens: u32,
    #[serde(default)]
    prompt_tokens_details: Option<PromptDetails>,
    #[serde(default)]
    completion_tokens_details: Option<CompletionDetails>,
}

#[derive(Debug, Default, Deserialize)]
struct PromptDetails {
    #[serde(default, deserialize_with = "crate::types::count")]
    cached_tokens: u32,
    /// OpenRouter's count of tokens written to a Claude's cache (solid #4377);
    /// absent from OpenAI's own answer, which bills no write.
    #[serde(default, deserialize_with = "crate::types::count")]
    cache_write_tokens: u32,
}

#[derive(Debug, Default, Deserialize)]
struct CompletionDetails {
    #[serde(default, deserialize_with = "crate::types::count")]
    reasoning_tokens: u32,
}

/// The one seat for this wire's counters, shared by the blocking and the
/// streaming path. `cache_creation` is OpenRouter's `cache_write_tokens`, which
/// a Claude behind it reports (solid #4377); OpenAI bills no write and sends
/// none, so it stays 0 there.
pub(crate) fn usage(u: WireUsage) -> Usage {
    let prompt = u.prompt_tokens_details.unwrap_or_default();
    Usage {
        input: u.prompt_tokens,
        output: u.completion_tokens,
        cached: prompt.cached_tokens,
        cache_creation: prompt.cache_write_tokens,
        reasoning: u
            .completion_tokens_details
            .unwrap_or_default()
            .reasoning_tokens,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Pin: a turn cut at its limit hands on no call**, not streamed.
    /// **Mutated**: the `cut` filter dropped — red.
    #[test]
    fn a_blocking_turn_cut_at_its_limit_hands_on_no_call() {
        let r = response(
            r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[
                {"id":"call_a","type":"function","function":{"name":"delete_rows","arguments":"{\"where\":"}}]},
                "finish_reason":"length"}]}"#,
        )
        .unwrap();
        assert_eq!(r.finish, Some(Finish::Length));
        assert!(r.tool_calls.is_empty() && r.message.tool_calls.is_empty());
    }

    /// **Pin: a `null` count is none sent.** **Mutated**: the counter's
    /// reader dropped — the parse fails, red.
    #[test]
    fn a_null_count_is_none_sent() {
        let u: WireUsage = serde_json::from_str(
            r#"{"prompt_tokens": 12, "completion_tokens": null,
                "prompt_tokens_details": {"cached_tokens": null},
                "completion_tokens_details": {"reasoning_tokens": null}}"#,
        )
        .unwrap();
        let u = usage(u);
        assert_eq!((u.input, u.output, u.cached, u.reasoning), (12, 0, 0, 0));
    }
    use crate::{Message, Tool};

    fn json(req: Request) -> serde_json::Value {
        serde_json::to_value(req).unwrap()
    }

    /// A tool loop's second pass: a question, a call, its result.
    fn a_tool_loop(cache: bool) -> ChatRequest {
        ChatRequest {
            messages: vec![
                Message::user("which deals closed?"),
                Message::assistant("").with_tool_calls(vec![ToolCall {
                    id: "call_1".into(),
                    name: "sql".into(),
                    arguments: "{}".into(),
                }]),
                Message::tool("call_1", "3 rows"),
            ],
            tools: vec![Tool {
                name: "sql".into(),
                description: "read the lake".into(),
                parameters: serde_json::json!({"type": "object"}),
            }],
            system: "the skill and the catalog".into(),
            system_volatile: "now: 21:00".into(),
            cache_stable_prefix: cache,
            ..ChatRequest::default()
        }
    }

    /// **A Claude behind OpenRouter is sent two breakpoints** (solid #4377): the
    /// stable system text, its own part ahead of the volatile one, and the
    /// transcript's last turn; none on a tool, none anywhere else. **Mutated**
    /// (#611): `mark` without `caches_by_breakpoint`, the other-model half red;
    /// `transcript` set false, red; the system arm's `EPHEMERAL` → `None`, red.
    #[test]
    fn a_claude_behind_openrouter_is_sent_two_breakpoints() {
        let out = json(request(
            a_tool_loop(true),
            "anthropic/claude-sonnet-5.5",
            false,
        ));
        let mark = serde_json::json!({"type": "ephemeral"});
        assert_eq!(
            out["messages"][0]["content"],
            serde_json::json!([
                {"type": "text", "text": "the skill and the catalog", "cache_control": mark},
                {"type": "text", "text": "now: 21:00"},
            ]),
            "{out}"
        );
        assert_eq!(
            out["messages"][3]["content"],
            serde_json::json!([{"type": "text", "text": "3 rows", "cache_control": mark}]),
            "{out}"
        );
        assert_eq!(
            out["messages"][1]["content"], "which deals closed?",
            "{out}"
        );
        assert!(out["tools"][0].get("cache_control").is_none(), "{out}");
        assert_eq!(out.to_string().matches("cache_control").count(), 2, "{out}");

        // OpenRouter's moving alias is the same Claude.
        let alias = json(request(
            a_tool_loop(true),
            "~anthropic/claude-sonnet-latest",
            false,
        ));
        assert_eq!(
            alias.to_string().matches("cache_control").count(),
            2,
            "{alias}"
        );

        // Any other model, and `prompt_cache: false`, are sent what they always were.
        for (model, cache) in [
            ("openai/gpt-5.1", true),
            ("gpt-4o", true),
            ("qwen3.6", true),
            ("anthropic/claude-sonnet-5.5", false),
        ] {
            let sent = json(request(a_tool_loop(cache), model, false));
            assert!(
                !sent.to_string().contains("cache_control"),
                "{model}: {sent}"
            );
            assert_eq!(
                sent["messages"][0]["content"], "the skill and the catalog\n\nnow: 21:00",
                "{model}"
            );
        }
    }

    /// **One message is marked at the system alone** (solid #4377): a
    /// `complete:` over a row it will not send again pays no cache write on
    /// it. And a transcript whose last turn is tool calls alone carries its
    /// breakpoint on the turn before. **Mutated** (#611): `len() > 1` → `> 0`,
    /// red; the text-only `find` → the last message, red.
    #[test]
    fn one_message_is_marked_at_the_system_alone() {
        let mut one = a_tool_loop(true);
        one.messages.truncate(1);
        let out = json(request(one, "anthropic/claude-sonnet-5.5", false));
        assert_eq!(out.to_string().matches("cache_control").count(), 1, "{out}");
        assert_eq!(
            out["messages"][1]["content"], "which deals closed?",
            "{out}"
        );

        let mut calling = a_tool_loop(true);
        calling.messages.truncate(2);
        let out = json(request(calling, "anthropic/claude-sonnet-5.5", false));
        assert_eq!(out.to_string().matches("cache_control").count(), 2, "{out}");
        assert!(out["messages"][2].get("content").is_none(), "{out}");
        assert_eq!(
            out["messages"][1]["content"][0]["cache_control"]["type"], "ephemeral",
            "{out}"
        );

        // An image sent with no words has no text to carry it either (#17's
        // read, N3): the turn before it is marked, never an empty part.
        // **Mutated** (#611): the `Parts` arm back to any parts, red.
        let mut pictured = a_tool_loop(true);
        pictured.messages.truncate(1);
        pictured
            .messages
            .push(Message::user("").with_images([crate::Image::from_bytes("image/png", b"png")]));
        let out = json(request(pictured, "anthropic/claude-sonnet-5.5", false));
        assert_eq!(out.to_string().matches("cache_control").count(), 2, "{out}");
        assert_eq!(
            out["messages"][1]["content"][0]["cache_control"]["type"], "ephemeral",
            "{out}"
        );
        assert!(
            !out["messages"][2].to_string().contains("cache_control"),
            "{out}"
        );
    }

    /// **The writes a Claude behind OpenRouter reports are counted** (solid
    /// #4377): `cache_write_tokens` is `cache_creation`, beside the reads.
    /// OpenAI's own answer has none and stays 0. **Mutated** (#611):
    /// `cache_creation: 0` again, red.
    #[test]
    fn openrouters_cache_writes_are_counted() {
        let u: WireUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 20000, "completion_tokens": 300,
            "prompt_tokens_details": {"cached_tokens": 18000, "cache_write_tokens": 1500}
        }))
        .unwrap();
        let u = usage(u);
        assert_eq!((u.input, u.cached, u.cache_creation), (20000, 18000, 1500));
        let plain: WireUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 10, "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 8}
        }))
        .unwrap();
        assert_eq!(usage(plain).cache_creation, 0);
    }

    #[test]
    fn the_system_prompt_is_the_first_message() {
        let out = json(request(
            ChatRequest::ask("You are terse.", "Say hi"),
            "gpt-4o-mini",
            false,
        ));
        assert_eq!(
            out,
            serde_json::json!({
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": "You are terse."},
                    {"role": "user", "content": "Say hi"},
                ],
            }),
            "a plain ask sends nothing it was not given"
        );
    }

    #[test]
    fn the_volatile_system_text_follows_the_stable_text_in_one_message() {
        // One system message, the stable part first: the server-side prefix
        // match runs from the front, so the stable text still caches whatever
        // follows it. Each half alone is sent as it is.
        let req = |stable: &str, volatile: &str| ChatRequest {
            messages: vec![Message::user("hi")],
            system: stable.into(),
            system_volatile: volatile.into(),
            ..ChatRequest::default()
        };
        let system = |r: ChatRequest| json(request(r, "gpt-4o", false))["messages"][0].clone();
        assert_eq!(
            system(req("You are terse.", "It is 10:00.")),
            serde_json::json!({"role": "system", "content": "You are terse.\n\nIt is 10:00."})
        );
        assert_eq!(
            system(req("", "It is 10:00.")),
            serde_json::json!({"role": "system", "content": "It is 10:00."})
        );
        assert_eq!(
            json(request(req("You are terse.", ""), "gpt-4o", false)),
            serde_json::json!({
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": "You are terse."},
                    {"role": "user", "content": "hi"},
                ],
            }),
            "an empty volatile part sends nothing: the shape without the field, exactly"
        );
    }

    #[test]
    fn a_tool_turn_round_trips_through_the_wires_shape() {
        let req = ChatRequest {
            messages: vec![
                Message::user("weather in NYC?"),
                Message::assistant("").with_tool_calls(vec![ToolCall {
                    id: "call_123".into(),
                    name: "get_weather".into(),
                    arguments: r#"{"location":"NYC"}"#.into(),
                }]),
                Message::tool("call_123", "17C"),
            ],
            tools: vec![Tool {
                name: "get_weather".into(),
                description: "the weather".into(),
                parameters: serde_json::json!({"type": "object"}),
            }],
            tool_choice: Some("get_weather".into()),
            temperature: Some(0.2),
            max_tokens: Some(256),
            thinking: None,
            system: String::new(),
            system_volatile: String::new(),
            cache_stable_prefix: true,
        };
        let out = json(request(req, "gpt-4o", false));
        assert_eq!(
            out,
            serde_json::json!({
                "model": "gpt-4o",
                "messages": [
                    {"role": "user", "content": "weather in NYC?"},
                    // No content key at all: an assistant turn that is only
                    // tool calls must not send an empty string.
                    {"role": "assistant", "tool_calls": [{
                        "id": "call_123",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"location\":\"NYC\"}"},
                    }]},
                    {"role": "tool", "content": "17C", "tool_call_id": "call_123"},
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "the weather",
                        "parameters": {"type": "object"},
                    },
                }],
                "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                "temperature": 0.2,
                "max_completion_tokens": 256,
            }),
            "cache_stable_prefix leaves the OpenAI request byte-identical"
        );
    }

    /// **Pin: an answer names the model that answered** (solid #3980): the
    /// dated id behind an alias, as the provider sent it; an answer that
    /// names none, or names it empty, is `None`.
    #[test]
    fn an_answer_names_the_model_that_answered() {
        let said =
            response(r#"{"model":"gpt-4o-2024-08-06","choices":[{"message":{"content":"Hi."}}]}"#)
                .unwrap();
        assert_eq!(said.model.as_deref(), Some("gpt-4o-2024-08-06"));
        for body in [
            r#"{"choices":[{"message":{"content":"Hi."}}]}"#,
            r#"{"model":" ","choices":[{"message":{"content":"Hi."}}]}"#,
        ] {
            assert_eq!(response(body).unwrap().model, None, "{body}");
        }
    }

    /// **Pin: a non-streamed answer carries its reasoning** (solid #3979),
    /// in either spelling; one with none carries an empty string.
    #[test]
    fn an_answer_carries_its_reasoning_in_either_spelling() {
        for body in [
            r#"{"choices":[{"message":{"content":"Three","reasoning":"Counted."},"finish_reason":"stop"}]}"#,
            r#"{"choices":[{"message":{"content":"Three","reasoning_content":"Counted."},"finish_reason":"stop"}]}"#,
        ] {
            let said = response(body).unwrap();
            assert_eq!(said.message.reasoning, "Counted.", "{body}");
            assert_eq!(said.message.content, "Three");
        }
        let plain = response(r#"{"choices":[{"message":{"content":"Three"}}]}"#).unwrap();
        assert!(plain.message.reasoning.is_empty());
        // An empty `reasoning` beside a full `reasoning_content` is the
        // latter; an object under `reasoning` is none and costs nothing (S1).
        let both = response(
            r#"{"choices":[{"message":{"content":"Three","reasoning":"","reasoning_content":"Counted."}}]}"#,
        )
        .unwrap();
        assert_eq!(both.message.reasoning, "Counted.");
        let odd = response(
            r#"{"choices":[{"message":{"content":"Three","reasoning":{"summary":"x"}}}]}"#,
        )
        .unwrap();
        assert_eq!(odd.message.content, "Three");
        assert!(odd.message.reasoning.is_empty());
    }

    /// **`thinking` is `reasoning_effort`, and `off` is `none`** (solid
    /// #3783): what both OpenAI's reasoning models and an Ollama `/v1`
    /// endpoint read; unset sends no key, so a model that does not reason is
    /// never asked to.
    #[test]
    fn thinking_is_reasoning_effort_and_off_is_none() {
        use crate::Thinking;
        let with = |t: Option<Thinking>| {
            let mut req = ChatRequest::ask("", "hi");
            req.thinking = t;
            json(request(req, "qwen3.6", false))
        };
        assert!(
            with(None).get("reasoning_effort").is_none(),
            "{}",
            with(None)
        );
        for (t, word) in [
            (Thinking::Off, "none"),
            (Thinking::Low, "low"),
            (Thinking::Medium, "medium"),
            (Thinking::High, "high"),
        ] {
            assert_eq!(with(Some(t))["reasoning_effort"], word, "{t:?}");
        }
    }

    #[test]
    fn streaming_asks_for_the_usage_it_would_not_otherwise_get() {
        let out = json(request(ChatRequest::ask("", "hi"), "gpt-4o", true));
        assert_eq!(out["stream"], serde_json::json!(true));
        assert_eq!(
            out["stream_options"],
            serde_json::json!({"include_usage": true})
        );
        // And a blocking turn sends neither.
        let out = json(request(ChatRequest::ask("", "hi"), "gpt-4o", false));
        assert!(out.get("stream").is_none(), "{out}");
        assert!(out.get("stream_options").is_none(), "{out}");
    }

    #[test]
    fn a_tool_choice_without_tools_is_not_sent() {
        let req = ChatRequest {
            messages: vec![Message::user("hi")],
            tool_choice: Some("get_weather".into()),
            ..ChatRequest::default()
        };
        let out = json(request(req, "gpt-4o", false));
        assert!(out.get("tool_choice").is_none(), "{out}");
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
        let out = json(request(req, "gpt-4o", false));
        assert_eq!(
            out["tools"][0]["function"]["parameters"],
            serde_json::json!({"type": "object", "properties": {}})
        );
    }

    #[test]
    fn a_200_with_no_choices_is_an_error_and_not_a_panic() {
        match response(r#"{"id":"x","choices":[]}"#) {
            Err(Error::Decode(why)) => assert!(why.contains("no choices"), "{why}"),
            other => panic!("{other:?}"),
        }
    }
}
