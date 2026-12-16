//! The SSE reader: message events → [`Chunk`]s.
//!
//! Where the OpenAI wire sends one frame shape with a delta in it, this one
//! sends a small state machine: `message_start`, then a
//! `content_block_start` / `content_block_delta` / `content_block_stop` run
//! per block, then `message_delta` with the stop reason and the output
//! tokens, then `message_stop`. Go leaned on the vendor SDK's accumulator for
//! this; [`Reader::blocks`] is that accumulator, and it is twenty lines.
//!
//! Two things are deliberately not Go's:
//!
//! - **Tool calls ride the finish chunk**, as they do on the other wire, not
//!   the `content_block_stop` that completed them. [`crate::Chunk`] says
//!   "complete tool calls, emitted once with the finish frame", and a caller
//!   that runs tools should not have to know which wire answered it.
//! - **A body that stops with a tool call still open is an error**, not a
//!   quiet EOF — the same rule, and the same reason: the caller *runs* these.

use std::collections::{BTreeMap, VecDeque};

use serde::Deserialize;

use super::convert;
use crate::{Chunk, ChunkStream, Error, Result, ToolCall, ToolCallDelta, Usage, sse};

/// The body, framed and mapped.
pub(crate) fn chunks(resp: reqwest::Response) -> ChunkStream {
    // The exchange's id, read off the head before the body is: every error
    // the stream ends in carries it, so a failure row can be quoted to the
    // provider's support.
    let id = crate::http::request_id(resp.headers());
    let reader = Reader {
        frames: sse::Frames::new(resp),
        done: false,
        stopped: false,
        finished: false,
        pending: VecDeque::new(),
        blocks: BTreeMap::new(),
        kept: BTreeMap::new(),
        reasoned: false,
        usage: Usage::default(),
    };
    Box::pin(futures_util::StreamExt::map(
        futures_util::stream::unfold(reader, |mut r| async move {
            loop {
                if let Some(chunk) = r.pending.pop_front() {
                    return Some((Ok(chunk), r));
                }
                if r.done {
                    return None;
                }
                // `message_stop` is the end of the turn: nothing follows it, so
                // the body is not read again even if the connection stays open.
                if r.stopped {
                    r.done = true;
                    if let Err(e) = r.ended() {
                        return Some((Err(e), r));
                    }
                    continue;
                }
                match r.frames.next_data().await {
                    Ok(Some(data)) => {
                        if let Err(e) = r.event(&data) {
                            r.done = true;
                            return Some((Err(e), r));
                        }
                    }
                    Ok(None) => {
                        r.done = true;
                        // A body that closed before the turn said it finished,
                        // with neither a stop reason nor `message_stop`, may be
                        // cut short anywhere, text included: the OpenAI wire's
                        // rule. One that did say so and lost only its last
                        // event is a finished turn.
                        let ended = match r.finished || r.stopped {
                            true => r.ended(),
                            false => r.cut(),
                        };
                        if let Err(e) = ended {
                            return Some((Err(e), r));
                        }
                    }
                    Err(e) => {
                        r.done = true;
                        return Some((Err(e), r));
                    }
                }
            }
        }),
        move |r| r.map_err(|e| e.in_request(&id)),
    ))
}

/// A content block other than a tool call, assembling (solid #3979). Kept
/// exactly as it arrives: a signature is made over the block as it was.
#[derive(Debug)]
enum Kept {
    Thinking { text: String, signature: String },
    Redacted { data: String },
    Text(String),
}

/// One `tool_use` content block, assembling.
#[derive(Debug, Default)]
struct ToolBlock {
    /// Which of the turn's calls this is — 0, 1, 2 — and NOT the content
    /// block's index, which counts the text blocks too. [`ToolCallDelta`]'s
    /// `index` means "which of the parallel calls", and it has to mean the
    /// same thing on both wires or a caller has to know which answered it.
    ordinal: u32,
    id: String,
    name: String,
    /// The `input_json_delta` fragments, joined. Empty when the tool takes no
    /// arguments — this wire sends no fragments at all for those.
    arguments: String,
    /// `arguments` is a whole `input` the block opened with, as a gateway
    /// may send it, and the first fragment replaces it.
    whole: bool,
    /// Its `content_block_stop` came: the call is complete, and no
    /// fragments is a call with no arguments. A call without one at the
    /// finish was cut, and is never run.
    stopped: bool,
}

struct Reader {
    frames: sse::Frames,
    done: bool,
    /// `message_stop` was seen.
    stopped: bool,
    /// A `message_delta` carried the stop reason: the turn said it finished.
    finished: bool,
    /// Chunks one event produced, in order.
    pending: VecDeque<Chunk>,
    /// `tool_use` blocks under construction, by content-block index. Text
    /// blocks are not in here: their deltas carry their own text and nothing
    /// has to be remembered about them.
    blocks: BTreeMap<u32, ToolBlock>,
    /// **Every other content block, by its index** (solid #3979): thinking,
    /// redacted thinking and text, assembled as they stream. With `blocks`
    /// they are the turn in the order the model wrote it, drained onto the
    /// finish as its [`crate::Replay`] when it carried thinking.
    kept: BTreeMap<u32, Kept>,
    /// Reasoning has been streamed this turn, so the next block's starts
    /// with a blank line, as a non-streamed answer joins them.
    reasoned: bool,
    /// What the turn has cost so far. `message_start` reports the input side
    /// before a token of output exists and `message_delta` the output side at
    /// the end, so neither event has the whole of it and the reader keeps the
    /// running total.
    usage: Usage,
}

impl Reader {
    /// One event, mapped onto zero or more chunks.
    fn event(&mut self, data: &str) -> Result<()> {
        let event: WireEvent = serde_json::from_str(data)
            .map_err(|e| Error::Decode(format!("{e} in a stream event")))?;

        match event.kind.as_str() {
            // A failure the provider reports mid-stream rather than with a
            // status: overloaded, or a turn it will not finish. Without this
            // arm the turn ends in a clean EOF with no answer and nothing to
            // explain it.
            "error" => {
                let (message, kind) = match event.error {
                    Some(e) => (e.message, e.kind.filter(|k| !k.is_empty())),
                    None => (String::new(), None),
                };
                let message = match message.is_empty() {
                    true => "the provider sent an error event".to_string(),
                    false => message,
                };
                // Its type (`overloaded_error`, `invalid_request_error`) is
                // what says whether trying again is worth it
                // ([`Error::retry`]).
                return Err(Error::stream(message).of_kind(kind));
            }

            // The input side of the bill, before any output exists. Emitted
            // rather than only remembered: a caller showing cost as a turn
            // runs has the prompt's price from the first event.
            "message_start" => {
                let Some(message) = event.message else {
                    return Ok(());
                };
                // A WARN and nothing else: unobservable to a pin (#611's
                // word), its reading pinned on `convert::dropped`.
                convert::dropped(message.input_transformations.as_ref());
                if let Some(u) = message.usage {
                    self.merge(u);
                    self.emit_usage();
                }
            }

            "content_block_start" => {
                // A thinking block opens empty (its text streams as deltas);
                // a redacted one arrives whole, its `data` on the start.
                match event.content_block.as_ref().map(|b| b.kind.as_str()) {
                    Some("thinking") => {
                        let b = event.content_block.as_ref().expect("matched");
                        self.kept.insert(
                            event.index,
                            Kept::Thinking {
                                text: String::new(),
                                signature: b.signature.clone(),
                            },
                        );
                        self.think(event.index, &b.thinking);
                    }
                    Some("redacted_thinking") => {
                        let b = event.content_block.as_ref().expect("matched");
                        self.kept.insert(
                            event.index,
                            Kept::Redacted {
                                data: b.data.clone(),
                            },
                        );
                    }
                    Some("text") => {
                        let b = event.content_block.as_ref().expect("matched");
                        self.kept.insert(event.index, Kept::Text(b.text.clone()));
                    }
                    _ => {}
                }
                if let Some(block) = event.content_block
                    && block.kind == "tool_use"
                {
                    // The map holds only tool_use blocks, and is drained only
                    // by a finish, so its length is how many calls this turn
                    // has opened so far.
                    let ordinal = self.blocks.len() as u32;
                    // The input whole on the start, which some gateways
                    // send instead of fragments. The native wire opens with
                    // `{}` and streams the rest, which is no input yet.
                    let whole = block
                        .input
                        .as_ref()
                        .filter(|i| i.as_object().is_some_and(|o| !o.is_empty()))
                        .map(|i| i.to_string());
                    self.blocks.insert(
                        event.index,
                        ToolBlock {
                            ordinal,
                            id: block.id,
                            name: block.name,
                            whole: whole.is_some(),
                            arguments: whole.unwrap_or_default(),
                            stopped: false,
                        },
                    );
                }
            }

            "content_block_delta" => {
                let Some(delta) = event.delta else {
                    return Ok(());
                };
                match delta.kind.as_str() {
                    "text_delta" if !delta.text.is_empty() => {
                        if let Some(Kept::Text(text)) = self.kept.get_mut(&event.index) {
                            text.push_str(&delta.text);
                        }
                        self.pending.push_back(Chunk {
                            delta: delta.text,
                            ..Chunk::default()
                        });
                    }
                    "input_json_delta" if !delta.partial_json.is_empty() => {
                        // A fragment for a block that never started: not a
                        // panic and not a lost turn. Go indexed the
                        // accumulator and logged a warning; there is nothing
                        // to attribute the fragment to either way.
                        let Some(block) = self.blocks.get_mut(&event.index) else {
                            return Ok(());
                        };
                        if std::mem::take(&mut block.whole) {
                            block.arguments.clear();
                        }
                        block.arguments.push_str(&delta.partial_json);
                        self.pending.push_back(Chunk {
                            tool_call_delta: Some(ToolCallDelta {
                                index: block.ordinal,
                                id: block.id.clone(),
                                name: block.name.clone(),
                                delta: delta.partial_json,
                            }),
                            ..Chunk::default()
                        });
                    }
                    // **The reasoning, as the model thinks it** (solid #3979):
                    // streamed as it comes, and kept on its block for the
                    // finish. Empty under `display: "omitted"`, where only
                    // the signature arrives.
                    "thinking_delta" => self.think(event.index, &delta.thinking),
                    // **The signature, whole** (N5 of llm-wires#8's read): it
                    // arrives in one delta, and one a gateway also put on the
                    // start is replaced, never doubled.
                    "signature_delta" => {
                        if let Some(Kept::Thinking { signature, .. }) =
                            self.kept.get_mut(&event.index)
                        {
                            *signature = delta.signature;
                        }
                    }
                    // An empty delta, or a kind nobody has seen yet.
                    _ => {}
                }
            }

            // The block is complete. Nothing is emitted here — the assembled
            // call goes out with the finish, so one wire's callers are the
            // other's.
            "content_block_stop" => {
                if let Some(block) = self.blocks.get_mut(&event.index) {
                    block.stopped = true;
                }
            }

            // The stop reason and the output side of the bill.
            "message_delta" => {
                if let Some(u) = event.usage {
                    self.merge(u);
                }
                let (reason, details) = match event.delta {
                    Some(d) => (d.stop_reason, d.stop_details),
                    None => (None, None),
                };
                match reason.filter(|s| !s.is_empty()) {
                    Some(reason) => {
                        self.finished = true;
                        // **A call whose block never stopped was cut**: its
                        // arguments are not known to be whole, and no
                        // fragments is not `{}` until the block says it is
                        // done. Never handed on to be run.
                        let open: Vec<&str> = self
                            .blocks
                            .values()
                            .filter(|b| !b.stopped)
                            .map(|b| {
                                if b.name.is_empty() {
                                    "?"
                                } else {
                                    b.name.as_str()
                                }
                            })
                            .collect();
                        let finish = convert::finish(&reason);
                        // **A turn cut at a limit hands on no call**
                        // ([`Finish::at_limit`]): the last block may have
                        // got its stop and still be half its JSON, or none
                        // of it. The finish stays, so the caller knows why.
                        if finish.at_limit() {
                            self.blocks.clear();
                        } else if !open.is_empty() {
                            return Err(Error::stream(format!(
                                "the turn finished with {} tool call(s) never completed ({})",
                                open.len(),
                                open.join(", ")
                            )));
                        }
                        // The turn as it came, before its calls are drained.
                        let replay = self.replay();
                        // The only place the blocks are drained, so a caller
                        // never sees half an argument list.
                        let calls: Vec<ToolCall> = std::mem::take(&mut self.blocks)
                            .into_values()
                            .map(|b| ToolCall {
                                id: b.id,
                                name: b.name,
                                // No fragments at all, on a block that
                                // stopped, is a tool that takes no
                                // arguments, and `{}` is what it was called
                                // with — not an empty string, which is not
                                // JSON.
                                arguments: if b.arguments.is_empty() {
                                    "{}".into()
                                } else {
                                    b.arguments
                                },
                            })
                            .collect();
                        self.pending.push_back(Chunk {
                            tool_calls: calls,
                            replay,
                            finish: Some(finish),
                            refusal: convert::refusal(details),
                            usage: self.reportable(),
                            ..Chunk::default()
                        });
                    }
                    // A usage-only `message_delta`, which the wire does not
                    // send today but which costs nothing to carry.
                    None => self.emit_usage(),
                }
            }

            "message_stop" => self.stopped = true,

            // `ping`, and any event type added after this was written. Neither
            // is a failure.
            _ => {}
        }
        Ok(())
    }

    /// **Reasoning text for block `index`**: kept on its block as it came,
    /// and streamed — a new block's first text after a blank line, so the
    /// stream reads as a non-streamed answer's joined reasoning does (N3).
    /// Nothing is emitted for empty text.
    fn think(&mut self, index: u32, text: &str) {
        if text.is_empty() {
            return;
        }
        let first = match self.kept.get_mut(&index) {
            Some(Kept::Thinking { text: kept, .. }) => {
                let first = kept.is_empty();
                kept.push_str(text);
                first
            }
            _ => false,
        };
        let reasoning = match first && self.reasoned {
            true => format!("\n\n{text}"),
            false => text.to_string(),
        };
        self.reasoned = true;
        self.pending.push_back(Chunk {
            reasoning,
            ..Chunk::default()
        });
    }

    /// **The turn as the model wrote it**, every block in index order
    /// ([`convert::replay_of`]), drained. `None` for a turn with no thinking.
    fn replay(&mut self) -> Option<crate::Replay> {
        let mut at: BTreeMap<u32, serde_json::Value> = std::mem::take(&mut self.kept)
            .into_iter()
            .map(|(i, k)| {
                (
                    i,
                    match k {
                        Kept::Thinking { text, signature } => serde_json::json!(
                            {"type": "thinking", "thinking": text, "signature": signature}
                        ),
                        Kept::Redacted { data } => {
                            serde_json::json!({"type": "redacted_thinking", "data": data})
                        }
                        Kept::Text(text) => serde_json::json!({"type": "text", "text": text}),
                    },
                )
            })
            .collect();
        for (i, b) in &self.blocks {
            let input = match b.arguments.trim() {
                "" => serde_json::json!({}),
                // A call whose arguments are not JSON cannot be sent back as
                // it came: the turn is rebuilt instead, and says so there.
                text => serde_json::from_str(text).ok()?,
            };
            at.insert(
                *i,
                serde_json::json!({"type": "tool_use", "id": b.id, "name": b.name, "input": input}),
            );
        }
        convert::replay_of(at.into_values().collect())
    }

    /// Fold an event's counters into the running total.
    ///
    /// Field by field, keeping what was already reported: `message_start`
    /// carries the input tokens and a zero output, `message_delta` the output
    /// tokens and — depending on the deployment — the input ones again or not
    /// at all. Overwriting wholesale would lose whichever half the last event
    /// left out.
    fn merge(&mut self, u: convert::WireUsage) {
        let next = convert::usage(u);
        for (field, value) in [
            (&mut self.usage.input, next.input),
            (&mut self.usage.output, next.output),
            (&mut self.usage.cached, next.cached),
            (&mut self.usage.cache_creation, next.cache_creation),
            (&mut self.usage.reasoning, next.reasoning),
        ] {
            if value != 0 {
                *field = value;
            }
        }
    }

    /// The running total, or `None` when nothing has been reported — so a
    /// caller can tell "no usage on this event" from "a turn that cost
    /// nothing", which does not happen.
    fn reportable(&self) -> Option<Usage> {
        (!self.usage.is_zero()).then_some(self.usage)
    }

    fn emit_usage(&mut self) {
        if let Some(usage) = self.reportable() {
            self.pending.push_back(Chunk {
                usage: Some(usage),
                ..Chunk::default()
            });
        }
    }

    /// **A body that closed before the turn said it finished**: no stop
    /// reason and no `message_stop`. An error, whatever arrived before it —
    /// text that stops there is not known to be the whole answer.
    fn cut(&mut self) -> Result<()> {
        let calls = std::mem::take(&mut self.blocks).len();
        Err(Error::stream(match calls {
            0 => "the body ended before the turn finished: no stop reason and no \
                      message_stop, so the answer may be cut short"
                .to_string(),
            n => format!(
                "the body ended before the turn finished, with {n} tool call(s) still \
                     unfinished: no stop reason and no message_stop"
            ),
        }))
    }

    /// What the end of the body means when a tool call was still open.
    ///
    /// The OpenAI wire's rule, for the OpenAI wire's reason: arguments with no
    /// finish behind them are not known to be complete, and the caller this
    /// feeds *runs* them. A body that stops there is a gateway that died,
    /// which the run engine should retry rather than half-execute. Reached
    /// only once the turn said it finished: a body that closes before is
    /// [`Reader::cut`], text or not.
    fn ended(&mut self) -> Result<()> {
        if self.blocks.is_empty() {
            return Ok(());
        }
        let names: Vec<String> = std::mem::take(&mut self.blocks)
            .into_values()
            .map(|b| {
                if b.name.is_empty() {
                    "?".into()
                } else {
                    b.name
                }
            })
            .collect();
        Err(Error::stream(format!(
            "the body ended mid tool call, with {} still unfinished ({})",
            names.len(),
            names.join(", ")
        )))
    }
}

// ------------------------------------------------------------ the event shape

/// One event, flattened.
///
/// The wire names the event twice — an SSE `event:` line and the payload's own
/// `type` — and this reads the payload's, so a gateway that drops the `event:`
/// line loses nothing. One struct rather than an enum per type because the
/// fields do not collide: `delta` is a block delta on one event and the
/// message's stop reason on another, and both fit the same optional shape.
#[derive(Debug, Deserialize)]
struct WireEvent {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    index: u32,
    #[serde(default)]
    message: Option<WireMessage>,
    #[serde(default)]
    content_block: Option<WireBlock>,
    #[serde(default)]
    delta: Option<WireDelta>,
    #[serde(default)]
    usage: Option<convert::WireUsage>,
    #[serde(default)]
    error: Option<WireError>,
}

#[derive(Debug, Deserialize)]
struct WireMessage {
    #[serde(default)]
    usage: Option<convert::WireUsage>,
    /// What the provider changed in the request before the model saw it
    /// (S3 of llm-wires#8's read): a `thinking_dropped` here is a turn sent
    /// back whose reasoning the model did not get.
    #[serde(default)]
    input_transformations: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct WireBlock {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: String,
    /// A `text` block's opening text (usually empty).
    #[serde(default)]
    text: String,
    /// A `thinking` block's text and signature, as `content_block_start`
    /// opens it (usually both empty, the deltas bringing them).
    #[serde(default)]
    thinking: String,
    #[serde(default)]
    signature: String,
    /// A `redacted_thinking` block's encrypted body.
    #[serde(default)]
    data: String,
    /// A `tool_use` block's input as the start carries it: `{}` on the
    /// native wire, whole on a gateway that sends no fragments.
    #[serde(default)]
    input: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct WireDelta {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    partial_json: String,
    /// A `thinking_delta`'s text, and a `signature_delta`'s signature.
    #[serde(default)]
    thinking: String,
    #[serde(default)]
    signature: String,
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    stop_details: Option<convert::WireStopDetails>,
}

#[derive(Debug, Deserialize)]
struct WireError {
    #[serde(default)]
    message: String,
    #[serde(rename = "type", default)]
    kind: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Finish;

    fn reader() -> Reader {
        Reader {
            frames: sse::Frames::over(Box::pin(futures_util::stream::empty())),
            done: false,
            stopped: false,
            finished: false,
            pending: VecDeque::new(),
            blocks: BTreeMap::new(),
            kept: BTreeMap::new(),
            reasoned: false,
            usage: Usage::default(),
        }
    }

    /// The finish's replay, as JSON.
    fn replayed(out: &[Chunk]) -> serde_json::Value {
        let finish = out.iter().find(|c| c.finish.is_some()).expect("finish");
        let replay = finish.replay.as_ref().expect("a replay");
        serde_json::from_str(replay.as_json()).unwrap()
    }

    /// **Pin: a thinking turn streams its reasoning before the first answer
    /// token, and hands the turn out with the finish as it came** (solid
    /// #3979). A recorded `display: "summarized"` stream: a thinking block
    /// whose text arrives in two deltas and whose signature in one, a
    /// redacted block, then the text. The reasoning chunks come first; the
    /// finish's replay is the three blocks, in order, exactly as received.
    #[test]
    fn a_thinking_turn_streams_its_reasoning_first_and_keeps_its_blocks() {
        let mut r = reader();
        let out = events(
            &mut r,
            &[
                r#"{"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":0}}}"#,
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"The rows are "}}"#,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"counted."}}"#,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-1"}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"opaque"}}"#,
                r#"{"type":"content_block_stop","index":1}"#,
                r#"{"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}"#,
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"Three."}}"#,
                r#"{"type":"content_block_stop","index":2}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":20}}"#,
                r#"{"type":"message_stop"}"#,
            ],
        );
        let first_text = out.iter().position(|c| !c.delta.is_empty()).expect("text");
        let reasoning: String = out[..first_text]
            .iter()
            .map(|c| c.reasoning.as_str())
            .collect();
        assert_eq!(reasoning, "The rows are counted.");
        assert!(out[first_text..].iter().all(|c| c.reasoning.is_empty()));
        assert_eq!(
            replayed(&out),
            serde_json::json!([
                {"type": "thinking", "thinking": "The rows are counted.", "signature": "sig-1"},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "text", "text": "Three."},
            ])
        );
    }

    /// **Pin: an interleaved turn goes back in the order it came** (B1 of
    /// llm-wires#8's read). Opus 5.5's parallel calls, as `[thinking,
    /// tool_use, thinking, tool_use]`: the replay is those four blocks in
    /// that order, never the thinking gathered first. The second block's
    /// reasoning streams after the first call has (N2), and starts with the
    /// blank line a non-streamed answer joins blocks with (N3). A signature
    /// a gateway put on the start as well as in its delta is not doubled
    /// (N5).
    #[test]
    fn an_interleaved_turn_keeps_its_blocks_in_order() {
        let mut r = reader();
        let out = events(
            &mut r,
            &[
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":"sig-a"}}"#,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Read the rows."}}"#,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-a"}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_a","name":"query","input":{}}}"#,
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"n\":1}"}}"#,
                r#"{"type":"content_block_stop","index":1}"#,
                r#"{"type":"content_block_start","index":2,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"thinking_delta","thinking":"Then the totals."}}"#,
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"signature_delta","signature":"sig-b"}}"#,
                r#"{"type":"content_block_stop","index":2}"#,
                r#"{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"toolu_b","name":"query","input":{}}}"#,
                r#"{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"z\":1,\"a\":2}"}}"#,
                r#"{"type":"content_block_stop","index":3}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#,
            ],
        );
        let reasoning: Vec<&str> = out
            .iter()
            .filter(|c| !c.reasoning.is_empty())
            .map(|c| c.reasoning.as_str())
            .collect();
        assert_eq!(reasoning, ["Read the rows.", "\n\nThen the totals."]);
        let call = out
            .iter()
            .position(|c| c.tool_call_delta.is_some())
            .unwrap();
        let second = out.iter().rposition(|c| !c.reasoning.is_empty()).unwrap();
        assert!(call < second, "{out:?}");
        assert_eq!(
            replayed(&out),
            serde_json::json!([
                {"type": "thinking", "thinking": "Read the rows.", "signature": "sig-a"},
                {"type": "tool_use", "id": "toolu_a", "name": "query", "input": {"n": 1}},
                {"type": "thinking", "thinking": "Then the totals.", "signature": "sig-b"},
                {"type": "tool_use", "id": "toolu_b", "name": "query", "input": {"z": 1, "a": 2}},
            ])
        );
        // **The input's keys in the model's order** (N9): `z` before `a`.
        let finish = out.iter().find(|c| c.finish.is_some()).unwrap();
        let text = finish.replay.as_ref().unwrap().as_json();
        assert!(text.contains(r#"{"z":1,"a":2}"#), "{text}");
    }

    /// **Pin: under `display: "omitted"` the block is kept, and nothing
    /// streams** (solid #3979, N6 of llm-wires#8's read): an empty thinking
    /// block with a signature yields no chunk at all — only the text and the
    /// finish are emitted — and its block still rides the finish.
    #[test]
    fn an_omitted_thinking_block_streams_nothing_and_is_kept() {
        let mut r = reader();
        let out = events(
            &mut r,
            &[
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":""}}"#,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-2"}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hi."}}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"}}"#,
            ],
        );
        assert_eq!(out.len(), 2, "{out:?}");
        assert_eq!(out[0].delta, "Hi.");
        assert_eq!(
            replayed(&out),
            serde_json::json!([
                {"type": "thinking", "thinking": "", "signature": "sig-2"},
                {"type": "text", "text": "Hi."},
            ])
        );
    }

    /// **Pin: text a thinking block opens with streams too** (N6), and a
    /// block a `max_tokens` cut left unsigned is not kept (N4): a turn whose
    /// only thinking is such a block has nothing to send back.
    #[test]
    fn a_block_opening_with_text_streams_it_and_an_unsigned_one_is_not_kept() {
        let mut r = reader();
        let out = events(
            &mut r,
            &[
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"Already.","signature":""}}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}"#,
            ],
        );
        assert_eq!(out[0].reasoning, "Already.");
        let finish = out.iter().find(|c| c.finish.is_some()).expect("finish");
        assert_eq!(finish.replay, None);
    }

    fn events(r: &mut Reader, data: &[&str]) -> Vec<Chunk> {
        for d in data {
            r.event(d).unwrap();
        }
        r.pending.drain(..).collect()
    }

    /// **Pin: a turn cut at its limit hands on no call** (llm-wires#19's
    /// read), streamed: a block that got its stop with half its JSON, one
    /// cut before its first fragment, and one that never stopped, each at
    /// `max_tokens` (and at a full window) — the finish kept, no call, no
    /// error. **Mutated**: the `at_limit` arm dropped — red.
    #[test]
    fn a_turn_cut_at_its_limit_hands_on_no_call() {
        let start = r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_a","name":"delete_rows","input":{}}}"#;
        let half = r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"where\":"}}"#;
        let stop = r#"{"type":"content_block_stop","index":0}"#;
        for (reason, finished) in [
            ("max_tokens", Finish::Length),
            ("model_context_window_exceeded", Finish::ContextWindow),
        ] {
            let end = format!(r#"{{"type":"message_delta","delta":{{"stop_reason":"{reason}"}}}}"#);
            for shape in [
                vec![start, half, stop],
                vec![start, stop],
                vec![start, half],
            ] {
                let mut r = reader();
                let mut all: Vec<&str> = shape.clone();
                all.push(&end);
                let out = events(&mut r, &all);
                let finish = out.iter().find(|c| c.finish.is_some()).expect("a finish");
                assert_eq!(finish.finish, Some(finished.clone()));
                assert!(finish.tool_calls.is_empty(), "{shape:?}");
            }
        }
    }

    /// **Pin: a streamed refusal carries why, on its finish.** **Mutated**:
    /// the delta's details unread — red.
    #[test]
    fn a_streamed_refusal_carries_why_on_its_finish() {
        let mut r = reader();
        let out = events(
            &mut r,
            &[r#"{"type":"message_delta","delta":{"stop_reason":"refusal",
                 "stop_details":{"type":"refusal","category":"bio","explanation":null}}}"#],
        );
        let finish = out.iter().find(|c| c.finish.is_some()).expect("a finish");
        assert_eq!(finish.finish, Some(Finish::ContentFilter));
        let why = finish.refusal.as_ref().expect("why");
        assert_eq!(why.category.as_deref(), Some("bio"));
        assert_eq!(why.explanation, None);
    }

    #[test]
    fn a_text_turn_streams_its_deltas_and_ends_with_the_whole_bill() {
        let mut r = reader();
        let out = events(
            &mut r,
            &[
                r#"{"type":"message_start","message":{"id":"msg_1","role":"assistant",
                   "content":[],"usage":{"input_tokens":100,"output_tokens":0,
                   "cache_read_input_tokens":64,"cache_creation_input_tokens":8}}}"#,
                r#"{"type":"content_block_start","index":0,
                   "content_block":{"type":"text","text":""}}"#,
                r#"{"type":"content_block_delta","index":0,
                   "delta":{"type":"text_delta","text":"Hello "}}"#,
                r#"{"type":"ping"}"#,
                r#"{"type":"content_block_delta","index":0,
                   "delta":{"type":"text_delta","text":"world"}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},
                   "usage":{"output_tokens":8}}"#,
                r#"{"type":"message_stop"}"#,
            ],
        );
        assert!(r.stopped);

        // The input side is known from the first event.
        let first = out[0].usage.expect("message_start carries the input side");
        assert_eq!((first.input, first.output), (100, 0));
        assert_eq!((first.cached, first.cache_creation), (64, 8));

        let text: String = out.iter().map(|c| c.delta.as_str()).collect();
        assert_eq!(text, "Hello world");

        // And the finish carries BOTH halves: `message_delta` reports only the
        // output tokens, so a reader that overwrote would report input 0.
        let last = out.last().unwrap();
        assert_eq!(last.finish, Some(Finish::Stop));
        let usage = last.usage.expect("the finish carries the whole bill");
        assert_eq!((usage.input, usage.output), (100, 8));
        assert_eq!((usage.cached, usage.cache_creation), (64, 8));

        // And it is the LAST usage, not the sum of them: a caller that adds
        // the chunks up bills this turn for 200 input tokens, because the
        // number on each chunk is the running total and not an increment.
        let summed: u32 = out.iter().filter_map(|c| c.usage).map(|u| u.input).sum();
        assert_eq!(summed, 200, "the trap `Chunk::usage`'s doc names");
        assert_eq!(usage.input, 100, "the turn cost 100");
    }

    #[test]
    fn a_tool_call_assembles_from_its_fragments_and_rides_the_finish() {
        let mut r = reader();
        let out = events(
            &mut r,
            &[
                r#"{"type":"message_start","message":{"usage":{"input_tokens":42}}}"#,
                r#"{"type":"content_block_start","index":0,
                   "content_block":{"type":"text","text":""}}"#,
                r#"{"type":"content_block_delta","index":0,
                   "delta":{"type":"text_delta","text":"Looking."}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"content_block_start","index":1,
                   "content_block":{"type":"tool_use","id":"toolu_a","name":"search","input":{}}}"#,
                r#"{"type":"content_block_delta","index":1,
                   "delta":{"type":"input_json_delta","partial_json":"{\"query\":"}}"#,
                r#"{"type":"content_block_delta","index":1,
                   "delta":{"type":"input_json_delta","partial_json":"\"acme\"}"}}"#,
                r#"{"type":"content_block_stop","index":1}"#,
                // A second call with no arguments at all: this wire sends no
                // fragments for one.
                r#"{"type":"content_block_start","index":2,
                   "content_block":{"type":"tool_use","id":"toolu_b","name":"now","input":{}}}"#,
                r#"{"type":"content_block_stop","index":2}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"},
                   "usage":{"output_tokens":30}}"#,
            ],
        );

        // The fragments come out in arrival order, each carrying the identity
        // of the call it belongs to.
        let deltas: Vec<(u32, &str, &str, &str)> = out
            .iter()
            .filter_map(|c| c.tool_call_delta.as_ref())
            .map(|d| (d.index, d.id.as_str(), d.name.as_str(), d.delta.as_str()))
            .collect();
        assert_eq!(
            deltas,
            vec![
                // 0, though it is the SECOND content block: the index is
                // which of the parallel calls, as on the other wire.
                (0, "toolu_a", "search", r#"{"query":"#),
                (0, "toolu_a", "search", r#""acme"}"#),
            ]
        );

        // Nothing is emitted at content_block_stop: the assembled calls ride
        // the finish, as they do on the other wire.
        let last = out.last().unwrap();
        assert_eq!(last.finish, Some(Finish::ToolCalls));
        assert_eq!(
            last.tool_calls,
            vec![
                ToolCall {
                    id: "toolu_a".into(),
                    name: "search".into(),
                    arguments: r#"{"query":"acme"}"#.into(),
                },
                ToolCall {
                    id: "toolu_b".into(),
                    name: "now".into(),
                    // Not an empty string: `{}` is what it was called with.
                    arguments: "{}".into(),
                },
            ],
            "assembled in block order, complete"
        );
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&last.tool_calls[0].arguments).unwrap(),
            serde_json::json!({"query": "acme"}),
            "and therefore parseable, which is the point"
        );
        let usage = last.usage.unwrap();
        assert_eq!((usage.input, usage.output), (42, 30));
    }

    #[test]
    fn an_error_event_ends_the_turn_with_the_reason_and_no_invented_status() {
        let mut r = reader();
        match r
            .event(r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#)
        {
            Err(Error::Stream { message, .. }) => assert_eq!(message, "Overloaded"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_body_that_ends_mid_tool_call_is_refused_rather_than_handed_on() {
        let mut r = reader();
        events(
            &mut r,
            &[
                r#"{"type":"content_block_start","index":0,
                   "content_block":{"type":"tool_use","id":"toolu_a","name":"search"}}"#,
                r#"{"type":"content_block_delta","index":0,
                   "delta":{"type":"input_json_delta","partial_json":"{\"query\":"}}"#,
            ],
        );
        match r.ended() {
            Err(Error::Stream { message, .. }) => {
                assert!(message.contains("ended mid tool call"), "{message}");
                assert!(message.contains("search"), "{message}");
            }
            other => panic!("{other:?}"),
        }

        // A turn whose calls reached the caller on a finish has nothing
        // outstanding, and is the benign shape a body that just closes makes.
        let mut r = reader();
        events(
            &mut r,
            &[
                r#"{"type":"content_block_start","index":0,
                   "content_block":{"type":"tool_use","id":"toolu_a","name":"search"}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#,
            ],
        );
        assert!(r.ended().is_ok());
    }

    /// **Pin: a call whose block never stopped is not run with `{}`.** A
    /// tool that takes no arguments sends no fragments, and `{}` is what it
    /// was called with only once its `content_block_stop` says the block is
    /// whole; a finish that comes before it is a call cut short, and an
    /// error, never a call. **Mutated**: the `stopped` check dropped — the
    /// call goes out with `{}`, red.
    #[test]
    fn a_call_cut_before_its_arguments_is_never_run_with_none() {
        let mut r = reader();
        r.event(r#"{"type":"content_block_start","index":0,
               "content_block":{"type":"tool_use","id":"toolu_a","name":"delete_rows","input":{}}}"#)
        .unwrap();
        match r.event(r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#) {
            Err(Error::Stream { message, .. }) => {
                assert!(message.contains("never completed"), "{message}");
                assert!(message.contains("delete_rows"), "{message}");
            }
            other => panic!("{other:?}"),
        }
        assert!(r.pending.iter().all(|c| c.tool_calls.is_empty()));

        // Stopped with no fragments: a call with no arguments, `{}`.
        let mut r = reader();
        let out = events(
            &mut r,
            &[
                r#"{"type":"content_block_start","index":0,
                   "content_block":{"type":"tool_use","id":"toolu_a","name":"now","input":{}}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#,
            ],
        );
        let calls = &out.iter().find(|c| c.finish.is_some()).unwrap().tool_calls;
        assert_eq!(calls[0].arguments, "{}");
    }

    /// **Pin: an input sent whole on the start is the call's arguments**,
    /// as a gateway that sends no fragments does; and the native wire's
    /// `{}` opening, followed by fragments, is not doubled. **Mutated**:
    /// the start's input unread — red at the first.
    #[test]
    fn an_input_sent_whole_on_the_start_is_kept() {
        let mut r = reader();
        let out = events(
            &mut r,
            &[
                r#"{"type":"content_block_start","index":0,
                   "content_block":{"type":"tool_use","id":"toolu_a","name":"search","input":{"query":"acme"}}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#,
            ],
        );
        let calls = &out.iter().find(|c| c.finish.is_some()).unwrap().tool_calls;
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].arguments).unwrap(),
            serde_json::json!({"query": "acme"})
        );

        let mut r = reader();
        let out = events(
            &mut r,
            &[
                r#"{"type":"content_block_start","index":0,
                   "content_block":{"type":"tool_use","id":"toolu_a","name":"search","input":{"query":"x"}}}"#,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"acme\"}"}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#,
            ],
        );
        let calls = &out.iter().find(|c| c.finish.is_some()).unwrap().tool_calls;
        assert_eq!(
            calls[0].arguments, r#"{"query":"acme"}"#,
            "the fragments replace the start's"
        );
    }

    #[test]
    fn a_fragment_for_a_block_that_never_started_is_not_a_panic() {
        // Adversarial, and Go's own test: a delta whose index has no block.
        let mut r = reader();
        let out = events(
            &mut r,
            &[r#"{"type":"content_block_delta","index":7,
                 "delta":{"type":"input_json_delta","partial_json":"{\"x\":1}"}}"#],
        );
        assert!(out.is_empty(), "{out:?}");
        assert!(r.ended().is_ok());
    }
}
