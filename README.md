# llm-wires

One `Provider` trait over the **Anthropic** and **OpenAI** HTTP shapes — tools,
streaming, and a key that cannot accidentally be printed — and beside it a
`Judge` trait over **TypeSafe**'s System One, for typed questions with
calibrated answers, an `Embed` trait over the OpenAI embeddings shape, for
text turned into vectors, and an `Extract` trait over **Cloudflare Workers
AI**'s Clairic, for typed values read out of text.

```rust
use llm_wires::{ChatRequest, Wire};

let client = llm_wires::build(
    Wire::anthropic("https://api.anthropic.com", "claude-haiku-4-5"),
    Some(wire_secret::Secret::from("sk-ant-…")),
)?;
let answer = client.chat(ChatRequest::ask("You are terse.", "Say hi")).await?;
println!("{}", answer.message.content);
```

Point the same code at OpenAI, or at anything that speaks its shape:

```rust
Wire::openai("https://api.openai.com/v1", "gpt-4o-mini")
Wire::openai("http://localhost:11434/v1", "llama3")   // ollama is just the OpenAI wire
```

## What it is

A wire, not a framework. It knows how to turn a `ChatRequest` into an HTTP
request for either shape and turn the answer back into a `ChatResponse` — and
nothing above that. No agent loop, no memory, no notion of what a "model card"
or a "deployment" is; those belong to whoever is calling.

- **Two shapes, one type.** `ChatRequest` carries `messages`, `tools`,
  `tool_choice`, `system`, `system_volatile`, `temperature`, `max_tokens` and
  `cache_stable_prefix`. Anthropic gets a `system` field and `tool_use` content
  blocks; OpenAI gets a leading system message and `tool_calls`. The caller
  writes it once.
- **Tools on both.** A `ToolCall` keeps its arguments as *the JSON text the
  model produced*, not a parsed `Value` — a stream assembles it from fragments,
  and a model that emits invalid JSON is a fact the caller should see rather
  than an error thrown three layers below where it can be reported.
- **Streaming with no `close`.** `chat_stream` hands back a `Stream`, so a
  caller `select!`s on it against a cancellation like any future, and
  **dropping the stream drops the response body** — which is what closes the
  connection. There is nothing to remember to call.
- **Prefix caching where it exists.** `cache_stable_prefix` marks the system
  prompt and tool definitions. Anthropic acts on it, and so does the OpenAI
  wire for a Claude behind OpenRouter (`anthropic/…`): the stable system text
  as a content part with `cache_control`, and the transcript's last turn once
  there is more than one, with OpenRouter's `cache_write_tokens` read as the
  write. OpenAI and its other compatibles cache prefixes server-side with no
  flag, so for them it is read and ignored, and the request is byte-identical
  either way.
- **A stable system prompt and a volatile one.** `system` is what stays the
  same bytes across requests; `system_volatile` is what changes — a clock, the
  record in hand. Anthropic sends it as a block of its own after the
  breakpoint; OpenAI appends it to the system message after the stable text.
  Either way the volatile part never sits inside the stable prefix — but it is
  still ahead of `messages`, so the transcript behind it is not part of any
  reusable prefix. Per-request text that has a user turn to ride belongs on
  that turn.
- **`ring`, not `aws-lc-rs`.** TLS is `rustls` with `rustls-no-provider` and a
  preconfigured config, so a binary that already ships `ring` does not end up
  linking two crypto backends.

## `Judge`: the TypeSafe wire

TypeSafe does not chat. A request is one `state` plus a map of typed questions,
and each answer is a distribution the model calibrated, not text we parsed. So
it is a second trait beside `Provider`, not extra methods on it — a deployment
that judges cannot chat, and one interface would force a method that always
errors. The `Wire` enum is still one, so a caller keeps one switch.

```rust
use llm_wires::{Answer, Judgement, Question, Wire};

let judge = llm_wires::build_judge(
    Wire::typesafe("https://api.typesafe.ai", "jev-latest"),
    Some(wire_secret::Secret::from("ts-…")),
)?;
let verdict = judge.judge(
    Judgement::of("Help! My payouts have been failing for 3 days.")
        .ask("is_urgent", Question::noul("Does this convey urgency?"))
        .ask("department", Question::choice("Which team should handle this?", [
            ("billing", "Payments, invoicing, refunds"),
            ("technical", "Bugs, outages, integrations"),
        ]))
        .ask("frustration", Question::score("How frustrated is the customer?",
            ["Calm", "Frustrated", "Very angry"])),
).await?;

match &verdict.answers["department"] {
    Answer::Choice { choice, confidence, .. } if *confidence > 0.8 => act(choice),
    Answer::Choice { .. } => review(),
    _ => unreachable!("a choice question gets a choice answer, or an Error::Decode"),
}
```

- **Four question kinds, four answer kinds.** `noul` (yes/no, answered as a
  probability), `choice` (labelled options, answered with the pick and the
  whole distribution), `score` (an ordered rubric, answered as a weighted
  level between the ends), `box` (where something is in an image, answered
  as four edges in fractions of it). Every leaf — the state, the instructions, a
  description — is a `serde_json::Value`, because the wire takes text, an
  object, an array or `null` at each of them.
- **A 200 that is not what we asked is an error.** An answer missing for a
  question, or of the wrong kind, is `Error::Decode`, not a verdict with a
  hole a caller could read as a no.
- **No retries, no thresholds.** A 429's `retry-after` is surfaced on
  `Error::Api` and not acted on; what confidence is enough to act on is the
  caller's number. The provider's request id rides the same error, on every
  wire.
- **A refusal keeps its code.** When the body names one, `Error::Api` carries
  the provider's machine-readable `code` beside the sentence — a systemone
  daemon's `STATE_TRUNCATED`, hosted TypeSafe's `max_tokens_exceeded` — and
  `Error::code()` reads it off any error, so a caller routes on the code and
  never matches text the provider is free to reword.
- Read from the published SDK (`@typesafe-ai/sdk` 0.6.0) rather than the
  docs' prose, where the two differ.

### Images

A judgement carries images as `assets`, each under a reference the caller
writes wherever the image belongs — in the state, an instruction, a
criterion — and the server puts the image in its place:

```rust
use llm_wires::{Image, Judgement, Question};

let judgement = Judgement::of(serde_json::json!({"photo": "ref-6e1d0b7c"}))
    .image("ref-6e1d0b7c", Image::from_bytes("image/jpeg", &bytes))
    .ask("mug", Question::locate("the coffee mug in `photo`"))
    .ask("mug_visible", Question::noul("Is there a coffee mug in `photo`?"));
```

The images header TypeSafe requires goes on a request with an image or a box
question, and on no other. What the server would refuse is refused before
the socket, naming the reference: an asset referenced nowhere, a file that
is not a PNG or a JPEG, or a side outside 280–1568 pixels, read from the
file's own header — measured live, both ends inclusive. The wire refuses
rather than resizes, as the server does. Box questions need Jev 1.14
(`jev-preview`); `jev-latest` refuses them.

The same `Image` goes on a chat turn: `Message::user(…).with_images([…])`
sends Anthropic `image` blocks and OpenAI `image_url` parts, before the
text. Only a user turn may carry one.

## `Judge`: OpenAI's Decisions API

The OpenAI wire judges too: `build_judge` on `Wire::openai` posts to
`{endpoint}/decisions`, the way `build_embed` reaches `/embeddings` on the same
wire. The deployment says which body (`gpt-6-luna` is the only decision model
at the writing), and the `Judgement` and `Verdict` are the TypeSafe ones, so a
caller swaps judges by swapping the wire.

```rust
let judge = llm_wires::build_judge(
    Wire::openai("https://api.openai.com/v1", "gpt-6-luna"),
    Some(wire_secret::Secret::from("sk-…")),
)?;
// the same Judgement as above, the same Verdict back
```

| question | `/v1/decisions` | answer |
|---|---|---|
| `noul` | `predicate` | `probability` as `Answer::Noul { yes }` |
| `choice` | `choice`, `choices: [{value, description}]` | the pick, every option's probability, `confidence` |
| `score` | `score`, `levels: [{label, description}]`, 2 to 10 | the weighted index, one probability per level, `confidence` |
| `box` | none | refused before the socket (`Error::Invalid`) |

- **The distribution is kept**, as on TypeSafe: nothing collapses an answer to
  its top option.
- **The caller's question names never reach the model**: questions go out as
  `q0`, `q1`, … and come back under the caller's names.
- **A refusal is `Error::Refused`**, naming every question the model declined.
  The API answers a declined question with `{"type": "refusal"}` beside the
  others, and a verdict has no holes.
- A JSON state goes in as an `input_json` part. Images go in the same user
  message, each after a text part holding its reference. A noul's described
  outcomes become further instruction parts, since a predicate has no
  criteria of its own.
- No retries, no thresholds, `Error::Api` with OpenAI's `code` and
  `x-request-id`, a 429's `retry-after` surfaced. Pinned against replies
  recorded live on 2026-10-25 (`tests/decisions.rs`), and
  `tests/decisions_live.rs` makes the round trip by hand.

## `Judge`: OpenRouter's Decisions API

OpenRouter's alpha Decisions API speaks System One field for field — the
same `state`, the same map of questions, the same answers — so it is
TypeSafe's converter at `{endpoint}/decisions`, one more arm of
`build_judge`, routing to whichever provider serves the decider you name:

```rust
use llm_wires::{OPENROUTER_DECISIONS_ENDPOINT, Wire};

let judge = llm_wires::build_judge(
    Wire::openrouter_decisions(OPENROUTER_DECISIONS_ENDPOINT, "typesafe/jev-1.14"),
    Some(wire_secret::Secret::from("sk-or-…")),
)?;
```

`cloudflare/clef-flash` and `openai/gpt-6-luna-decisions` answer on the same
wire. None of TypeSafe's SDK headers go out, and images and box questions
pass without TypeSafe's images switch. OpenRouter reports what each call
billed, and `Verdict::cost` carries it in dollars (about $0.00002 a call);
on TypeSafe's own API, which reports none, it is `None`. A question a model
answers with `{"type": "refusal"}` beside the others is `Error::Refused` on
both System One wires — though when OpenAI's decider refused through
OpenRouter on 2026-11-23, OpenRouter sent a 502 for the whole call instead,
which stays `Error::Api` with OpenRouter's sentence and its `x-generation-id`.

## `Embed`: vectors

An embedding deployment does not chat either, so it is a third trait behind the
same `Wire` switch. A batch of texts goes out and one vector per text comes
back, **in the order the texts went out** — the wire obeys the `index` each row
carries rather than trusting the array's order, because the caller is about to
pair these with its own rows by position and store them in a fixed-width
column, where an answer that is nearly right is worse than no answer. A row
missing, a row twice, a row for an input that was not sent, or a width that
disagrees with the rest is an `Error::Decode` that names which. The model is
the client's, as everywhere else in this crate, and here it matters most: a
vector is only comparable with vectors from the same model, so an index belongs
to one model and a request field would let a typo mix two of them.

```rust
use llm_wires::{EmbedRequest, Wire};

let embed = llm_wires::build_embed(
    Wire::openai("https://api.openai.com/v1", "text-embedding-3-small"),
    Some(wire_secret::Secret::from("sk-…")),
)?;
let answer = embed.embed(EmbedRequest::of(["the first row", "the second"])).await?;
assert_eq!(answer.vectors.len(), 2);          // one per input, same order
assert_eq!(answer.usage.output, 0);           // embeddings bill the input side
```

`dimensions` is optional and omitted from the body when nothing asked for it,
so a gateway that has never heard of the field is not handed it; the request
names `encoding_format: "float"` because the vendor SDKs ask for base64 and
this wire decodes floats. An empty batch, an empty text in one, or a width of
zero is refused before the socket, naming the row — a server's 400 about a
batch of two thousand is not a sentence anybody can act on. Azure embeddings
are the same wire at Azure's URL, the deployment in the path.

## `Extract`: typed values, on Workers AI

Clairic (`@cf/cloudflare/clairic`) reads a text — and up to four images —
against a map of typed fields, and answers each with its declared type or
`null`: never a string to parse. That is neither a turn, a verdict nor a
vector, so it is a fourth trait behind the same switch, built with
`build_extract` on `Wire::WorkersAi` and refused once at build on every other
wire.

```rust
use llm_wires::{Extraction, Fact, FieldType, Wire};

let extract = llm_wires::build_extract(
    Wire::workers_ai(
        "https://api.cloudflare.com/client/v4",
        "your-account-id",
        "@cf/cloudflare/clairic",
    ),
    Some(wire_secret::Secret::from("cf-…")),
)?;
let found = extract
    .extract(
        Extraction::of("I paid $649.00 plus $52.10 tax.")
            .field("amount_paid", FieldType::number())
            .field("tracking_number", FieldType::Text),
    )
    .await?;
// Fact::Number { value: Some(701.1), guess: Some(701.1), p_null, confidence }
// Fact::Text   { value: None, guess: Some("$52.10"), span: Some(..), .. }
```

The nine field types are the schema's — text, number, date, time, datetime,
duration, list, estimate, forecast — each with its own options. A scalar
answer carries `value`, the `guess` it would have made when `value` is `null`,
`p_null` and a `confidence`; text carries its character span in the state;
an estimate is a `Distribution` — a median, an 80% interval, the tails past
the bounds, and the 99 percentiles when asked; a forecast is one
`Distribution` per step, a row each.
An answer of another type, or a value of the wrong JSON kind, is an
`Error::Decode` that names the field — never coerced. The request is sorted,
so it is the same bytes twice. Cloudflare's `{result, success, errors}`
envelope is unwrapped here, its `errors` become the error's message, and
`cf-ray` is the request id.

Read from the model's published JSON schemas rather than the launch post,
which leaves names out: percentiles are a request-wide `include_quantiles`,
a forecast takes an `interval`, and images are data URLs or
`{content_type, base64}`. Cloudflare's decision model, Clef, would be a
`Judge` on the same wire and is not here yet.

## TLS: hybrid post-quantum key exchange (0.12)

Every wire reaches its endpoint over rustls on **aws-lc-rs**, with
`X25519MLKEM768` offered first and X25519, P-256 and P-384 after it, so a
server without ML-KEM still answers (solid #4004). Up to 0.11 the provider
was `ring`, always; it has no ML-KEM.

- **Building it** needs aws-lc-sys's toolchain: a C compiler, and cmake on
  targets where `cc` alone does not build it. `wasm32-unknown-unknown` is not
  a target.
- **The provider is the process's, else aws-lc-rs's default.** A program that
  installs a rustls `CryptoProvider` as its default (`install_default`)
  chooses the groups every wire offers: a CNSA profile of ML-KEM-1024, say.
  One that installs a provider with no ML-KEM group gets classical key
  exchange, and the crate says so once at WARN. `llm_wires::tls_groups()`
  names the groups a wire offers, in order.
- **What each endpoint agreed is logged** (0.13.1): the first time a host
  agrees a key exchange group, and whenever it changes, at INFO through
  `tracing` ("TLS key exchange with api.example.com: X25519MLKEM768"), with
  "classical" said where there is no ML-KEM. `llm_wires::tls_agreed(host)`
  answers the same.
- **FIPS** needs nothing here: enable `rustls/fips` and install the FIPS
  provider as the default, and the wires use it.
- **Semver:** 0.12 because feature unification can change a downstream
  build. An application that enabled only rustls's `ring` and relied on
  `ClientConfig::builder()` installing a provider now has both providers on,
  and that call panics: install one with `install_default` instead.

## `wire-secret`

A key is a [`Secret`](secret/), not a `String`:

```rust
let key = wire_secret::Secret::from("sk-ant-…");
println!("{key}");        // <secret>
println!("{key:?}");      // <secret>
key.expose_str()?         // the only way out, and it is greppable
```

`Debug` and `Display` both print `<secret>`, so a key reaches a log line, a
trace field or an error message only when someone wrote `expose`. The buffer is
zeroed on drop. There is deliberately no `PartialEq` — a derived one compares
byte by byte and returns at the first difference, leaking the length of a
matching prefix through timing, in exactly the use the type invites.

It is a separate crate so that something wanting only this does not have to
link a keystore to get it.

## Testing

`--features test-support` exposes a fixture listener that stands a provider up
on a real socket, so callers can test their own code end to end against a real
HTTP round trip rather than a mock of one.

## Provenance

Both crates were extracted from the `providers` and `vault` crates of a private
codebase, where they have been in use. The extraction is byte-identical apart
from where `Secret` is imported from and two module doc-comments that referred
to the parent project. The upstream will migrate onto these published crates
rather than keeping a fork.

## License

MIT.
