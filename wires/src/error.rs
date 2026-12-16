//! One error for the crate.

use std::time::Duration;

/// What can go wrong between a `ChatRequest` (or a `Judgement`) and an answer.
///
/// The rule the [`Error::Api`] variant carries: an HTTP status arrives with
/// the **body's** error message and nothing of the request. A request holds
/// the prompt, the tool schemas and, for a wire that ever moved to a query
/// parameter, the key — none of which belongs in a message that ends up on a
/// pane, in a log line, or in a run's failure row.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A wire the enum declares and this crate does not speak yet.
    #[error("the {0} wire is declared but not built yet")]
    Unsupported(&'static str),

    /// [`crate::build`] got `None` where the wire must authenticate. Every
    /// wire must: a local ollama is served by passing the constant `"ollama"`,
    /// which is what the server itself accepts and ignores.
    #[error("the {0} wire needs a key")]
    NoKey(&'static str),

    /// A field of the wire that has no default worth guessing.
    #[error("{wire}: {field} is required")]
    Missing {
        wire: &'static str,
        field: &'static str,
    },

    /// A wire asked for the trait it does not speak: [`crate::build`] on the
    /// TypeSafe wire, which cannot chat, or [`crate::build_judge`] on Anthropic,
    /// Azure or Workers AI, which do not judge. A separate trait was the point — one
    /// interface would have forced a method that always errors — so the
    /// refusal happens once, at `build`, and not on every call.
    #[error("the {wire} wire cannot {verb}")]
    Cannot {
        wire: &'static str,
        verb: &'static str,
    },

    /// A request the wire will not send, because the server would refuse it
    /// and the reason is already known here: no questions, a score with one
    /// level. Refused before the socket, with the caller's own words for the
    /// field, so a solid step sees the mistake without a round trip.
    #[error("{wire}: {what}")]
    Invalid { wire: &'static str, what: String },

    /// The credential body is not text. Every wire we speak puts the key in a
    /// header, and a header value is bytes but a key that is not UTF-8 is a
    /// wrong body, not an exotic one.
    #[error("the {0} key is not text")]
    KeyNotText(&'static str),

    /// The endpoint, joined with the wire's path, is not a URL.
    #[error("endpoint {endpoint}: {why}")]
    Endpoint { endpoint: String, why: String },

    /// One of the card's extra headers is not a header. Refused rather than
    /// dropped: a gateway that needs a header does not work without it, and a
    /// silent drop makes that a 401 nobody can explain.
    #[error("{wire}: {what}")]
    BadHeader { wire: &'static str, what: String },

    /// The transport: connect, TLS, timeout, a body that stopped early.
    ///
    /// The URL is stripped on the way in (`without_url`). reqwest's own
    /// `Display` appends ` for url (…)`, which is the request again — and an
    /// endpoint's path can hold a deployment name, a tenant, or a gateway
    /// route an operator did not mean to put in a log line. The endpoint a
    /// caller is entitled to is [`crate::Info::endpoint`], which it already
    /// has, because it configured it.
    ///
    /// **`transparent`, so the operating system's words reach the operator.**
    /// reqwest's `Display` here is `error sending request` and nothing else;
    /// *connection refused*, *certificate has expired*, *timed out* all live
    /// in the cause it holds, and with no chain at all a person debugging an
    /// unreachable provider is told only that a request was sent. `anyhow`'s
    /// `{:#}` — what `solid`'s `main` prints — then reads
    /// `error sending request: client error (Connect): tcp connect error:
    /// Connection refused (os error 111)`.
    ///
    /// `transparent` and not `#[source]` on a `{0}` message, because those
    /// two together print reqwest's own line twice: the `Display` would
    /// interpolate the very error the chain starts at. Here the `Display` is
    /// the inner one and the chain begins **below** it, so each sentence
    /// appears once.
    ///
    /// It does not put the URL back: `without_url` already took it off the
    /// error this wraps, and the causes underneath are hyper's and the
    /// operating system's, which never carried it.
    #[error(transparent)]
    Http(reqwest::Error),

    /// The provider answered, and it answered no. `message` is the body's own
    /// `error.message` (or TypeSafe's `detail`) — never the request.
    ///
    /// `request_id` is the provider's own id for the exchange, from whichever
    /// header the wire uses (`request-id`, `x-request-id`,
    /// `x-typesafe-request-id`), so a failure row can be quoted to their
    /// support without the request. `retry_after` is a 429's `retry-after-ms`
    /// or `Retry-After`, surfaced and **not acted on**: this crate does not
    /// retry, the run above it does, and this is the number the run wants.
    ///
    /// `code` is the provider's machine-readable name for the refusal, when
    /// the body carries one: a systemone daemon's `STATE_TRUNCATED`, OpenAI's
    /// `context_length_exceeded`, Cloudflare's `10000`. It is what a caller
    /// routes on — send a truncated state to a judge with a longer window —
    /// so that nobody has to match the sentence, which is the provider's to
    /// reword. `None` when the body named no code; never made up here.
    ///
    /// `non_exhaustive`, so that the next thing a refusal carries is a field
    /// and not a breaking release: match it with `..`.
    ///
    /// `should_retry` is the provider's own `x-should-retry`, when it sent
    /// one: what [`Error::retry`] reads before the status.
    #[error("the provider answered {status}{}: {message}{}", code_tag(.code), tag(.request_id))]
    #[non_exhaustive]
    Api {
        status: u16,
        message: String,
        code: Option<String>,
        request_id: Option<String>,
        retry_after: Option<Duration>,
        should_retry: Option<bool>,
    },

    /// **The provider answered with a redirect, which this crate does not
    /// follow**: a key or a card's header must not go on to a host the
    /// operator never named, and a 307 or 308 would send the prompt again.
    /// `to` is the host the `Location` named, never its path or query;
    /// `None` when it named none. Point the endpoint at where it said.
    #[error(
        "the provider answered {status}, a redirect to {}; it is not followed, so nothing is sent on",
        .to.as_deref().unwrap_or("no named host")
    )]
    Redirect { status: u16, to: Option<String> },

    /// The stream itself failed: an `error` frame mid-turn, or a body that
    /// stopped with a tool call half built. Its own variant and not an
    /// [`Error::Api`] with a made-up status, because there was no status —
    /// the head said 200 and the body changed its mind.
    ///
    /// `kind` is the error's own type when the provider sent one
    /// (`overloaded_error`, `invalid_request_error`, `server_error`): what
    /// [`Error::retry`] reads. `None` for a body that broke off with no error
    /// of its own. `request_id` is the exchange's, from the response's head.
    /// `non_exhaustive`: build one with [`Error::stream`].
    #[error("the provider ended the stream: {message}{}{}", kind_tag(.kind), tag(.request_id))]
    #[non_exhaustive]
    Stream {
        message: String,
        kind: Option<String>,
        request_id: Option<String>,
    },

    /// A 200 in which the model declined to decide one or more questions:
    /// OpenAI's Decisions API answers each with `{"type": "refusal"}` while
    /// answering the rest. A verdict has no holes, so the whole judgement
    /// fails, naming every refused question by the caller's name.
    #[error("{wire}: the model refused to decide {}", .questions.join(", "))]
    Refused {
        wire: &'static str,
        questions: Vec<String>,
    },

    /// A 2xx, or a stream frame, that is not the shape the wire promises.
    #[error("the provider's reply did not parse: {0}")]
    Decode(String),

    /// The client's TLS could not be built: no roots on the box, or a crypto
    /// provider that refuses the default protocol versions.
    #[error("tls: {0}")]
    Tls(String),
}

/// ` (request …)` on the message when the provider gave an id, nothing when
/// it did not.
fn tag(request_id: &Option<String>) -> String {
    request_id
        .as_deref()
        .map_or_else(String::new, |id| format!(" (request {id})"))
}

/// ` (overloaded_error)` after a stream's message when the provider named
/// the error's type.
fn kind_tag(kind: &Option<String>) -> String {
    kind.as_deref()
        .map_or_else(String::new, |k| format!(" ({k})"))
}

/// ` STATE_TRUNCATED` after the status when the provider named a code.
fn code_tag(code: &Option<String>) -> String {
    code.as_deref()
        .map_or_else(String::new, |c| format!(" {c}"))
}

/// **Whether a failure is worth trying again, and how long to wait first**
/// ([`Error::retry`]). This crate never retries: the caller decides how
/// often and how long, and this is what it decides from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Retry {
    /// The same request may well be answered: a busy or failing provider, a
    /// body that broke off, a socket that died. `false` is a request that
    /// will be refused again as it is: a bad key, a bad request, a redirect.
    pub worth: bool,
    /// How long the provider asked to be left alone, when it said.
    pub after: Option<Duration>,
}

/// The error types a provider sends mid-stream for a failure on its side,
/// which the same request may get past. Any other named type is the
/// request's own, and an unknown one is taken as that too: a loop on a
/// failure nobody has named is the costlier mistake.
const PASSING: &[&str] = &[
    "overloaded_error",
    "api_error",
    "rate_limit_error",
    "server_error",
    "timeout_error",
];

/// **A refusal no wait helps**, whatever its status: OpenAI's
/// `insufficient_quota` arrives as a 429, and the account stays out of
/// credit however long the caller waits.
const SPENT: &[&str] = &["insufficient_quota"];

/// The statuses a provider sends for a failure that may pass: 408, 409, 429
/// and 5xx.
fn passes(status: u16) -> bool {
    matches!(status, 408 | 409 | 429 | 500..=599)
}

impl Error {
    /// The provider's code for a refusal, when it gave one; `None` for every
    /// other error, and for a refusal that named none.
    pub fn code(&self) -> Option<&str> {
        match self {
            Error::Api { code, .. } => code.as_deref(),
            _ => None,
        }
    }

    /// **Whether trying again is worth it, and after how long.** In order:
    ///
    /// - the provider's `x-should-retry`, when it sent one;
    /// - else the status: 408, 409, 429 and 5xx are worth it; every other
    ///   (400, 401, 403, 404, 422…) is not; and a code no wait helps
    ///   (`insufficient_quota`, a 429) is not, whatever the status;
    /// - an error mid-stream by its type: a provider's own failure
    ///   (`overloaded_error`, `api_error`, `rate_limit_error`,
    ///   `server_error`, `timeout_error`) is worth it, any other is not; a
    ///   type that is a number (`429`, `502`, as some gateways name it) goes
    ///   by the status rule; a body that broke off with no error of its own
    ///   is worth it;
    /// - a socket or a timeout is worth it;
    /// - everything else is the request's or the card's, and is not: a
    ///   missing key, a bad header, a redirect, a reply that does not parse.
    ///
    /// `after` is a 429's or 503's `retry-after`, when it came.
    pub fn retry(&self) -> Retry {
        let (worth, after) = match self {
            Error::Api {
                status,
                should_retry,
                retry_after,
                code,
                ..
            } => (
                should_retry.unwrap_or_else(|| {
                    !code.as_deref().is_some_and(|c| SPENT.contains(&c)) && passes(*status)
                }),
                *retry_after,
            ),
            Error::Stream { kind, .. } => (
                match kind.as_deref() {
                    None => true,
                    Some(k) if SPENT.contains(&k) => false,
                    // A gateway that names a mid-stream failure by its
                    // status (`"code": 429`) is read by the status rule.
                    Some(k) => match k.parse::<u16>() {
                        Ok(status) => passes(status),
                        Err(_) => PASSING.contains(&k),
                    },
                },
                None,
            ),
            Error::Http(e) => (!e.is_builder() && !e.is_redirect(), None),
            _ => (false, None),
        };
        Retry { worth, after }
    }

    /// A stream's failure, with no type and no request id yet.
    pub fn stream(message: impl Into<String>) -> Error {
        Error::Stream {
            message: message.into(),
            kind: None,
            request_id: None,
        }
    }

    /// The same failure, with the error type the provider named.
    pub(crate) fn of_kind(mut self, named: Option<String>) -> Error {
        if let Error::Stream { kind, .. } = &mut self {
            *kind = named;
        }
        self
    }

    /// The same failure, with the exchange's request id when it has none.
    pub(crate) fn in_request(mut self, id: &Option<String>) -> Error {
        if let Error::Stream { request_id, .. } = &mut self
            && request_id.is_none()
        {
            *request_id = id.clone();
        }
        self
    }
}

impl From<reqwest::Error> for Error {
    /// Written out rather than derived, for the one call it makes:
    /// `without_url`. Everything else about the error — the kind, the source,
    /// the operating system's own words — survives.
    fn from(e: reqwest::Error) -> Error {
        Error::Http(e.without_url())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
