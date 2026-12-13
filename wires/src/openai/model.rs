//! **What an OpenAI-shaped model takes for `reasoning_effort`**, by its id
//! (solid #3783). The OpenAI wire also carries Ollama's `/v1`, gateways and
//! any compatible server, so an id this table does not recognise as one of
//! OpenAI's own is sent the word as asked — `none` for `off`, which an Ollama
//! endpoint reads as no thinking and a model that does not think ignores
//! (0.40.11: qwen3.6 and nimble stop their trace; qwen3.6-nothink answers
//! the same either way).
//!
//! **And whether it takes a `temperature` at all** (solid #3982): a model
//! whose temperature is fixed answers any value with a 400.

use crate::Thinking;

/// An id as OpenAI spells it: lower case, past any `provider/` prefix.
fn bare(model: &str) -> String {
    model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .trim()
        .to_ascii_lowercase()
}

/// **The models whose temperature is fixed**, by bare id prefix: any
/// `temperature` is a 400 (`'temperature' must be 1`, subq-savant-1.4,
/// measured on solid #3978). This list is the one place it is kept.
const FIXED_TEMPERATURE: &[&str] = &["subq-savant-"];

/// **The models that always reason**: `reasoning_effort: none` is a 400
/// (*Thinking cannot be disabled for this model*, subq-savant-1.4, solid
/// #3978), so `off` sends nothing, as the o-series'.
const ALWAYS_REASONS: &[&str] = &["subq-savant-"];

/// **Whether a request on `model` may carry a `temperature`** (solid #3982):
/// false for a model in [`FIXED_TEMPERATURE`], whose request goes without
/// one, said once per model.
pub fn takes_temperature(model: &str) -> bool {
    let id = bare(model);
    !FIXED_TEMPERATURE.iter().any(|p| id.starts_with(p))
}

/// **The `reasoning_effort` a request on `model` sends for `thinking`**, or
/// `None` for none at all, said once:
/// - `gpt-4…`, `gpt-3…`, `chatgpt-4o…` reason not at all and refuse the field
///   at any value: never sent.
/// - the o-series (`o1`, `o3`, `o4-mini`…) take `low`, `medium`, `high` and
///   have no off: `off` sends nothing. So do the models in
///   [`ALWAYS_REASONS`].
/// - `gpt-5`, `gpt-5-mini`, `gpt-5-nano` (and their dated ids) take
///   `minimal` as their least, not `none`: `off` sends `minimal`.
/// - `gpt-5.1` on, and every id not OpenAI's own, take all four: `off` is
///   `none` (gpt-5.4 answers it with no reasoning tokens).
pub(crate) fn effort(model: &str, thinking: Thinking) -> Option<&'static str> {
    let id = bare(model);
    let word = match thinking {
        Thinking::Off => "none",
        other => other.as_str(),
    };
    if ["gpt-4", "gpt-3", "chatgpt-4o"]
        .iter()
        .any(|p| id.starts_with(p))
    {
        return crate::said_once(
            model,
            "this model does not reason: `reasoning_effort` is not sent",
        )
        .then_some(word);
    }
    let o_series = ["o1", "o3", "o4"].iter().any(|p| {
        id.strip_prefix(p)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('-'))
    }) || ALWAYS_REASONS.iter().any(|p| id.starts_with(p));
    if o_series && thinking == Thinking::Off {
        return crate::said_once(
            model,
            "this model cannot be told not to reason: `thinking: off` is not sent",
        )
        .then_some(word);
    }
    let gpt5_first = id == "gpt-5" || id.starts_with("gpt-5-");
    if gpt5_first && thinking == Thinking::Off {
        crate::said_once(
            model,
            "this model's least reasoning is `minimal`: `thinking: off` is sent as that",
        );
        return Some("minimal");
    }
    Some(word)
}

/// **A Claude by its id** (solid #4377): an id named `anthropic/…` (or
/// `~anthropic/…`, OpenRouter's moving alias), on any endpoint. The id is
/// what is read, never the endpoint, so a gateway that names its models this
/// way (LiteLLM, Vercel's AI Gateway) is sent the breakpoints as OpenRouter
/// is. Anthropic caches only what a request marks, and OpenRouter (measured)
/// passes a content part's `cache_control` through to it. Every other model
/// caches a prefix on its own, or not at all, and is sent none.
pub(crate) fn caches_by_breakpoint(model: &str) -> bool {
    let id = model.trim().to_ascii_lowercase();
    id.starts_with("anthropic/") || id.starts_with("~anthropic/")
}

#[cfg(test)]
mod tests {
    use super::effort;
    use crate::Thinking;

    /// **Each OpenAI-shaped model is sent only what it takes** (#3783's
    /// read, S2): a model that does not reason is sent nothing; the o-series
    /// has no off; the first gpt-5 line says `minimal` for it; gpt-5.1 on,
    /// an Ollama model and a gateway's id say `none`.
    #[test]
    fn each_model_is_sent_only_the_effort_it_takes() {
        for model in ["gpt-4o", "gpt-4.1-mini", "openai/gpt-4o", "gpt-3.5-turbo"] {
            for t in [Thinking::Off, Thinking::High] {
                assert_eq!(effort(model, t), None, "{model} {t:?}");
            }
        }
        for model in ["o3", "o4-mini", "o1-2024-12-17", "o3-mini"] {
            assert_eq!(effort(model, Thinking::Off), None, "{model}");
            assert_eq!(effort(model, Thinking::Low), Some("low"), "{model}");
        }
        for model in ["gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5-2025-08-07"] {
            assert_eq!(effort(model, Thinking::Off), Some("minimal"), "{model}");
            assert_eq!(effort(model, Thinking::Medium), Some("medium"), "{model}");
        }
        for model in [
            "gpt-5.1",
            "gpt-5.4",
            "gpt-5.4-mini",
            "qwen3.6:latest",
            "gemma4:12b-mlx",
            "o3x-local",
        ] {
            assert_eq!(effort(model, Thinking::Off), Some("none"), "{model}");
            assert_eq!(effort(model, Thinking::High), Some("high"), "{model}");
        }
    }
}
