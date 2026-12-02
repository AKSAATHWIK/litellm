//! The cache marks providers read with the rules their docs state, and the limits a model's cost
//! map entry states for them.

use litellm_model_catalog::Model;

use super::rules::Rule;

const TOOL_CACHE_POINT: &str = "supports_bedrock_tool_cache_point";

/// A cache mark a provider reads, which sets what a breakpoint limit counts and what else it
/// refuses a prompt over. The provider serving a call picks it, not the request format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray)]
pub enum MarkFormat {
    /// Anthropic's `cache_control`, read by the Anthropic API, Bedrock InvokeModel, Vertex AI and
    /// Foundry. Automatic caching takes one of the breakpoints.
    CacheControl,
    /// Bedrock Converse's `cachePoint` block.
    CachePoint,
    /// OpenAI's `prompt_cache_breakpoint`. The implicit mode's own breakpoint takes one of the
    /// writes.
    PromptCacheBreakpoint,
}

/// What a breakpoint limit counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counted {
    Breakpoints,
    /// Writes, not marks. A mark over an already cached prefix writes nothing, so counting marks
    /// never lets a request past this limit.
    CacheWrites,
}

impl MarkFormat {
    pub const fn counted(self) -> Counted {
        match self {
            Self::CacheControl | Self::CachePoint => Counted::Breakpoints,
            Self::PromptCacheBreakpoint => Counted::CacheWrites,
        }
    }

    pub(super) const fn rules(self) -> &'static [Rule] {
        match self {
            Self::CacheControl => &[
                Rule::WithinBreakpointLimit,
                Rule::LongerTtlFirst,
                Rule::AutomaticMatchesItsBlock,
                Rule::ToolsTakeMarks,
            ],
            Self::CachePoint => &[
                Rule::WithinBreakpointLimit,
                Rule::LongerTtlFirst,
                Rule::ToolsTakeMarks,
            ],
            Self::PromptCacheBreakpoint => &[Rule::WithinBreakpointLimit],
        }
    }
}

/// What a model's cost map entry states about its breakpoints. A model whose entry states
/// nothing takes what every documented model takes today: four breakpoints, tools included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheLimits {
    pub most_marks: usize,
    pub tools_take_marks: bool,
}

impl Default for CacheLimits {
    fn default() -> Self {
        Self {
            most_marks: 4,
            tools_take_marks: true,
        }
    }
}

impl From<&Model> for CacheLimits {
    /// What `model` states, the documented limits where it states nothing.
    fn from(model: &Model) -> Self {
        let documented = Self::default();
        Self {
            most_marks: model
                .attributes
                .prompt_cache_max_breakpoints
                .and_then(|most| usize::try_from(most).ok())
                .unwrap_or(documented.most_marks),
            tools_take_marks: model
                .capabilities
                .get(TOOL_CACHE_POINT)
                .copied()
                .unwrap_or(documented.tools_take_marks),
        }
    }
}

/// The mark a call writes and the limits of the model it reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CacheModel {
    pub(super) format: MarkFormat,
    pub(super) limits: CacheLimits,
}

impl From<MarkFormat> for CacheModel {
    fn from(format: MarkFormat) -> Self {
        Self {
            format,
            limits: CacheLimits::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use litellm_model_catalog::Model;
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::CacheLimits;

    /// The Bedrock prompt caching guide's model table, read 2026-12-03, lists four checkpoints for
    /// every model and no tool checkpoints for Nova.
    #[rstest]
    #[case::nothing_stated(json!({}), CacheLimits::default())]
    #[case::fewer_marks(json!({"prompt_cache_max_breakpoints": 2}), CacheLimits { most_marks: 2, tools_take_marks: true })]
    #[case::no_tool_marks(json!({"supports_bedrock_tool_cache_point": false}), CacheLimits { most_marks: 4, tools_take_marks: false })]
    fn limits_are_what_the_model_states(#[case] stated: Value, #[case] limits: CacheLimits) {
        let Value::Object(stated) = stated else {
            panic!("case fields are an object")
        };
        let row = [("litellm_provider".to_owned(), json!("bedrock"))]
            .into_iter()
            .chain(stated)
            .collect();

        assert_eq!(
            CacheLimits::from(&Model::from_fields(&row).unwrap()),
            limits
        );
    }
}
