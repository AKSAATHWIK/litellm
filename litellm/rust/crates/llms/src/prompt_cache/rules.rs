//! Encodes provider rules that limit cache breakpoint placement.

use super::{
    format::CacheModel,
    prompt::{Prompt, Section},
};

/// What a provider refuses a prompt over. This module's `AGENTS.md` lists the docs each quotes,
/// and each `MarkFormat` names the ones its provider holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rule {
    /// No more breakpoints than the model's limit, automatic caching's included.
    WithinBreakpointLimit,
    /// "a 1-hour cache entry must appear before any 5-minute cache entries".
    LongerTtlFirst,
    /// Automatic caching lands on the last block that takes a breakpoint, and a breakpoint of
    /// another ttl already there is refused.
    AutomaticMatchesItsBlock,
    /// No breakpoint on the tools of a model whose "Fields that accept prompt cache checkpoints"
    /// leave them out.
    ToolsTakeMarks,
}

impl Rule {
    fn holds(self, prompt: &Prompt<'_>, model: CacheModel) -> bool {
        match self {
            Self::WithinBreakpointLimit => remaining_breakpoints(prompt, model).is_some(),
            Self::LongerTtlFirst => prompt
                .breakpoints()
                .is_sorted_by(|before, after| before >= after),
            Self::AutomaticMatchesItsBlock => {
                match (
                    prompt.automatic,
                    prompt.automatic_block().and_then(|block| block.mark),
                ) {
                    (Some(automatic), Some(mark)) => automatic == mark,
                    _ => true,
                }
            }
            Self::ToolsTakeMarks => {
                model.limits.tools_take_marks
                    || prompt
                        .parts
                        .iter()
                        .filter(|part| part.section == Section::Tools)
                        .all(|part| part.blocks.iter().all(|block| block.mark.is_none()))
            }
        }
    }
}

pub(super) fn broken<'a>(
    prompt: &'a Prompt<'_>,
    model: CacheModel,
) -> impl Iterator<Item = Rule> + 'a {
    model
        .format
        .rules()
        .iter()
        .copied()
        .filter(move |rule| !rule.holds(prompt, model))
}

/// The breakpoints the model's limit leaves room for, or `None` when the prompt is over it.
pub(super) fn remaining_breakpoints(prompt: &Prompt<'_>, model: CacheModel) -> Option<usize> {
    model
        .limits
        .most_marks
        .checked_sub(prompt.breakpoints().count())
}

#[cfg(test)]
mod tests {
    use litellm_llms_types::formats::messages::MessagesRequest;
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::{Rule, broken};
    use crate::prompt_cache::{CacheLimits, MarkFormat, format::CacheModel, prompt::Prompt};

    /// Prompts the Anthropic and Bedrock prompt caching docs accept or refuse, read 2026-12-02.
    #[rstest]
    #[case::four_breakpoints_across_tools_system_and_messages(
        json!({"tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral"}}], "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}]}, {"role": "user", "content": [{"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}]}]}),
        &[],
    )]
    #[case::five_breakpoints(
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "3", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "4", "cache_control": {"type": "ephemeral"}}]}]}),
        &[Rule::WithinBreakpointLimit],
    )]
    #[case::automatic_caching_beside_four_breakpoints(
        json!({"cache_control": {"type": "ephemeral"}, "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "3", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": "a"}]}),
        &[Rule::WithinBreakpointLimit],
    )]
    #[case::an_hour_before_five_minutes(
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}]}]}),
        &[],
    )]
    #[case::a_system_hour_after_a_five_minute_tool(
        json!({"tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral", "ttl": "5m"}}], "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": "1"}]}),
        &[Rule::LongerTtlFirst],
    )]
    #[case::a_message_hour_after_a_five_minute_system_prompt(
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}),
        &[Rule::LongerTtlFirst],
    )]
    #[case::automatic_caching_on_a_block_marked_the_same(
        json!({"cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
        &[],
    )]
    #[case::automatic_caching_on_a_block_marked_for_an_hour(
        json!({"cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}),
        &[Rule::AutomaticMatchesItsBlock],
    )]
    #[case::automatic_caching_walks_back_past_thinking(
        json!({"cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": "1"}, {"role": "assistant", "content": [{"type": "text", "text": "a", "cache_control": {"type": "ephemeral", "ttl": "1h"}}, {"type": "thinking", "thinking": "t", "signature": "s"}]}]}),
        &[Rule::AutomaticMatchesItsBlock],
    )]
    #[case::an_hour_of_automatic_caching_after_five_minutes(
        json!({"cache_control": {"type": "ephemeral", "ttl": "1h"}, "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}]}, {"role": "user", "content": "2"}]}),
        &[Rule::LongerTtlFirst],
    )]
    fn a_prompt_breaks_the_rules_the_docs_refuse_it_over(
        #[case] fields: Value,
        #[case] breaks: &[Rule],
    ) {
        assert_eq!(
            broken(
                &Prompt::try_from(&request(fields)).unwrap(),
                MarkFormat::CacheControl.into()
            )
            .collect::<Vec<_>>(),
            breaks
        );
    }

    /// OpenAI states no order for `prompt_cache_breakpoint` lifetimes, read 2026-12-03.
    #[rstest]
    #[case::cache_control(MarkFormat::CacheControl, &[Rule::LongerTtlFirst])]
    #[case::cache_point(MarkFormat::CachePoint, &[Rule::LongerTtlFirst])]
    #[case::prompt_cache_breakpoint(MarkFormat::PromptCacheBreakpoint, &[])]
    fn a_format_holds_the_rules_its_docs_state(
        #[case] format: MarkFormat,
        #[case] breaks: &[Rule],
    ) {
        let request = request(
            json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}),
        );

        assert_eq!(
            broken(&Prompt::try_from(&request).unwrap(), format.into()).collect::<Vec<_>>(),
            breaks
        );
    }

    /// The Bedrock prompt caching guide's model table, read 2026-12-03: how many checkpoints a
    /// model takes and whether `tools` accepts one.
    #[rstest]
    #[case::within_a_smaller_limit(2, true, &[])]
    #[case::over_a_smaller_limit(1, true, &[Rule::WithinBreakpointLimit])]
    #[case::a_tool_mark_where_tools_take_none(4, false, &[Rule::ToolsTakeMarks])]
    fn a_prompt_breaks_the_limits_its_model_states(
        #[case] most_marks: usize,
        #[case] tools_take_marks: bool,
        #[case] breaks: &[Rule],
    ) {
        let request = request(
            json!({"tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}]}]}),
        );
        let model = CacheModel {
            format: MarkFormat::CacheControl,
            limits: CacheLimits {
                most_marks,
                tools_take_marks,
            },
        };

        assert_eq!(
            broken(&Prompt::try_from(&request).unwrap(), model).collect::<Vec<_>>(),
            breaks
        );
    }

    fn request(fields: Value) -> MessagesRequest {
        let Value::Object(fields) = fields else {
            panic!("case fields are an object")
        };
        serde_json::from_value(Value::Object(
            [
                ("model".to_owned(), json!("m")),
                ("max_tokens".to_owned(), json!(1)),
            ]
            .into_iter()
            .chain(fields)
            .collect(),
        ))
        .unwrap()
    }
}
