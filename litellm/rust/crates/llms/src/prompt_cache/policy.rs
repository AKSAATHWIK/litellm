//! A deployment's cache injection points as the marks it asks for and where it aims them. Where
//! a target lands is up to each request format, since an index counts that format's messages.

use litellm_llms_types::{
    formats::messages::{CacheControl, CacheTtl},
    recognized::Recognized,
};
use litellm_router_types::{CacheControlInjectionPoint, CacheControlInjectionPoints};

const EPHEMERAL: &str = "ephemeral";

/// A cache control's lifetime: its `ttl`, five minutes when it names none, and `None` for a ttl
/// no provider takes.
pub(super) fn lifetime(control: &CacheControl) -> Option<CacheTtl> {
    match &control.ttl {
        None => Some(CacheTtl::FiveMinutes),
        Some(Recognized::Known(ttl)) => Some(*ttl),
        Some(Recognized::Unrecognized(_)) => None,
    }
}

/// A breakpoint a deployment asks for. The rules read its `ttl`; a `cache_control` writer sends
/// `control` as written, and a writer of another mark renders the `ttl` its own way.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Mark {
    pub(super) ttl: CacheTtl,
    pub(super) control: CacheControl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RefusedControl;

impl TryFrom<Option<&CacheControl>> for Mark {
    type Error = RefusedControl;

    /// `point.get("control") or {"type": "ephemeral"}`, when that is a control a provider takes.
    fn try_from(control: Option<&CacheControl>) -> Result<Self, RefusedControl> {
        let Some(control) = control.filter(|control| **control != CacheControl::default()) else {
            return Ok(Self {
                ttl: CacheTtl::FiveMinutes,
                control: CacheControl {
                    cache_type: Some(Recognized::Known(EPHEMERAL.to_owned())),
                    ..CacheControl::default()
                },
            });
        };
        let ephemeral = control
            .cache_type
            .as_ref()
            .and_then(Recognized::as_known)
            .is_some_and(|cache_type| cache_type == EPHEMERAL);
        match (ephemeral, lifetime(control)) {
            (true, Some(ttl)) => Ok(Self {
                ttl,
                control: control.clone(),
            }),
            _ => Err(RefusedControl),
        }
    }
}

/// Where an entry aims its mark, as the config wrote it.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Target {
    /// A message by `index`, counted from the end when negative, or the messages of `role`.
    Message {
        role: Option<String>,
        index: Option<i64>,
    },
    /// The tools, as one cached prefix.
    Tools,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Entry {
    pub(super) target: Target,
    pub(super) mark: Mark,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EntryError {
    NoTarget,
    RefusedControl,
}

impl From<RefusedControl> for EntryError {
    fn from(RefusedControl: RefusedControl) -> Self {
        Self::RefusedControl
    }
}

impl TryFrom<&CacheControlInjectionPoint> for Entry {
    type Error = EntryError;

    fn try_from(point: &CacheControlInjectionPoint) -> Result<Self, EntryError> {
        match point {
            CacheControlInjectionPoint::ToolConfig { control } => Ok(Self {
                target: Target::Tools,
                mark: Mark::try_from(control.as_ref())?,
            }),
            CacheControlInjectionPoint::Message {
                role: None,
                index: None,
                ..
            } => Err(EntryError::NoTarget),
            CacheControlInjectionPoint::Message {
                role,
                index,
                control,
            } => Ok(Self {
                target: Target::Message {
                    role: role.clone(),
                    index: *index,
                },
                mark: Mark::try_from(control.as_ref())?,
            }),
        }
    }
}

/// A deployment's `cache_control_injection_points` in the order the config lists them. An entry
/// with no target, or one only a control providers refuse could send, is left out.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Policy {
    pub(super) entries: Vec<Entry>,
}

impl From<&CacheControlInjectionPoints> for Policy {
    fn from(points: &CacheControlInjectionPoints) -> Self {
        Self {
            entries: points
                .0
                .iter()
                .filter_map(|point| Entry::try_from(point).ok())
                .collect(),
        }
    }
}

impl Policy {
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::Policy;

    fn read(written: Value) -> Policy {
        Policy::from(&serde_json::from_value(written).unwrap())
    }

    #[rstest]
    #[case::an_empty_control_is_the_default(
        json!([{"location": "message", "role": "system", "control": {}}]),
        json!([{"location": "message", "role": "system"}]),
    )]
    #[case::a_tool_config_control_is_read_alike(
        json!([{"location": "tool_config", "control": {}}]),
        json!([{"location": "tool_config"}]),
    )]
    fn a_policy_reads_as_python_reads_the_points(#[case] written: Value, #[case] same_as: Value) {
        assert_eq!(read(written), read(same_as));
    }

    #[rstest]
    #[case::no_target(json!([{"location": "message"}]))]
    #[case::a_ttl_providers_refuse(json!([{"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "2h"}}]))]
    #[case::a_type_providers_refuse(json!([{"location": "message", "role": "system", "control": {"type": "persistent"}}]))]
    #[case::a_tool_config_with_a_type_providers_refuse(json!([{"location": "tool_config", "control": {"type": "persistent"}}]))]
    fn entries_providers_would_refuse_are_left_out(#[case] written: Value) {
        assert_eq!(read(written), Policy::default());
    }
}
