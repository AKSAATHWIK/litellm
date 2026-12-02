//! Selects cache breakpoints that keep the provider's prompt rules valid.

use super::{
    format::CacheModel,
    policy::Mark,
    prompt::{Prompt, Section},
    rules::{broken, remaining_breakpoints},
};

/// A breakpoint the plan keeps: the block of a section it goes on and the mark it writes.
#[derive(Debug, PartialEq)]
pub(super) struct Placement<'p> {
    pub(super) section: Section,
    pub(super) block: usize,
    pub(super) mark: &'p Mark,
}

/// Each candidate, in the order the request format prefers them, is kept when the prompt with it
/// still holds every rule of `model`, so a prompt that already breaks one is sent as written.
pub(super) fn plan<'p>(
    candidates: impl IntoIterator<Item = (Section, &'p Mark)>,
    mut prompt: Prompt<'_>,
    model: CacheModel,
) -> Vec<Placement<'p>> {
    let Some(mut remaining) = remaining_breakpoints(&prompt, model).filter(|room| *room > 0) else {
        return Vec::new();
    };
    let mut candidates = candidates.into_iter();
    let mut placements = Vec::new();
    while remaining > 0 {
        let Some((section, mark)) = candidates.next() else {
            break;
        };
        if let Some((next, block)) = prompt.with_breakpoint(section, mark.ttl)
            && broken(&next, model).next().is_none()
        {
            placements.push(Placement {
                section,
                block,
                mark,
            });
            prompt = next;
            remaining -= 1;
        }
    }
    placements
}
