# rules

- This module places the breakpoints LiteLLM adds for a deployment's `cache_control_injection_points`. Each provider rule a placement could break is a `Rule` value, quoted from the docs below, and the planner keeps a candidate only when the prompt with it still holds every rule
- The core (`policy`, `prompt`, `plan`, `rules`, `format`) knows no request format. Each request format gets one module, like `messages.rs`, that reads its request into a `Prompt`, aims the `Policy` at it and writes the placements back
- A `Policy` keeps targets as the config wrote them. The request format resolves them, since an index counts that format's own messages and `role: system` means the system prompt on Messages but every system message on Chat Completions
- The provider serving the call picks the `MarkFormat`, which carries the `Rule`s its docs state. What a model allows, such as how many breakpoints it takes and whether its tools take one, is `CacheLimits` read from its cost map entry, never from its name. Messages requests carry `cache_control` whichever provider serves them. A provider that only caches automatically takes no planner call
- Rule and placement cases are inline `rstest` cases that name the date the docs were read
- A caller's breakpoint is never moved or removed, and a prompt with a part that does not parse is sent as written, since its breakpoints there are unknown

# references

- https://developers.openai.com/api/docs/guides/prompt-caching
- https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
- https://platform.claude.com/docs/en/build-with-claude/prompt-caching
