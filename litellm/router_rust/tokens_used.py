"""The tokens an answer used, as the usage document the pricing core prices it by, for router-core to count."""

from typing import Final, TypeAlias

from typing_extensions import ReadOnly, TypedDict

from litellm.cost_calculator import as_chat_usage, reply_usage
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.llm_cost_calc.utils import BilledUsage, billed_usage
from litellm.types.utils import Usage


class Billed(TypedDict):
    billed: ReadOnly[BilledUsage]


class TotalOnly(TypedDict):
    """A usage that reported its ``total_tokens`` alone, with no prompt or completion tokens."""

    total: ReadOnly[int]


TokensUsed: TypeAlias = Billed | TotalOnly
"""router-core's ``TokensUsed``."""

_NO_TOKENS: Final = billed_usage(Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0))
NO_USAGE: Final[TokensUsed] = Billed(billed=_NO_TOKENS)


def reply_tokens(reply: object) -> TokensUsed:
    """The tokens ``reply`` used, ``NO_USAGE`` when it reports none."""
    return tokens_used(reply_usage(reply))


def usage_tokens(usage: object) -> TokensUsed:
    """The tokens ``usage``, as any API surface reports it, used; ``NO_USAGE`` when it reports none."""
    return tokens_used(as_chat_usage(usage))


def logged_usage(standard_logging_object: object) -> Usage | None:
    """The usage a ``StandardLoggingPayload`` logged: its ``usage_object``, else its own token counts."""
    logged: Final = as_str_mapping(standard_logging_object)
    if logged is None:
        return None
    metadata: Final = as_str_mapping(logged.get("metadata")) or {}
    return as_chat_usage(metadata.get("usage_object")) or as_chat_usage(
        {key: logged[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens") if key in logged}
    )


def tokens_used(*usages: Usage | None) -> TokensUsed:
    """The first of ``usages`` that used any tokens, ``NO_USAGE`` when none did."""
    found: Final = (_tokens(usage) for usage in usages if usage is not None)
    return next((tokens for tokens in found if tokens != NO_USAGE), NO_USAGE)


def _tokens(usage: Usage) -> TokensUsed:
    document: Final = billed_usage(usage)
    if document == _NO_TOKENS and usage.total_tokens > 0:
        return TotalOnly(total=usage.total_tokens)
    return Billed(billed=document)
