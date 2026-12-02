"""
Budget alert for a request the atomic budget reservation refuses.

The read-time budget checks alert when they refuse, but the reservation often refuses first and never alerted. It
alerts here only when the counter it refused on is an entity's overall budget, which is what the read-time checks
alert on, so both raise the same alert. A windowed budget's counter carries its window in its id, so it never matches,
and budgets with no alert of their own stay silent.
"""

import asyncio
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import CallInfo, Litellm_EntityType, UserAPIKeyAuth

if TYPE_CHECKING:
    from litellm.proxy.spend_tracking.budget_reservation import BudgetCounter
    from litellm.proxy.utils import ProxyLogging

_RefusalAlertType: TypeAlias = Literal[
    "token_budget", "team_budget", "user_budget", "organization_budget", "project_budget"
]
_ALERTS: Final[Mapping[str, tuple[Litellm_EntityType, _RefusalAlertType]]] = MappingProxyType(
    {
        "Key": (Litellm_EntityType.KEY, "token_budget"),
        "Team": (Litellm_EntityType.TEAM, "team_budget"),
        "User": (Litellm_EntityType.USER, "user_budget"),
        "Organization": (Litellm_EntityType.ORGANIZATION, "organization_budget"),
        "Project": (Litellm_EntityType.PROJECT, "project_budget"),
    }
)
_in_flight: Final[set[asyncio.Task[object]]] = set()  # mutable-ok: holds alert tasks until done so GC cannot drop them


def alert_budget_refusal(
    error: litellm.BudgetExceededError,
    counters: Sequence["BudgetCounter"],
    caller: UserAPIKeyAuth,
    proxy_logging_obj: "ProxyLogging",
) -> None:
    """Never raises: alerting must not change how the refused request is answered."""
    try:
        _schedule_alert(error, counters, caller, proxy_logging_obj)
    except Exception as e:  # noqa: BLE001  # the refusal is already decided; a broken alert only gets logged
        verbose_proxy_logger.error("Alerting: could not raise the budget alert for a refused request: %r", e)


def _refused_overall_budget(
    error: litellm.BudgetExceededError, counters: Sequence["BudgetCounter"]
) -> "BudgetCounter | None":
    return next(
        (
            counter
            for counter in counters
            if counter.entity_type in _ALERTS
            and counter.entity_type.lower() == error.entity_type
            and counter.entity_id == error.entity_id
            and counter.max_budget == error.max_budget
        ),
        None,
    )


def _schedule_alert(
    error: litellm.BudgetExceededError,
    counters: Sequence["BudgetCounter"],
    caller: UserAPIKeyAuth,
    proxy_logging_obj: "ProxyLogging",
) -> None:
    refused: Final = _refused_overall_budget(error, counters)
    if refused is None:
        return
    entity, alert_type = _ALERTS[refused.entity_type]
    team_id: Final = refused.entity_id if entity is Litellm_EntityType.TEAM else caller.team_id
    call_info: Final = CallInfo(
        token=caller.token,
        spend=error.current_cost,
        max_budget=error.max_budget,
        user_id=refused.entity_id if entity is Litellm_EntityType.USER else caller.user_id,
        user_email=caller.user_email if entity in (Litellm_EntityType.KEY, Litellm_EntityType.USER) else None,
        team_id=team_id,
        team_alias=caller.team_alias if team_id == caller.team_id else None,
        organization_id=refused.entity_id if entity is Litellm_EntityType.ORGANIZATION else caller.org_id,
        key_alias=caller.key_alias,
        event_group=entity,
    )
    task: Final = asyncio.create_task(proxy_logging_obj.budget_alerts(type=alert_type, user_info=call_info))
    _in_flight.add(task)
    task.add_done_callback(_in_flight.discard)
