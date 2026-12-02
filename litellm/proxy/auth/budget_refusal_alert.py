"""
Budget alert for a refused request, raised where every auth-time budget refusal ends up.

The read-time budget checks alert on their own, but the atomic budget reservation refuses (often first) without
alerting. Both reach the auth exception handler as a BudgetExceededError naming the refused entity, so alerting here
covers every refusal; alerts from both places share one alert identity and are delivered once.
"""

import asyncio
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import CallInfo, Litellm_EntityType, UserAPIKeyAuth

if TYPE_CHECKING:
    from litellm.proxy.utils import ProxyLogging

_RefusalAlertType: TypeAlias = Literal[
    "token_budget", "team_budget", "user_budget", "organization_budget", "project_budget"
]
_ALERT_TYPES: Final[Mapping[Litellm_EntityType, _RefusalAlertType]] = MappingProxyType(
    {
        Litellm_EntityType.KEY: "token_budget",
        Litellm_EntityType.TEAM: "team_budget",
        Litellm_EntityType.USER: "user_budget",
        Litellm_EntityType.ORGANIZATION: "organization_budget",
        Litellm_EntityType.PROJECT: "project_budget",
    }
)
_in_flight: Final[set[asyncio.Task[object]]] = set()  # mutable-ok: holds alert tasks until done so GC cannot drop them


def alert_budget_refusal(
    error: litellm.BudgetExceededError, identity: UserAPIKeyAuth | None, proxy_logging_obj: "ProxyLogging"
) -> None:
    """Never raises: alerting must not change how the refused request is answered."""
    try:
        _schedule_alert(error, identity, proxy_logging_obj)
    except Exception as e:  # noqa: BLE001  # the refusal is already decided; a broken alert only gets logged
        verbose_proxy_logger.error("Alerting: could not raise the budget alert for a refused request: %r", e)


def _schedule_alert(
    error: litellm.BudgetExceededError, identity: UserAPIKeyAuth | None, proxy_logging_obj: "ProxyLogging"
) -> None:
    entity: Final = next((entity for entity in _ALERT_TYPES if entity.value == (error.entity_type or "").lower()), None)
    if entity is None or error.entity_id is None:
        return
    alert_type: Final = _ALERT_TYPES[entity]
    caller: Final = identity or UserAPIKeyAuth()
    team_id: Final = error.entity_id if entity is Litellm_EntityType.TEAM else caller.team_id
    call_info: Final = CallInfo(
        token=caller.token,
        spend=error.current_cost,
        max_budget=error.max_budget,
        user_id=error.entity_id if entity is Litellm_EntityType.USER else caller.user_id,
        user_email=caller.user_email if entity in (Litellm_EntityType.KEY, Litellm_EntityType.USER) else None,
        team_id=team_id,
        team_alias=caller.team_alias if team_id == caller.team_id else None,
        organization_id=error.entity_id if entity is Litellm_EntityType.ORGANIZATION else caller.org_id,
        key_alias=caller.key_alias,
        event_group=entity,
    )
    task: Final = asyncio.create_task(proxy_logging_obj.budget_alerts(type=alert_type, user_info=call_info))
    _in_flight.add(task)
    task.add_done_callback(_in_flight.discard)
