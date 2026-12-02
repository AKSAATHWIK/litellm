"""
Utils used for slack alerting
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Final, cast

import litellm
from litellm._internal_context import service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.secret_managers.main import get_secret
from litellm.types.integrations.slack_alerting import AlertType

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _Logging
    from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager

    Logging = _Logging
else:
    Logging = Any


AlertDelivery = Callable[[], Awaitable[object]]


async def _attempt(channel: str, deliver: AlertDelivery) -> None:
    try:
        await deliver()
    except Exception as e:  # noqa: BLE001  # one channel failing must not stop the others; the failure is logged
        verbose_proxy_logger.error("Alerting: %s delivery failed: %r", channel, e, exc_info=e)


async def deliver_independently(*deliveries: tuple[str, AlertDelivery | None]) -> None:
    """
    Run the enabled (non-None) alert deliveries concurrently, so one channel failing never stops the others.
    Each failure is logged with its channel name instead of propagating.
    """
    attempts: Final = tuple(_attempt(channel, deliver) for channel, deliver in deliveries if deliver is not None)
    if len(attempts) == 1:
        await attempts[0]
    else:
        await asyncio.gather(*attempts)


_SEND_LOCK_TTL_SECONDS: Final = 120
_SENT_MARKER_TARGET: Final = "alert_sent_marker"


async def already_sent(cache: DualCache, key: str) -> bool:
    with service_target(_SENT_MARKER_TARGET):
        return await cache.async_get_cache(key=key) is not None


async def _another_pod_is_sending(pod_lock_manager: "PodLockManager", key: str) -> bool:
    """
    Takes the send lock, and is True only when another pod really holds it. A lock that could not be taken because
    redis failed is not a held lock: the alert is then sent without cross-pod dedup instead of being dropped.
    """
    if (
        await pod_lock_manager.acquire_lock(cronjob_id=key, ttl=_SEND_LOCK_TTL_SECONDS, allow_reentrant=False)
        is not False
        or pod_lock_manager.redis_cache is None
    ):
        return False
    try:
        with service_target(_SENT_MARKER_TARGET):
            holder: Final = await pod_lock_manager.redis_cache.async_get_cache(
                pod_lock_manager.get_redis_lock_key(key), raise_on_error=True
            )
    except Exception as e:  # noqa: BLE001  # an unreachable redis must not drop the alert; a duplicate is the lesser harm
        verbose_proxy_logger.error("Alerting: could not check the send lock for %s, sending anyway: %r", key, e)
        return False
    return holder is not None


async def deliver_once(
    cache: DualCache,
    pod_lock_manager: "PodLockManager | None",
    sending: set[str],  # mutable-ok: the keys this process is sending right now, shared by its deliveries
    key: str,
    send: AlertDelivery,
    remind_after_seconds: float,
) -> None:
    """
    Send unless `key` was already delivered within `remind_after_seconds` or is being sent right now, by this
    process or (through the redis backed lock) by another pod. The sent marker is written only after the send
    succeeds, so a failed send is retried by the next delivery.
    """
    if key in sending or await already_sent(cache, key):
        return
    sending.add(key)
    try:
        if pod_lock_manager is not None and await _another_pod_is_sending(pod_lock_manager, key):
            return
        try:
            if await already_sent(cache, key):
                return
            if await send() is False:
                raise RuntimeError(f"{key} was not delivered")
            with service_target(_SENT_MARKER_TARGET):
                await cache.async_set_cache(key=key, value="SENT", ttl=remind_after_seconds)
        finally:
            if pod_lock_manager is not None:
                await pod_lock_manager.release_lock(cronjob_id=key)
    finally:
        sending.discard(key)


def process_slack_alerting_variables(
    alert_to_webhook_url: dict[AlertType, list[str] | str] | None,
) -> dict[AlertType, list[str] | str] | None:
    """
    process alert_to_webhook_url
    - check if any urls are set as os.environ/SLACK_WEBHOOK_URL_1 read env var and set the correct value
    """
    if alert_to_webhook_url is None:
        return None

    for alert_type, webhook_urls in alert_to_webhook_url.items():
        if isinstance(webhook_urls, list):
            _webhook_values: list[str] = []
            for webhook_url in webhook_urls:
                if "os.environ/" in webhook_url:
                    _env_value = get_secret(secret_name=webhook_url)
                    if not isinstance(_env_value, str):
                        raise ValueError(f"Invalid webhook url value for: {webhook_url}. Got type={type(_env_value)}")
                    _webhook_values.append(_env_value)
                else:
                    _webhook_values.append(webhook_url)

            alert_to_webhook_url[alert_type] = _webhook_values
        else:
            _webhook_value_str: str = webhook_urls
            if "os.environ/" in webhook_urls:
                _env_value = get_secret(secret_name=webhook_urls)
                if not isinstance(_env_value, str):
                    raise ValueError(f"Invalid webhook url value for: {webhook_urls}. Got type={type(_env_value)}")
                _webhook_value_str = _env_value
            else:
                _webhook_value_str = webhook_urls

            alert_to_webhook_url[alert_type] = _webhook_value_str

    return alert_to_webhook_url


async def add_langfuse_trace_id_to_alert(
    request_data: dict[str, object] | None = None,
) -> str | None:
    """
    Returns langfuse trace url

    - check:
    -> existing_trace_id
    -> trace_id
    -> litellm_call_id
    """
    from litellm.integrations.langfuse.langfuse import LangFuseLogger, resolve_langfuse_host

    callbacks: Final[list[CustomLogger | Callable[..., object] | str]] = (
        litellm.logging_callback_manager.get_all_callbacks()
    )
    if not any(callback == "langfuse" or isinstance(callback, LangFuseLogger) for callback in callbacks):
        return None

    if request_data is None or request_data.get("litellm_logging_obj", None) is None:
        return None

    litellm_logging_obj: Final = cast(  # cast-ok: logging object crosses the dynamic callback payload boundary
        Logging, request_data["litellm_logging_obj"]
    )
    instance_host: Final = next(
        (callback.langfuse_host for callback in callbacks if isinstance(callback, LangFuseLogger)), None
    )
    host: Final = resolve_langfuse_host(
        litellm_logging_obj.standard_callback_dynamic_params.get("langfuse_host") or instance_host
    )
    for _ in range(3):
        if (trace_id := litellm_logging_obj.get_trace_id(service_name="langfuse")) is not None:
            return f"{host}/trace/{trace_id}"
        await asyncio.sleep(3)  # wait 3s before retrying for trace id

    return None


_add_langfuse_trace_id_to_alert = add_langfuse_trace_id_to_alert
