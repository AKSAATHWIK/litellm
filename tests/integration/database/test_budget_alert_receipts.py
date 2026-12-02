import asyncio
import os
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
import pytest_asyncio

from litellm.integrations.SlackAlerting.utils import AlertDelivery
from litellm.integrations.SlackAlerting.budget_alert_delivery import (
    RECEIPT_PREFIX,
    BudgetAlertDelivery,
    ConfigBudgetAlertReceipts,
    PendingBudgetAlert,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.repositories.config_repository import ConfigRepository
from litellm.types.integrations.slack_alerting import Litellm_EntityType, WebhookEvent
from tests.integration._support.database import write_rows

_NOW: Final = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
_REMINDER: Final = timedelta(hours=24)


def _alert(destination: str) -> PendingBudgetAlert:
    return PendingBudgetAlert(
        destination=destination,
        message="Team Budget: Budget Crossed",
        event=WebhookEvent(
            event="budget_crossed",
            event_message="Team Budget: Budget Crossed",
            spend=2,
            max_budget=1,
            team_id="team-1",
            event_group=Litellm_EntityType.TEAM,
        ),
    )


@pytest_asyncio.fixture(loop_scope="function")
async def receipts() -> AsyncIterator[tuple[PrismaClient, str]]:
    client: Final = PrismaClient(os.environ["DATABASE_URL"], ProxyLogging(UserApiKeyCache()))
    await client.connect()
    key_prefix: Final = f"{RECEIPT_PREFIX}team_budget:budget_crossed:it-{uuid.uuid4().hex[:12]}:"
    try:
        yield client, key_prefix
    finally:
        try:
            write_rows('DELETE FROM "LiteLLM_Config" WHERE param_name LIKE %s', (f"{key_prefix}%",))
        finally:
            await client.disconnect()


@pytest.mark.asyncio
async def test_concurrent_pods_claiming_one_receipt_send_it_once(receipts: tuple[PrismaClient, str]) -> None:
    client, key_prefix = receipts
    sent: Final[list[int]] = []

    async def send(pod: int) -> bool:
        sent.append(pod)
        return True

    pods: Final = tuple(
        BudgetAlertDelivery(ConfigBudgetAlertReceipts(ConfigRepository(client, use_writer=True)), _REMINDER)
        for _ in range(8)
    )
    await asyncio.gather(
        *(
            pod.deliver(key_prefix + "ms_teams", _alert("ms_teams"), lambda index=index: send(index), _NOW)
            for index, pod in enumerate(pods)
        )
    )

    assert len(sent) == 1


@pytest.mark.asyncio
async def test_failed_delivery_is_retried_after_backoff_and_then_reminds_only_after_the_interval(
    receipts: tuple[PrismaClient, str],
) -> None:
    client, key_prefix = receipts
    delivery: Final = BudgetAlertDelivery(
        ConfigBudgetAlertReceipts(ConfigRepository(client, use_writer=True)), _REMINDER
    )
    key: Final = key_prefix + "email:abc"
    attempts: Final[list[datetime]] = []

    async def refuse() -> bool:
        attempts.append(_NOW)
        return False

    async def accept() -> bool:
        attempts.append(_NOW)
        return True

    async def resolve(key: str, alert: PendingBudgetAlert) -> AlertDelivery | None:
        return accept

    with pytest.raises(RuntimeError):
        await delivery.deliver(key, _alert("email:abc"), refuse, _NOW)
    pending_keys: Final = {pending_key for pending_key, _ in await delivery.receipts.pending()}
    assert key in pending_keys

    await delivery.retry_due(resolve, _NOW + timedelta(seconds=30))
    assert len(attempts) == 1

    await delivery.retry_due(resolve, _NOW + timedelta(minutes=2))
    assert len(attempts) == 2
    assert key not in {pending_key for pending_key, _ in await delivery.receipts.pending()}

    await delivery.deliver(key, _alert("email:abc"), accept, _NOW + timedelta(hours=23))
    assert len(attempts) == 2
    await delivery.deliver(key, _alert("email:abc"), accept, _NOW + timedelta(hours=25))
    assert len(attempts) == 3
