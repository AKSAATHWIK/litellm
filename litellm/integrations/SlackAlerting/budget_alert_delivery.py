"""
Durable, per-destination delivery of budget alerts.

Every (alert, destination) pair owns a receipt row in LiteLLM_Config, claimed with a revision compare-and-swap plus a
short lease so exactly one pod sends it. A delivered receipt is due again after the reminder interval, which is how an
alert repeats while the budget stays exceeded. A failed receipt keeps the alert so the retry job can resend it with
backoff, independently of new requests.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timedelta
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict

from litellm._logging import verbose_proxy_logger
from litellm.repositories.config_repository import ConfigRepository
from litellm.types.integrations.slack_alerting import WebhookEvent

from .utils import AlertDelivery

RECEIPT_PREFIX: Final = "budget_alert:"
_LEASE: Final = timedelta(minutes=2)
_SEND_DEADLINE: Final = timedelta(minutes=1)
_MAX_ATTEMPTS: Final = 10
_MAX_BACKOFF: Final = timedelta(hours=1)


class PendingBudgetAlert(BaseModel):
    model_config = ConfigDict(frozen=True)

    destination: str
    message: str
    event: WebhookEvent


class BudgetAlertReceipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    revision: int
    lease_until: datetime
    next_due: datetime
    attempts: int = 0
    pending: PendingBudgetAlert | None = None


class BudgetAlertReceipts(Protocol):
    async def get(self, key: str) -> BudgetAlertReceipt | None: ...

    async def put_if_revision(self, key: str, receipt: BudgetAlertReceipt, revision: int) -> bool: ...

    async def pending(self) -> Sequence[tuple[str, BudgetAlertReceipt]]: ...

    async def prune(self, before: datetime) -> None: ...


class ConfigBudgetAlertReceipts:
    def __init__(self, config: ConfigRepository) -> None:
        self.config: Final = config

    async def get(self, key: str) -> BudgetAlertReceipt | None:
        row: Final = await self.config.get_param(key)
        return None if row is None else BudgetAlertReceipt.model_validate(row.param_value)

    async def put_if_revision(self, key: str, receipt: BudgetAlertReceipt, revision: int) -> bool:
        return await self.config.set_param_if_revision(key, receipt.model_dump(mode="json"), revision)

    async def pending(self) -> Sequence[tuple[str, BudgetAlertReceipt]]:
        return tuple(
            (row.param_name, receipt)
            for row in await self.config.params_with_prefix(RECEIPT_PREFIX)
            if (receipt := BudgetAlertReceipt.model_validate(row.param_value)).pending is not None
        )

    async def prune(self, before: datetime) -> None:
        await self.config.delete_params_older_than(RECEIPT_PREFIX, before)


class InMemoryBudgetAlertReceipts:
    """Receipts for a proxy running without a database: same semantics, scoped to this process."""

    def __init__(self) -> None:
        self.receipts: Final[dict[str, BudgetAlertReceipt]] = {}  # mutable-ok: the store itself

    async def get(self, key: str) -> BudgetAlertReceipt | None:
        return self.receipts.get(key)

    async def put_if_revision(self, key: str, receipt: BudgetAlertReceipt, revision: int) -> bool:
        current: Final = self.receipts.get(key)
        if (current.revision if current is not None else 0) != revision:
            return False
        self.receipts[key] = receipt
        return True

    async def pending(self) -> Sequence[tuple[str, BudgetAlertReceipt]]:
        return tuple((key, receipt) for key, receipt in self.receipts.items() if receipt.pending is not None)

    async def prune(self, before: datetime) -> None:
        for key in tuple(key for key, receipt in self.receipts.items() if receipt.next_due < before):
            del self.receipts[key]


def _after_failure(claim: BudgetAlertReceipt, now: datetime, reminder: timedelta) -> BudgetAlertReceipt:
    attempts: Final = claim.attempts + 1
    if attempts >= _MAX_ATTEMPTS:
        verbose_proxy_logger.error(
            "Alerting: giving up on a budget alert to %s after %d attempts until the next reminder",
            claim.pending.destination if claim.pending is not None else "unknown",
            attempts,
        )
        return claim.model_copy(
            update={"revision": claim.revision + 1, "lease_until": now, "next_due": now + reminder, "pending": None}
        )
    return claim.model_copy(
        update={
            "revision": claim.revision + 1,
            "lease_until": now,
            "next_due": now + min(timedelta(minutes=2 ** (attempts - 1)), _MAX_BACKOFF),
            "attempts": attempts,
        }
    )


class BudgetAlertDelivery:
    def __init__(
        self, receipts: BudgetAlertReceipts, reminder: timedelta, send_deadline: timedelta = _SEND_DEADLINE
    ) -> None:
        self.receipts: Final = receipts
        self.reminder: Final = reminder
        self.send_deadline: Final = send_deadline

    async def deliver(self, key: str, alert: PendingBudgetAlert, send: AlertDelivery, now: datetime) -> None:
        """
        Send unless this destination already got the alert within the reminder interval, is backing off after a
        failure, or another pod holds the lease. The send must finish well within the lease, so a slow destination
        is not claimed and resent by another pod. Raises when the send fails, after recording it for retry.
        """
        previous: Final = await self.receipts.get(key)
        if previous is not None and (previous.next_due > now or previous.lease_until > now):
            return
        revision: Final = previous.revision if previous is not None else 0
        claim: Final = BudgetAlertReceipt(
            revision=revision + 1,
            lease_until=now + _LEASE,
            next_due=now,
            attempts=previous.attempts if previous is not None else 0,
            pending=alert,
        )
        if not await self.receipts.put_if_revision(key, claim, revision):
            return
        try:
            delivered: Final = await asyncio.wait_for(send(), self.send_deadline.total_seconds()) is not False
        except Exception:
            await self.receipts.put_if_revision(key, _after_failure(claim, now, self.reminder), claim.revision)
            raise
        if not delivered:
            await self.receipts.put_if_revision(key, _after_failure(claim, now, self.reminder), claim.revision)
            raise RuntimeError(f"{alert.destination} budget alert was not delivered")
        await self.receipts.put_if_revision(
            key,
            claim.model_copy(
                update={
                    "revision": claim.revision + 1,
                    "lease_until": now,
                    "next_due": now + self.reminder,
                    "attempts": 0,
                    "pending": None,
                }
            ),
            claim.revision,
        )

    async def retry_due(
        self, resolve: Callable[[str, PendingBudgetAlert], Awaitable[AlertDelivery | None]], now: datetime
    ) -> None:
        """
        Resend, concurrently, every failed alert whose backoff has elapsed; drop those whose destination is no longer
        configured. A failure to resolve a destination counts as a failed attempt of that alert alone.
        """
        await asyncio.gather(
            *(
                self._retry(key, receipt, receipt.pending, resolve, now)
                for key, receipt in await self.receipts.pending()
                if receipt.pending is not None and receipt.next_due <= now and receipt.lease_until <= now
            )
        )

    async def _retry(
        self,
        key: str,
        receipt: BudgetAlertReceipt,
        alert: PendingBudgetAlert,
        resolve: Callable[[str, PendingBudgetAlert], Awaitable[AlertDelivery | None]],
        now: datetime,
    ) -> None:
        try:
            send = await resolve(key, alert)
        except Exception as e:  # noqa: BLE001  # one unresolvable destination must not stop the other retries
            verbose_proxy_logger.error(
                "Alerting: could not resolve the %s budget alert retry: %r", alert.destination, e
            )
            await self.receipts.put_if_revision(key, _after_failure(receipt, now, self.reminder), receipt.revision)
            return
        if send is None:
            await self.receipts.put_if_revision(
                key,
                receipt.model_copy(
                    update={"revision": receipt.revision + 1, "next_due": now + self.reminder, "pending": None}
                ),
                receipt.revision,
            )
            return
        try:
            await self.deliver(key, alert, send, now)
        except Exception as e:  # noqa: BLE001  # one failing destination must not stop the other retries
            verbose_proxy_logger.error("Alerting: %s budget alert retry failed: %r", alert.destination, e)

    async def prune(self, before: datetime) -> None:
        await self.receipts.prune(before)
