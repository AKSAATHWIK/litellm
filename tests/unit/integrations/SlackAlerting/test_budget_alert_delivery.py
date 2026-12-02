import asyncio
import json
from datetime import datetime, timedelta, timezone
import threading
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import httpx
import pytest
import time_machine
from starlette.requests import Request

import litellm
from litellm.caching.caching import DualCache
from litellm.integrations.SlackAlerting.budget_alert_delivery import (
    BudgetAlertDelivery,
    BudgetAlertReceipt,
    InMemoryBudgetAlertReceipts,
    PendingBudgetAlert,
)
from litellm.integrations.SlackAlerting.utils import AlertDelivery
from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy import proxy_server
from litellm.proxy._types import CallInfo, Litellm_EntityType, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_exception_handler import UserAPIKeyAuthExceptionHandler
from litellm.types.integrations.slack_alerting import AlertType, WebhookEvent

_TEAMS_URL: Final = "https://example.webhook.office.com/teams"
_WEBHOOK_URL: Final = "https://alerts.example.com/hook"
_START: Final = "2026-12-01T12:00:00Z"


class _Mailbox:
    def __init__(self) -> None:
        self.delivered: Final[list[str]] = []
        self.refusing = False
        self.wait_for: threading.Event | None = None

    def smtp(self, *args: object, **kwargs: object) -> "_Mailbox":
        return self

    def __enter__(self) -> "_Mailbox":
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def send_message(self, msg: object, from_addr: str, to_addrs: str) -> None:
        if self.refusing:
            raise ConnectionRefusedError("smtp server is down")
        if self.wait_for is not None and not self.wait_for.wait(timeout=2):
            raise TimeoutError("the email was sent before the MS Teams alert")
        if "," in to_addrs:
            raise ValueError(f"one RCPT per address, got {to_addrs!r}")
        self.delivered.append(to_addrs)


class _Receiver:
    def __init__(self) -> None:
        self.received: Final[list[httpx.Request]] = []
        self.teams_posted: Final = threading.Event()

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.received.append(request)
        if str(request.url) == _TEAMS_URL:
            self.teams_posted.set()
        return httpx.Response(200)

    def texts(self, url: str) -> list[str]:
        return [json.loads(request.content)["text"] for request in self.received if str(request.url) == url]

    def teams_cards(self) -> list[str]:
        return [
            json.loads(request.content)["attachments"][0]["content"]["body"][0]["text"]
            for request in self.received
            if str(request.url) == _TEAMS_URL
        ]


def _alerting(
    monkeypatch: pytest.MonkeyPatch,
    alerting: list[str],
    receipts: InMemoryBudgetAlertReceipts | None = None,
) -> tuple[SlackAlerting, _Receiver, _Mailbox]:
    receiver: Final = _Receiver()
    mailbox: Final = _Mailbox()
    monkeypatch.setenv("MS_TEAMS_WEBHOOK_URL", _TEAMS_URL)
    monkeypatch.setenv("SMTP_HOST", "127.0.0.1")
    monkeypatch.setenv("SMTP_SENDER_EMAIL", "alerts@example.com")
    monkeypatch.setenv("SMTP_TLS", "False")
    monkeypatch.setattr("smtplib.SMTP", mailbox.smtp)
    alerts: Final = SlackAlerting(
        alerting=alerting,
        alert_types=[AlertType.budget_alerts],
        internal_usage_cache=DualCache(),
        async_http_handler=AsyncHTTPHandler(transport=httpx.MockTransport(receiver.respond)),
        budget_alert_receipts=receipts or InMemoryBudgetAlertReceipts(),
    )
    alerts.periodic_started = True
    return alerts, receiver, mailbox


def _team_members_with_emails(monkeypatch: pytest.MonkeyPatch, emails: tuple[str, ...]) -> None:
    members: Final = tuple({"user_id": f"u-{index}", "role": "user"} for index in range(len(emails)))
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(
            db=SimpleNamespace(
                litellm_teamtable=SimpleNamespace(
                    find_unique=AsyncMock(return_value=SimpleNamespace(members_with_roles=members))
                ),
                query_raw=AsyncMock(return_value=tuple({"user_email": email} for email in emails)),
            )
        ),
    )


def _team_over_budget() -> CallInfo:
    return CallInfo(
        token="hashed-team-key",
        spend=2,
        max_budget=1,
        team_id="team-1",
        team_alias="research",
        event_group=Litellm_EntityType.TEAM,
    )


def _key_over_budget() -> CallInfo:
    return CallInfo(
        token="hashed-owner-key",
        spend=2,
        max_budget=1,
        user_email="owner@example.com",
        event_group=Litellm_EntityType.KEY,
    )


@pytest.mark.asyncio
async def test_team_budget_alert_emails_each_member_separately_and_posts_to_ms_teams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alerts, receiver, mailbox = _alerting(monkeypatch, ["ms_teams", "email"])
    _team_members_with_emails(monkeypatch, ("a@example.com", "b@example.com"))

    await alerts.budget_alerts(type="team_budget", user_info=_team_over_budget())

    assert sorted(mailbox.delivered) == ["a@example.com", "b@example.com"]
    (card,) = receiver.teams_cards()
    assert "Team Budget: Budget Crossed" in card
    assert "research" in card


@pytest.mark.asyncio
async def test_misconfigured_email_never_blocks_the_ms_teams_alert(monkeypatch: pytest.MonkeyPatch) -> None:
    alerts, receiver, mailbox = _alerting(monkeypatch, ["ms_teams", "email"])
    monkeypatch.delenv("SMTP_SENDER_EMAIL")
    _team_members_with_emails(monkeypatch, ("a@example.com",))

    await alerts.budget_alerts(type="team_budget", user_info=_team_over_budget())

    assert mailbox.delivered == []
    assert len(receiver.teams_cards()) == 1


@pytest.mark.asyncio
async def test_failed_email_is_retried_by_the_retry_pass_without_a_new_request_or_a_second_teams_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alerts, receiver, mailbox = _alerting(monkeypatch, ["ms_teams", "email"])
    mailbox.refusing = True
    with time_machine.travel(_START, tick=False) as clock:
        await alerts.budget_alerts(type="token_budget", user_info=_key_over_budget())
        mailbox.refusing = False

        await alerts.retry_budget_alerts()
        assert mailbox.delivered == []

        clock.shift(120)
        await alerts.retry_budget_alerts()
        await alerts.retry_budget_alerts()

    assert mailbox.delivered == ["owner@example.com"]
    assert len(receiver.teams_cards()) == 1


@pytest.mark.asyncio
async def test_alert_repeats_every_reminder_interval_while_still_over_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    alerts, receiver, mailbox = _alerting(monkeypatch, ["ms_teams", "email"])
    with time_machine.travel(_START, tick=False) as clock:
        await alerts.budget_alerts(type="token_budget", user_info=_key_over_budget())
        clock.shift(23 * 3600)
        await alerts.budget_alerts(type="token_budget", user_info=_key_over_budget())
        assert (len(receiver.teams_cards()), len(mailbox.delivered)) == (1, 1)

        clock.shift(3600)
        await alerts.budget_alerts(type="token_budget", user_info=_key_over_budget())

    assert (len(receiver.teams_cards()), len(mailbox.delivered)) == (2, 2)


@pytest.mark.asyncio
async def test_slow_email_does_not_delay_the_ms_teams_alert(monkeypatch: pytest.MonkeyPatch) -> None:
    alerts, receiver, mailbox = _alerting(monkeypatch, ["email", "ms_teams"])
    mailbox.wait_for = receiver.teams_posted

    await alerts.budget_alerts(type="token_budget", user_info=_key_over_budget())

    assert mailbox.delivered == ["owner@example.com"]
    assert len(receiver.teams_cards()) == 1


@pytest.mark.asyncio
async def test_team_member_lookup_failure_still_alerts_every_other_channel_and_emails_once_the_lookup_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alerts, receiver, mailbox = _alerting(monkeypatch, ["webhook", "ms_teams", "email"])
    monkeypatch.setenv("WEBHOOK_URL", _WEBHOOK_URL)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    with time_machine.travel(_START, tick=False) as clock:
        await alerts.budget_alerts(type="team_budget", user_info=_team_over_budget())
        assert len(receiver.teams_cards()) == 1
        assert [str(request.url) for request in receiver.received].count(_WEBHOOK_URL) == 1
        assert mailbox.delivered == []

        _team_members_with_emails(monkeypatch, ("a@example.com", "b@example.com"))
        clock.shift(120)
        await alerts.retry_budget_alerts()

    assert sorted(mailbox.delivered) == ["a@example.com", "b@example.com"]
    assert len(receiver.teams_cards()) == 1


def _pending(destination: str) -> PendingBudgetAlert:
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


@pytest.mark.asyncio
async def test_a_send_that_outlives_its_deadline_is_recorded_as_failed_and_retried() -> None:
    delivery: Final = BudgetAlertDelivery(
        InMemoryBudgetAlertReceipts(), timedelta(hours=24), send_deadline=timedelta(milliseconds=10)
    )
    now: Final = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    sent: Final[list[str]] = []

    async def accept() -> None:
        sent.append("ms_teams")

    async def resolve(key: str, alert: PendingBudgetAlert) -> AlertDelivery:
        return accept

    with pytest.raises(TimeoutError):
        await delivery.deliver("budget_alert:ms_teams", _pending("ms_teams"), asyncio.Event().wait, now)
    await delivery.retry_due(resolve, now + timedelta(minutes=1))

    assert sent == ["ms_teams"]


@pytest.mark.asyncio
async def test_a_retry_whose_destination_cannot_be_resolved_backs_off_without_stopping_the_others() -> None:
    receipts: Final = InMemoryBudgetAlertReceipts()
    delivery: Final = BudgetAlertDelivery(receipts, timedelta(hours=24))
    now: Final = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    sent: Final[list[str]] = []

    async def refuse() -> bool:
        return False

    async def accept() -> None:
        sent.append("ms_teams")

    async def resolve(key: str, alert: PendingBudgetAlert) -> AlertDelivery:
        if alert.destination == "email:abc":
            raise ConnectionError("database unavailable")
        return accept

    for destination in ("email:abc", "ms_teams"):
        with pytest.raises(RuntimeError):
            await delivery.deliver(f"budget_alert:{destination}", _pending(destination), refuse, now)
    await delivery.retry_due(resolve, now + timedelta(minutes=1))

    assert sent == ["ms_teams"]
    unresolved: Final = await receipts.get("budget_alert:email:abc")
    assert unresolved is not None and unresolved.pending is not None
    assert (unresolved.attempts, unresolved.next_due) == (2, now + timedelta(minutes=3))


class _InterleavingReceipts(InMemoryBudgetAlertReceipts):
    async def get(self, key: str) -> BudgetAlertReceipt | None:
        receipt: Final = await super().get(key)
        await asyncio.sleep(0)
        return receipt


@pytest.mark.asyncio
async def test_pods_sharing_one_receipt_store_send_each_alert_once(monkeypatch: pytest.MonkeyPatch) -> None:
    shared: Final = _InterleavingReceipts()
    first, first_receiver, _ = _alerting(monkeypatch, ["ms_teams"], shared)
    second, second_receiver, _ = _alerting(monkeypatch, ["ms_teams"], shared)

    await asyncio.gather(
        first.budget_alerts(type="team_budget", user_info=_team_over_budget()),
        second.budget_alerts(type="team_budget", user_info=_team_over_budget()),
    )

    assert len(first_receiver.teams_cards()) + len(second_receiver.teams_cards()) == 1


@pytest.mark.asyncio
async def test_alert_already_sent_under_the_previous_release_marker_is_not_sent_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alerts, receiver, _ = _alerting(monkeypatch, ["ms_teams"])
    await alerts.internal_usage_cache.async_set_cache(key="budget_alerts:budget_crossed:team-1", value="SENT")

    await alerts.budget_alerts(type="team_budget", user_info=_team_over_budget())

    assert receiver.teams_cards() == []


@pytest.mark.asyncio
async def test_enabling_a_channel_without_its_config_warns_at_startup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("ALERTING_WEBHOOK_URL", raising=False)
    monkeypatch.setenv("SMTP_SENDER_EMAIL", "alerts@example.com")
    monkeypatch.setenv("MS_TEAMS_WEBHOOK_URL", _TEAMS_URL)

    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        SlackAlerting(internal_usage_cache=DualCache()).update_values(alerting=["email", "ms_teams", "slack"])

    assert "'email' is enabled but SMTP_HOST is not set" in caplog.text
    assert "'slack' is enabled but SLACK_WEBHOOK_URL" in caplog.text
    assert "'ms_teams'" not in caplog.text


@pytest.mark.asyncio
async def test_a_budget_refusal_reaching_auth_alerts_even_when_no_check_alerted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy_logging: Final = proxy_server.ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging.update_values(alerting=["ms_teams"], alert_types=[AlertType.budget_alerts], redis_cache=None)
    receiver: Final = _Receiver()
    proxy_logging.slack_alerting_instance.async_http_handler = AsyncHTTPHandler(
        transport=httpx.MockTransport(receiver.respond)
    )
    monkeypatch.setenv("MS_TEAMS_WEBHOOK_URL", _TEAMS_URL)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    refusal: Final = litellm.BudgetExceededError(
        current_cost=0.0098, max_budget=1e-07, entity_type="Team", entity_id="team-1"
    )
    request: Final = Request({"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})

    with pytest.raises(ProxyException):
        await UserAPIKeyAuthExceptionHandler.handle_authentication_error(
            e=refusal,
            request=request,
            request_data={"model": "gpt-4o-mini"},
            route="/chat/completions",
            parent_otel_span=None,
            api_key="sk-test",
            resolved_identity=UserAPIKeyAuth(token="hashed-team-key", team_id="team-1", team_alias="research"),
        )
    for _ in range(50):
        if receiver.teams_cards():
            break
        await asyncio.sleep(0.01)

    (card,) = receiver.teams_cards()
    assert "Team Budget: Budget Crossed" in card
    assert "research" in card


@pytest.mark.asyncio
async def test_budget_alert_in_slack_digest_mode_is_summarized_once_without_a_nested_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/T0/B0/X0")
    alerts, receiver, _ = _alerting(monkeypatch, ["slack"])
    alerts.update_values(alert_type_config={AlertType.budget_alerts.value: {"digest": True}})

    await alerts.budget_alerts(type="team_budget", user_info=_team_over_budget())

    assert receiver.received == []
    (entry,) = alerts.digest_buckets.values()
    assert entry["first_message"].startswith("Team Budget: Budget Crossed")
