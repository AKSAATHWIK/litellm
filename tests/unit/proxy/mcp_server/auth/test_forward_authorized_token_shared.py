"""Unit tests for shared /mcp audience filtering in forward_authorized_token."""

from __future__ import annotations

import base64
import inspect
import json
from typing import Final
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager, global_mcp_server_manager
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth


def _fake_jwt(payload: dict[str, object]) -> str:
    header: Final = base64.urlsafe_b64encode(json.dumps({"alg": "RS256", "typ": "JWT"}).encode()).rstrip(b"=").decode()
    body: Final = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    return f"{header}.{body}.signature"


def _make_request(
    *,
    path: str = "/mcp",
    headers: dict[str, str] | None = None,
    body: bytes = b"{}",
) -> Request:
    raw_headers: Final = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
    chunks: Final = iter([{"type": "http.request", "body": body, "more_body": False}])

    async def _receive() -> dict[str, object]:
        return next(chunks, {"type": "http.request", "body": b"", "more_body": False})

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": raw_headers,
            "client": ("127.0.0.1", 12345),
        },
        receive=_receive,
    )


def _make_server(
    *,
    server_id: str,
    alias: str,
    forward_authorized_token: bool = True,
    accepted_audiences: list[str] | None = None,
    available_on_public_internet: bool = False,
) -> MCPServer:
    return MCPServer(
        server_id=server_id,
        name=alias,
        alias=alias,
        url=f"https://{alias}.internal/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
        forward_authorized_token=forward_authorized_token,
        accepted_audiences=accepted_audiences,
        required_scopes=None,
        scopes_jwt_field="scp",
        available_on_public_internet=available_on_public_internet,
    )


def test_shared_mcp_selects_only_servers_matching_token_audience() -> None:
    billing: Final = _make_server(
        server_id="srv-billing",
        alias="billing",
        accepted_audiences=["api://att-billing-mcp"],
    )
    erp: Final = _make_server(
        server_id="srv-erp",
        alias="erp",
        accepted_audiences=["api://att-erp-mcp"],
    )
    disabled: Final = _make_server(
        server_id="srv-disabled",
        alias="disabled",
        forward_authorized_token=False,
        accepted_audiences=["api://att-billing-mcp"],
    )
    token: Final = _fake_jwt({"aud": "api://att-billing-mcp", "sub": "agent-1"})

    prev_registry: Final = dict(global_mcp_server_manager.registry)
    global_mcp_server_manager.registry = {
        billing.server_id: billing,
        erp.server_id: erp,
        disabled.server_id: disabled,
    }
    try:
        targets: Final = MCPRequestHandler._forward_authorized_token_targets(
            path="/mcp",
            mcp_servers=None,
            client_ip=None,
            authorization_value=f"Bearer {token}",
        )
    finally:
        global_mcp_server_manager.registry = prev_registry

    assert [s.server_id for s in targets] == ["srv-billing"]


def test_shared_mcp_returns_empty_for_virtual_key_or_unmatched_audience() -> None:
    billing: Final = _make_server(
        server_id="srv-billing",
        alias="billing",
        accepted_audiences=["api://att-billing-mcp"],
    )
    other_token: Final = _fake_jwt({"aud": "api://unrelated-api", "sub": "agent-1"})

    prev_registry: Final = dict(global_mcp_server_manager.registry)
    global_mcp_server_manager.registry = {billing.server_id: billing}
    try:
        assert (
            MCPRequestHandler._forward_authorized_token_targets(
                path="/mcp",
                mcp_servers=None,
                client_ip=None,
                authorization_value="Bearer sk-test-fake-key",
            )
            == ()
        )
        assert (
            MCPRequestHandler._forward_authorized_token_targets(
                path="/mcp",
                mcp_servers=None,
                client_ip=None,
                authorization_value=f"Bearer {other_token}",
            )
            == ()
        )
    finally:
        global_mcp_server_manager.registry = prev_registry


_LLM_AUDIENCE_JWT: Final = _fake_jwt({"aud": "api://litellm-llm", "sub": "agent-1", "roles": []})
_TWO_HEADER: Final = {"x-litellm-api-key": "Bearer sk-litellm-1234", "Authorization": "Bearer upstream-oauth-token"}


async def _admit(surface: str, path: str, headers: dict[str, str]) -> UserAPIKeyAuth:
    if surface == "forward-admitted":
        return UserAPIKeyAuth(user_id="agent-1", user_role="proxy_admin").model_copy(
            update={"mcp_forwards_caller_authorization": True, "mcp_authorized_forward_server_ids": ("srv-billing",)}
        )
    if surface == "mcp":
        auth, *_ = await MCPRequestHandler.process_mcp_request(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
                "client": ("127.0.0.1", 12345),
            }
        )
        return auth
    from litellm.proxy.mcp_server.rest_endpoints import router

    route: Final = next(r for r in router.routes if getattr(r, "path", "").endswith(path))
    dependency: Final = next(d for d in route.dependant.dependencies if d.name == "user_api_key_dict").call
    bearer: Final = headers.get("x-litellm-api-key") or headers.get("Authorization", "")
    kwargs: Final[dict[str, object]] = {
        name: None for name in inspect.signature(dependency).parameters if name not in ("request", "api_key")
    }
    body: Final = b'{"server_id": "srv-billing", "name": "billing-get_invoice"}' if path == "/tools/call" else b"{}"
    return await dependency(
        request=_make_request(path=f"/mcp-rest{path}", headers=headers, body=body), api_key=bearer, **kwargs
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("surface", "path", "headers", "expected"),
    [
        ("forward-admitted", "/mcp", {}, ["srv-billing"]),
        ("mcp", "/mcp", {"Authorization": f"Bearer {_LLM_AUDIENCE_JWT}"}, ["srv-dlg"]),
        ("mcp", "/mcp/billing,dlg", {"Authorization": f"Bearer {_LLM_AUDIENCE_JWT}"}, ["srv-dlg"]),
        (
            "mcp",
            "/mcp",
            {"Authorization": f"Bearer {_LLM_AUDIENCE_JWT}", "x-mcp-servers": "billing,dlg"},
            ["srv-dlg"],
        ),
        ("mcp", "/mcp", {"Authorization": "Bearer sk-virtual-key"}, ["srv-dlg"]),
        ("mcp", "/mcp", _TWO_HEADER, ["srv-billing", "srv-crm", "srv-dlg"]),
        ("rest", "/tools/list", {"Authorization": f"Bearer {_LLM_AUDIENCE_JWT}"}, ["srv-dlg"]),
        ("rest", "/tools/list", {"Authorization": "Bearer sk-ui-session"}, ["srv-dlg"]),
        ("rest", "/tools/list", _TWO_HEADER, ["srv-billing", "srv-crm", "srv-dlg"]),
        ("rest", "/tools/call", {"Authorization": "Bearer sk-virtual-key"}, ["srv-dlg"]),
        ("mcp", "/mcp/crm", {"Authorization": "Bearer llm_session_abc"}, ["srv-crm", "srv-dlg"]),
    ],
)
async def test_get_allowed_mcp_servers_filters_to_authorized_forward_server_ids(
    surface: str, path: str, headers: dict[str, str], expected: list[str]
) -> None:
    from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
    from litellm.proxy.mcp_server.ui_session_utils import build_effective_auth_contexts

    billing: Final = _make_server(
        server_id="srv-billing",
        alias="billing",
        accepted_audiences=["api://att-billing-mcp"],
    ).model_copy(update={"required_scopes": ["Mcp.Invoke"], "scopes_jwt_field": "roles"})
    crm: Final = _make_server(server_id="srv-crm", alias="crm", accepted_audiences=["api://att-crm-mcp"]).model_copy(
        update={"dcr_bridge": True}
    )
    dlg: Final = _make_server(server_id="srv-dlg", alias="dlg", forward_authorized_token=False)

    async def _fake_user_api_key_auth(*_args: object, api_key: str = "", **_kwargs: object) -> UserAPIKeyAuth:
        team_id: Final = UI_SESSION_TOKEN_TEAM_ID if "sk-ui-session" in api_key else None
        return UserAPIKeyAuth(user_id="agent-1", user_role="proxy_admin", team_id=team_id)

    prev_registry: Final = dict(global_mcp_server_manager.registry)
    global_mcp_server_manager.registry = {s.server_id: s for s in (billing, crm, dlg)}
    try:
        with (
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new=_fake_user_api_key_auth,
            ),
            patch("litellm.proxy.mcp_server.rest_endpoints.user_api_key_auth", new=_fake_user_api_key_auth),
            patch.object(
                MCPRequestHandler,
                "reload_admitted_user",
                new=AsyncMock(return_value=UserAPIKeyAuth(user_id="agent-1", user_role="proxy_admin")),
            ),
            patch.object(
                MCPRequestHandler,
                "_admit_dcr_bridge_authorization",
                new=AsyncMock(return_value=(UserAPIKeyAuth(user_id="agent-1", user_role="proxy_admin"), None)),
            ),
            patch("litellm.proxy.proxy_server.general_settings", {}),
        ):
            auth: Final = await _admit(surface, path, headers)
            allowed: Final = {
                server_id
                for context in await build_effective_auth_contexts(auth)
                for server_id in await global_mcp_server_manager.get_allowed_mcp_servers(context)
            }
    finally:
        global_mcp_server_manager.registry = prev_registry

    assert sorted(allowed) == expected


@pytest.mark.asyncio
async def test_shared_mcp_multi_audience_jwt_admits_both_matching_servers() -> None:
    billing: Final = _make_server(
        server_id="srv-billing",
        alias="billing",
        accepted_audiences=["api://att-billing-mcp"],
    )
    erp: Final = _make_server(
        server_id="srv-erp",
        alias="erp",
        accepted_audiences=["api://att-erp-mcp"],
    )
    request: Final = _make_request(
        path="/mcp",
        headers={"Authorization": "Bearer fake.jwt.token"},
    )
    captured_audiences: Final[list[list[str] | None]] = []

    async def _fake_authorize(
        _settings: object,
        _token: str,
        _route: str,
        _method: str,
        *,
        headers: object = None,
        provisioning: bool = False,
        audience: list[str] | None = None,
    ) -> dict[str, object]:
        del headers, provisioning
        captured_audiences.append(audience)
        return {
            "jwt_claims": {
                "sub": "agent-1",
                "aud": ["api://att-billing-mcp", "api://att-erp-mcp"],
            }
        }

    with (
        patch("litellm.proxy.auth.jwt.authorize", new=_fake_authorize),
        patch("litellm.proxy.auth.jwt.auth_from_result", return_value=UserAPIKeyAuth(user_id="agent-1")),
        patch("litellm.proxy.proxy_server.user_custom_auth", None),
        patch("litellm.proxy.proxy_server.general_settings", {}),
    ):
        admitted: Final = await MCPRequestHandler.admit_forward_authorized_token_bearer(
            authorization_value="Bearer fake.jwt.token",
            litellm_api_key="",
            targets=(billing, erp),
            request=request,
            route="/mcp",
            shared_route=True,
        )

    assert captured_audiences == [["api://att-billing-mcp", "api://att-erp-mcp"]]
    assert admitted.mcp_authorized_forward_server_ids == ("srv-billing", "srv-erp")


@pytest.mark.asyncio
async def test_shared_mcp_inaccessible_scope_server_does_not_block_accessible_server() -> None:
    admin_srv: Final = _make_server(
        server_id="srv-admin",
        alias="admin",
        accepted_audiences=["api://shared-mcp"],
    ).model_copy(update={"required_scopes": ["Mcp.Admin"], "scopes_jwt_field": "roles"})
    read_srv: Final = _make_server(
        server_id="srv-read",
        alias="reader",
        accepted_audiences=["api://shared-mcp"],
    ).model_copy(update={"required_scopes": ["Mcp.Read"], "scopes_jwt_field": "roles"})
    request: Final = _make_request(
        path="/mcp",
        headers={"Authorization": "Bearer fake.jwt.token"},
    )

    with (
        patch(
            "litellm.proxy.auth.jwt.authorize",
            new=AsyncMock(
                return_value={"jwt_claims": {"sub": "agent-1", "aud": "api://shared-mcp", "roles": ["Mcp.Read"]}}
            ),
        ),
        patch("litellm.proxy.auth.jwt.auth_from_result", return_value=UserAPIKeyAuth(user_id="agent-1")),
        patch("litellm.proxy.proxy_server.user_custom_auth", None),
        patch("litellm.proxy.proxy_server.general_settings", {}),
    ):
        admitted: Final = await MCPRequestHandler.admit_forward_authorized_token_bearer(
            authorization_value="Bearer fake.jwt.token",
            litellm_api_key="",
            targets=(admin_srv, read_srv),
            request=request,
            route="/mcp",
            shared_route=True,
        )

    assert admitted.mcp_authorized_forward_server_ids == ("srv-read",)


@pytest.mark.asyncio
async def test_admit_enforces_route_checks_allowed_routes_gate() -> None:
    billing: Final = _make_server(
        server_id="srv-billing",
        alias="billing",
        accepted_audiences=["api://att-billing-mcp"],
    )
    request: Final = _make_request(
        path="/mcp/billing",
        headers={"Authorization": "Bearer fake.jwt.token"},
    )
    restricted_auth: Final = UserAPIKeyAuth(
        user_id="agent-1",
        allowed_routes=["/health"],
    )

    with (
        patch(
            "litellm.proxy.auth.jwt.authorize",
            new=AsyncMock(return_value={"jwt_claims": {"sub": "agent-1", "aud": "api://att-billing-mcp"}}),
        ),
        patch("litellm.proxy.auth.jwt.auth_from_result", return_value=restricted_auth),
        patch("litellm.proxy.proxy_server.user_custom_auth", None),
        patch("litellm.proxy.proxy_server.general_settings", {}),
        pytest.raises(HTTPException) as exc_info,
    ):
        await MCPRequestHandler.admit_forward_authorized_token_bearer(
            authorization_value="Bearer fake.jwt.token",
            litellm_api_key="",
            targets=(billing,),
            request=request,
            route="/mcp/billing",
        )

    assert exc_info.value.status_code == 403


def test_shared_targets_filter_by_client_ip_and_strip_audience_whitespace() -> None:
    internal_srv: Final = _make_server(
        server_id="srv-internal",
        alias="internal",
        accepted_audiences=["  api://shared-mcp  "],
        available_on_public_internet=False,
    )
    public_srv: Final = _make_server(
        server_id="srv-public",
        alias="public",
        accepted_audiences=[" api://shared-mcp "],
        available_on_public_internet=True,
    )
    token: Final = _fake_jwt({"aud": "api://shared-mcp"})

    prev_registry: Final = dict(global_mcp_server_manager.registry)
    global_mcp_server_manager.registry = {
        internal_srv.server_id: internal_srv,
        public_srv.server_id: public_srv,
    }
    try:
        external_targets: Final = MCPRequestHandler._forward_authorized_token_targets(
            path="/mcp",
            mcp_servers=None,
            client_ip="203.0.113.10",
            authorization_value=f"Bearer {token}",
        )
        internal_targets: Final = MCPRequestHandler._forward_authorized_token_targets(
            path="/mcp",
            mcp_servers=None,
            client_ip="10.0.0.5",
            authorization_value=f"Bearer {token}",
        )
    finally:
        global_mcp_server_manager.registry = prev_registry

    assert [s.server_id for s in external_targets] == ["srv-public"]
    assert {s.server_id for s in internal_targets} == {"srv-internal", "srv-public"}


@pytest.mark.asyncio
async def test_get_allowed_mcp_servers_applies_forward_scope_to_managed_agent() -> None:
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable
    from litellm.proxy.auth.auth_checks import AuthObject
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.types.agents import AgentResponse

    manager: Final = MCPServerManager()
    billing: Final = _make_server(
        server_id="srv-billing",
        alias="billing",
        accepted_audiences=["api://att-billing-mcp"],
    )
    erp: Final = _make_server(
        server_id="srv-erp",
        alias="erp",
        accepted_audiences=["api://att-erp-mcp"],
    )
    manager.registry = {billing.server_id: billing, erp.server_id: erp}
    cache: Final = UserApiKeyCache()
    cache.set_cache(
        key=AuthObject.agent_object_permission("managed-agent-1"),
        value="op-managed-1",
    )
    cache.set_cache(
        key=AuthObject.object_permission("op-managed-1"),
        value=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-managed-1",
            mcp_servers=["srv-billing", "srv-erp"],
        ),
    )
    auth: Final = UserAPIKeyAuth(
        user_id="agent-1",
        agent_id="managed-agent-1",
        user_role="proxy_admin",
    ).model_copy(
        update={
            "mcp_forwards_caller_authorization": True,
            "mcp_authorized_forward_server_ids": ("srv-billing",),
            "managed_agent_policy": AgentResponse(
                agent_id="managed-agent-1",
                agent_name="billing-agent",
                agent_card_params={},
                litellm_params={},
                object_permission={
                    "object_permission_id": "op-managed-1",
                    "mcp_servers": ["srv-billing", "srv-erp"],
                },
            ),
        }
    )
    with (
        patch("litellm.proxy.proxy_server.user_api_key_cache", cache),
        patch("litellm.proxy.proxy_server.prisma_client", object()),
    ):
        allowed: Final = await manager.get_allowed_mcp_servers(user_api_key_auth=auth)
    assert allowed == ["srv-billing"]
