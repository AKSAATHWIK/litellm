"""Unit tests for stateless JWT validation on ``true_passthrough`` MCP servers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def _make_true_passthrough_server(
    *,
    server_id: str = "tp-1",
    name: str = "att_tp",
    accepted_audiences: list[str] | None = None,
    required_scopes: list[str] | None = None,
    scopes_jwt_field: str = "scp",
) -> MCPServer:
    return MCPServer(
        server_id=server_id,
        name=name,
        alias=name,
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.true_passthrough,
        accepted_audiences=accepted_audiences,
        required_scopes=required_scopes,
        scopes_jwt_field=scopes_jwt_field,
    )


class TestTruePassthroughJwtValidation:
    @pytest.mark.asyncio
    async def test_unconfigured_true_passthrough_skips_jwt_verification(self) -> None:
        server = _make_true_passthrough_server()
        with patch("litellm.proxy.auth.jwt.verify", new_callable=AsyncMock) as mock_verify:
            await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                targets=(server,),
                oauth2_headers=None,
            )
        mock_verify.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_configured_true_passthrough_rejects_missing_or_opaque_token(self) -> None:
        server = _make_true_passthrough_server(accepted_audiences=["api://att-billing-mcp"])

        with pytest.raises(HTTPException) as missing_exc:
            await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                targets=(server,),
                oauth2_headers=None,
            )
        assert missing_exc.value.status_code == 401

        with pytest.raises(HTTPException) as opaque_exc:
            await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                targets=(server,),
                oauth2_headers={"Authorization": "Bearer opaque-non-jwt-token"},
            )
        assert opaque_exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_configured_true_passthrough_rejects_failed_assertion_verification(self) -> None:
        server = _make_true_passthrough_server(accepted_audiences=["api://att-billing-mcp"])
        fake_settings = SimpleNamespace()

        with (
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch(
                "litellm.proxy.auth.jwt.verify",
                new_callable=AsyncMock,
                side_effect=Exception("Validation fails: Audience doesn't match"),
            ) as mock_verify,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                    targets=(server,),
                    oauth2_headers={"Authorization": "Bearer fake.jwt.token"},
                )
        assert exc_info.value.status_code == 401
        mock_verify.assert_awaited_once_with(
            fake_settings,
            "fake.jwt.token",
            audience=["api://att-billing-mcp"],
        )

    @pytest.mark.asyncio
    async def test_configured_true_passthrough_enforces_required_scopes_and_custom_claim(self) -> None:
        server = _make_true_passthrough_server(
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        fake_settings = SimpleNamespace()

        with (
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch(
                "litellm.proxy.auth.jwt.verify",
                new_callable=AsyncMock,
                return_value={"aud": "api://att-billing-mcp", "roles": ["Other.Role"]},
            ),
        ):
            with pytest.raises(HTTPException) as missing_scope_exc:
                await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                    targets=(server,),
                    oauth2_headers={"Authorization": "Bearer fake.jwt.token"},
                )
        assert missing_scope_exc.value.status_code == 403

        with (
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch(
                "litellm.proxy.auth.jwt.verify",
                new_callable=AsyncMock,
                return_value={"aud": "api://att-billing-mcp", "roles": ["Mcp.Invoke"]},
            ),
        ):
            await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                targets=(server,),
                oauth2_headers={"Authorization": "Bearer fake.jwt.token"},
            )

    @pytest.mark.asyncio
    async def test_scopes_only_true_passthrough_uses_proxy_jwt_verify(self) -> None:
        server = _make_true_passthrough_server(
            accepted_audiences=None,
            required_scopes=["mcp:read"],
            scopes_jwt_field="scp",
        )
        fake_settings = SimpleNamespace()

        with (
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch(
                "litellm.proxy.auth.jwt.verify",
                new_callable=AsyncMock,
                return_value={"scp": "mcp:read mcp:write"},
            ) as mock_verify,
        ):
            await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                targets=(server,),
                oauth2_headers={"Authorization": "Bearer fake.jwt.token"},
            )
        mock_verify.assert_awaited_once_with(fake_settings, "fake.jwt.token", audience=None)

    @pytest.mark.asyncio
    async def test_per_server_header_precedence_blocks_unchecked_token_smuggling(self) -> None:
        server = _make_true_passthrough_server(
            name="att_tp",
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        fake_settings = SimpleNamespace()

        async def _fake_verify(_settings: object, token: str, *, audience: object = None) -> dict[str, object]:
            assert audience == ["api://att-billing-mcp"]
            if token == "good.jwt.token":
                return {"aud": "api://att-billing-mcp", "roles": ["Mcp.Invoke"]}
            return {"aud": "api://att-billing-mcp", "roles": ["Wrong.Role"]}

        with (
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch("litellm.proxy.auth.jwt.verify", side_effect=_fake_verify),
        ):
            with pytest.raises(HTTPException) as per_server_exc:
                await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                    targets=(server,),
                    mcp_server_auth_headers={"att_tp": {"Authorization": "Bearer bad.jwt.token"}},
                    oauth2_headers={"Authorization": "Bearer good.jwt.token"},
                )
            assert per_server_exc.value.status_code == 403

            with pytest.raises(HTTPException) as mcp_auth_exc:
                await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                    targets=(server,),
                    mcp_auth_header="Bearer bad.jwt.token",
                    oauth2_headers={"Authorization": "Bearer good.jwt.token"},
                )
            assert mcp_auth_exc.value.status_code == 403

            with pytest.raises(HTTPException) as per_server_non_auth_exc:
                await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                    targets=(server,),
                    mcp_server_auth_headers={"att_tp": {"X-Custom-Header": "value"}},
                    mcp_auth_header="Bearer good.jwt.token",
                    oauth2_headers={"Authorization": "Bearer bad.jwt.token"},
                )
            assert per_server_non_auth_exc.value.status_code == 403

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sink", ["mcp_client", "openapi"])
    async def test_every_upstream_sink_enforces_true_passthrough_jwt_gate_on_untargeted_mcp(self, sink: str) -> None:
        from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
        from litellm.proxy.mcp_server.upstream import prepare_upstream_client

        server = _make_true_passthrough_server(
            name="att_tp",
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        caller_headers: Final = {"Authorization": "Bearer good.jwt.token"}
        per_server_header: Final = {"Authorization": "Bearer opaque-non-jwt"}
        with (
            patch(
                "litellm.proxy.mcp_server.upstream.resolve_credentials_with_source",
                new_callable=AsyncMock,
            ) as mock_resolve,
        ):
            with pytest.raises(HTTPException) as exc_info:
                if sink == "mcp_client":
                    await prepare_upstream_client(
                        server,
                        provider=MagicMock(),
                        root_path="",
                        mcp_auth_header=per_server_header,
                        extra_headers=dict(caller_headers),
                        protocol_version="2025-03-26",
                    )
                else:
                    await MCPServerManager().resolve_openapi_upstream_auth(
                        mcp_server=server,
                        oauth2_headers=dict(caller_headers),
                        raw_headers=dict(caller_headers),
                        mcp_auth_header=per_server_header,
                        user_api_key_auth=None,
                        forwarded_headers=dict(caller_headers),
                    )
        assert exc_info.value.status_code == 401
        mock_resolve.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_jwks_outage_503_is_preserved(self) -> None:
        server = _make_true_passthrough_server(accepted_audiences=["api://att-billing-mcp"])
        fake_settings = SimpleNamespace()

        with (
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch(
                "litellm.proxy.auth.jwt.verify",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=503, detail="JWKS unreachable"),
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                    targets=(server,),
                    oauth2_headers={"Authorization": "Bearer fake.jwt.token"},
                )
        assert exc_info.value.status_code == 503

    @pytest.mark.asyncio
    async def test_process_mcp_request_returns_empty_user_auth_after_stateless_validation(self) -> None:
        server = _make_true_passthrough_server(
            name="att_tp",
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        fake_settings = SimpleNamespace()
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/att_tp",
            "headers": [(b"authorization", b"Bearer fake.jwt.token")],
            "query_string": b"",
            "client": ("127.0.0.1", 12345),
        }
        manager = MagicMock()
        manager.get_mcp_server_by_name.return_value = server

        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager),
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch(
                "litellm.proxy.auth.jwt.verify",
                new_callable=AsyncMock,
                return_value={"aud": "api://att-billing-mcp", "roles": ["Mcp.Invoke"]},
            ) as mock_verify,
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_litellm_auth,
        ):
            (
                user_auth,
                mcp_auth_header,
                _,
                mcp_server_auth_headers,
                oauth2_headers,
                _,
            ) = await MCPRequestHandler.process_mcp_request(scope)

        mock_verify.assert_awaited_once()
        mock_litellm_auth.assert_not_awaited()
        assert user_auth.user_id is None
        assert user_auth.team_id is None
        assert oauth2_headers == {"Authorization": "Bearer fake.jwt.token"}
        assert mcp_auth_header is None
        assert mcp_server_auth_headers == {}

    @pytest.mark.asyncio
    async def test_mixed_auth_targets_with_litellm_key_still_enforce_true_passthrough_jwt_gate(self) -> None:
        tp_server = _make_true_passthrough_server(
            server_id="tp-1",
            name="att_tp",
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        other_server = MCPServer(
            server_id="other-1",
            name="other_srv",
            alias="other_srv",
            url="https://other.example.com/mcp",
            transport=MCPTransport.http,
            auth_type=MCPAuth.none,
        )
        servers_by_name = {"att_tp": tp_server, "other_srv": other_server}
        manager = MagicMock()
        manager.get_mcp_server_by_name.side_effect = lambda name, client_ip=None: servers_by_name.get(name)

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [
                (b"x-litellm-api-key", b"sk-test-fake-key"),
                (b"x-mcp-servers", b"att_tp,other_srv"),
                (b"x-mcp-att_tp-authorization", b"Bearer opaque-non-jwt"),
            ],
            "query_string": b"",
            "client": ("127.0.0.1", 12345),
        }

        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager),
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                return_value=UserAPIKeyAuth(
                    api_key="sk-test-fake-key",
                    user_id="u1",
                    team_id="t1",
                ),
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
        assert exc_info.value.status_code == 401


def test_empty_x_mcp_auth_falls_back_to_authorization_header() -> None:
    server: Final = _make_true_passthrough_server(accepted_audiences=["api://att-billing-mcp"])
    resolved: Final = MCPRequestHandler._resolve_true_passthrough_server_token(
        server,
        mcp_auth_header="",
        mcp_server_auth_headers=None,
        oauth2_headers={"Authorization": "Bearer fake.jwt.token"},
    )
    assert resolved == "Bearer fake.jwt.token"


@pytest.mark.asyncio
async def test_missing_token_emits_www_authenticate_resource_metadata_challenge() -> None:
    from fastapi import Request

    server: Final = _make_true_passthrough_server(
        name="att_tp",
        accepted_audiences=["api://att-billing-mcp"],
    )
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "https",
            "server": ("gateway.example.com", 443),
            "path": "/mcp/att_tp",
            "headers": [(b"host", b"gateway.example.com")],
            "query_string": b"",
        }
    )
    with pytest.raises(HTTPException) as exc_info:
        await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
            targets=(server,),
            request=request,
        )
    assert exc_info.value.status_code == 401
    www_auth: Final = (exc_info.value.headers or {}).get("WWW-Authenticate", "")
    assert "resource_metadata=" in www_auth
    assert "/.well-known/oauth-protected-resource" in www_auth
    assert 'error="invalid_token"' not in www_auth
