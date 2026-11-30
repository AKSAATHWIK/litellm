"""Unit tests for forward_authorized_token schema, config, DB prep, and validation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import NewMCPServerRequest, UpdateMCPServerRequest
from litellm.proxy.mcp_server.db import _prepare_mcp_server_data
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer

_FORWARD_ONLY_OAUTH_DELEGATE = "forward_authorized_token is only supported for auth_type oauth_delegate"
_CLAIMS_ONLY = (
    "accepted_audiences and required_scopes are only supported for auth_type true_passthrough, or oauth_delegate"
)


class TestForwardAuthorizedTokenRequestValidation:
    def test_create_defaults_backward_compatible(self) -> None:
        req = NewMCPServerRequest(
            server_name="billing",
            url="https://billing.example.com/mcp",
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth_delegate,
        )
        assert req.forward_authorized_token is False
        assert req.accepted_audiences is None
        assert req.required_scopes is None
        assert req.scopes_jwt_field == "scp"

    def test_create_accepts_oauth_delegate_with_all_fields(self) -> None:
        req = NewMCPServerRequest(
            server_name="billing",
            url="https://billing.example.com/mcp",
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth_delegate,
            forward_authorized_token=True,
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        assert req.forward_authorized_token is True
        assert req.accepted_audiences == ["api://att-billing-mcp"]
        assert req.required_scopes == ["Mcp.Invoke"]
        assert req.scopes_jwt_field == "roles"

    @pytest.mark.parametrize(
        ("auth_type", "fields", "match"),
        [
            *[
                (auth_type, {"forward_authorized_token": True}, _FORWARD_ONLY_OAUTH_DELEGATE)
                for auth_type in (
                    None,
                    MCPAuth.none,
                    MCPAuth.api_key,
                    MCPAuth.bearer_token,
                    MCPAuth.basic,
                    MCPAuth.oauth2,
                    MCPAuth.true_passthrough,
                )
            ],
            (MCPAuth.oauth_delegate, {"forward_authorized_token": False, "accepted_audiences": ["a"]}, _CLAIMS_ONLY),
            (MCPAuth.oauth_delegate, {"required_scopes": ["s"]}, _CLAIMS_ONLY),
            (MCPAuth.api_key, {"accepted_audiences": ["a"], "required_scopes": ["s"]}, _CLAIMS_ONLY),
        ],
    )
    def test_create_rejects_fields_unsupported_by_auth_type(self, auth_type, fields, match) -> None:
        with pytest.raises(ValidationError, match=match):
            NewMCPServerRequest(
                server_name="billing",
                url="https://billing.example.com/mcp",
                transport=MCPTransport.http,
                auth_type=auth_type,
                **fields,
            )

    def test_update_rejects_explicit_incompatible_auth_type(self) -> None:
        with pytest.raises(
            ValidationError, match="forward_authorized_token is only supported for auth_type oauth_delegate"
        ):
            UpdateMCPServerRequest(
                server_id="srv-1",
                auth_type=MCPAuth.true_passthrough,
                forward_authorized_token=True,
            )

    def test_update_allows_partial_payload_omitting_auth_type(self) -> None:
        req = UpdateMCPServerRequest(
            server_id="srv-1",
            forward_authorized_token=True,
            accepted_audiences=["api://att-billing-mcp"],
        )
        assert req.forward_authorized_token is True
        assert req.auth_type is None


class TestForwardAuthorizedTokenConfigLoading:
    @pytest.mark.asyncio
    async def test_config_loads_oauth_delegate_with_jwt_fields(self) -> None:
        manager = MCPServerManager()
        await manager.load_servers_from_config(
            {
                "billing": {
                    "url": "https://billing.example.com/mcp",
                    "transport": "http",
                    "auth_type": "oauth_delegate",
                    "forward_authorized_token": True,
                    "accepted_audiences": ["api://att-billing-mcp"],
                    "required_scopes": ["Mcp.Invoke"],
                    "scopes_jwt_field": "roles",
                }
            }
        )
        server = manager.get_mcp_server_by_name("billing")
        assert server is not None
        assert server.forward_authorized_token is True
        assert server.accepted_audiences == ["api://att-billing-mcp"]
        assert server.required_scopes == ["Mcp.Invoke"]
        assert server.scopes_jwt_field == "roles"

    @pytest.mark.asyncio
    async def test_config_defaults_when_omitted(self) -> None:
        manager = MCPServerManager()
        await manager.load_servers_from_config(
            {
                "billing": {
                    "url": "https://billing.example.com/mcp",
                    "transport": "http",
                    "auth_type": "oauth_delegate",
                }
            }
        )
        server = manager.get_mcp_server_by_name("billing")
        assert server is not None
        assert server.forward_authorized_token is False
        assert server.accepted_audiences is None
        assert server.required_scopes is None
        assert server.scopes_jwt_field == "scp"

    @pytest.mark.parametrize(
        ("extra_config", "expected_error"),
        [
            (
                {"auth_type": "true_passthrough", "forward_authorized_token": True},
                "forward_authorized_token is only supported for auth_type oauth_delegate",
            ),
            (
                {"auth_type": "oauth_delegate", "forward_authorized_token": "yes"},
                "forward_authorized_token must be a boolean",
            ),
            (
                {"auth_type": "oauth_delegate", "accepted_audiences": "api://single-str"},
                "accepted_audiences must be a list of non-empty strings",
            ),
            (
                {"auth_type": "oauth_delegate", "required_scopes": ["Mcp.Invoke", "   "]},
                "required_scopes must be a list of non-empty strings",
            ),
            (
                {"auth_type": "oauth_delegate", "scopes_jwt_field": "   "},
                "scopes_jwt_field must be a non-empty string",
            ),
            ({"auth_type": "oauth_delegate", "accepted_audiences": ["a"]}, _CLAIMS_ONLY),
            (
                {"auth_type": "oauth_delegate", "forward_authorized_token": False, "required_scopes": ["s"]},
                _CLAIMS_ONLY,
            ),
            ({"auth_type": "api_key", "accepted_audiences": ["a"], "required_scopes": ["s"]}, _CLAIMS_ONLY),
            ({"auth_type": "bearer_token", "required_scopes": ["s"]}, _CLAIMS_ONLY),
            ({"auth_type": "none", "accepted_audiences": ["a"]}, _CLAIMS_ONLY),
            ({"accepted_audiences": ["a"], "required_scopes": ["s"]}, _CLAIMS_ONLY),
            (
                {"auth_type": "oauth2", "oauth2_flow": "client_credentials", "required_scopes": ["s"]},
                _CLAIMS_ONLY,
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_config_rejects_invalid_values(self, extra_config: dict[str, object], expected_error: str) -> None:
        manager = MCPServerManager()
        with pytest.raises(ValueError, match=expected_error):
            await manager.load_servers_from_config(
                {
                    "billing": {
                        "url": "https://billing.example.com/mcp",
                        "transport": "http",
                        **extra_config,
                    }
                }
            )


class TestForwardAuthorizedTokenDbAndRoundTrip:
    def test_prepare_data_normalizes_cleared_lists_and_blank_scopes_field(self) -> None:
        payload = UpdateMCPServerRequest(
            server_id="srv-1",
            accepted_audiences=None,
            required_scopes=None,
            scopes_jwt_field="   ",
        )
        prepared = _prepare_mcp_server_data(payload, exclude_unset=True)
        assert prepared["accepted_audiences"] == []
        assert prepared["required_scopes"] == []
        assert prepared["scopes_jwt_field"] == "scp"

    @pytest.mark.asyncio
    async def test_build_mcp_server_table_and_db_row_round_trip(self) -> None:
        manager = MCPServerManager()
        server = MCPServer(
            server_id="srv-1",
            name="billing",
            url="https://billing.example.com/mcp",
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth_delegate,
            forward_authorized_token=True,
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        table = manager.build_mcp_server_table(server)
        assert isinstance(table, LiteLLM_MCPServerTable)
        assert table.forward_authorized_token is True
        assert table.accepted_audiences == ["api://att-billing-mcp"]
        assert table.required_scopes == ["Mcp.Invoke"]
        assert table.scopes_jwt_field == "roles"

        reloaded = await manager.build_mcp_server_from_table(table)
        assert reloaded is not None
        assert reloaded.forward_authorized_token is True
        assert reloaded.accepted_audiences == ["api://att-billing-mcp"]
        assert reloaded.required_scopes == ["Mcp.Invoke"]
        assert reloaded.scopes_jwt_field == "roles"


_STORED_FORWARD_WITH_CLAIMS = {
    "auth_type": MCPAuth.oauth_delegate,
    "forward_authorized_token": True,
    "accepted_audiences": ["a"],
    "required_scopes": ["s"],
}


class TestPartialUpdateEndpointGuard:
    @pytest.mark.parametrize(
        ("stored_fields", "payload_fields", "expected"),
        [
            (
                {"auth_type": MCPAuth.true_passthrough, "forward_authorized_token": False},
                {"forward_authorized_token": True},
                (400, _FORWARD_ONLY_OAUTH_DELEGATE),
            ),
            (_STORED_FORWARD_WITH_CLAIMS, {"forward_authorized_token": False}, (400, _CLAIMS_ONLY)),
            (_STORED_FORWARD_WITH_CLAIMS, {"auth_type": MCPAuth.api_key}, (400, _CLAIMS_ONLY)),
            ({"auth_type": MCPAuth.oauth_delegate}, {"accepted_audiences": ["a"]}, (400, _CLAIMS_ONLY)),
            ({"auth_type": MCPAuth.bearer_token}, {"required_scopes": ["s"]}, (400, _CLAIMS_ONLY)),
            (None, {"accepted_audiences": ["a"]}, (503, "Cannot validate MCP configuration")),
            (_STORED_FORWARD_WITH_CLAIMS, {"description": "renamed"}, None),
            (_STORED_FORWARD_WITH_CLAIMS, {"auth_type": MCPAuth.true_passthrough}, None),
        ],
    )
    @pytest.mark.asyncio
    async def test_update_endpoint_validates_merged_stored_row(
        self,
        stored_fields: dict[str, object] | None,
        payload_fields: dict[str, object],
        expected: tuple[int, str] | None,
    ) -> None:
        from litellm.proxy.management_endpoints.mcp_management_endpoints import edit_mcp_server

        stored = SimpleNamespace(
            server_id="srv-1",
            oauth2_flow=None,
            delegate_auth_to_upstream=False,
            transport=MCPTransport.http,
            mcp_info={},
            url="https://billing.example.com/mcp",
            spec_path=None,
            credentials={},
            **(stored_fields or {}),
        )
        payload = UpdateMCPServerRequest(server_id="srv-1", **payload_fields)
        mock_user = MagicMock(user_id="admin-1", user_role="proxy_admin")
        mock_update = AsyncMock(return_value=MagicMock(server_id="srv-1", auth_type=MCPAuth.oauth_delegate))
        endpoints = "litellm.proxy.management_endpoints.mcp_management_endpoints"

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch(
                f"{endpoints}.get_mcp_server",
                AsyncMock(return_value=stored) if stored_fields is not None else AsyncMock(side_effect=RuntimeError),
            ),
            patch(f"{endpoints}.update_mcp_server", mock_update),
            patch(f"{endpoints}.global_mcp_server_manager.update_server", AsyncMock()),
            patch(f"{endpoints}.global_mcp_server_manager.reload_servers_from_database", AsyncMock()),
        ):
            if expected is None:
                await edit_mcp_server(payload=payload, user_api_key_dict=mock_user)
                mock_update.assert_awaited_once()
                return
            with pytest.raises(HTTPException) as exc_info:
                await edit_mcp_server(payload=payload, user_api_key_dict=mock_user)

        assert exc_info.value.status_code == expected[0]
        assert expected[1] in str(exc_info.value.detail)
        mock_update.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_update_endpoint_clears_forward_flag_when_switching_auth_type(self) -> None:
        from litellm.proxy.management_endpoints.mcp_management_endpoints import edit_mcp_server

        stored = SimpleNamespace(
            server_id="srv-1",
            auth_type=MCPAuth.oauth_delegate,
            oauth2_flow=None,
            delegate_auth_to_upstream=False,
            forward_authorized_token=True,
            transport=MCPTransport.http,
            mcp_info={},
            url="https://billing.example.com/mcp",
            spec_path=None,
            credentials={},
        )
        payload = UpdateMCPServerRequest(server_id="srv-1", auth_type=MCPAuth.true_passthrough)
        mock_user = MagicMock(user_id="admin-1", user_role="proxy_admin")
        updated_record = MagicMock(
            server_id="srv-1",
            auth_type=MCPAuth.true_passthrough,
            forward_authorized_token=False,
        )
        mock_update = AsyncMock(return_value=updated_record)

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.get_mcp_server",
                AsyncMock(return_value=stored),
            ),
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.update_mcp_server",
                mock_update,
            ),
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.global_mcp_server_manager.update_server",
                AsyncMock(),
            ),
            patch(
                "litellm.proxy.management_endpoints.mcp_management_endpoints.global_mcp_server_manager.reload_servers_from_database",
                AsyncMock(),
            ),
        ):
            await edit_mcp_server(payload=payload, user_api_key_dict=mock_user)

        assert payload.forward_authorized_token is False
        assert "forward_authorized_token" in mock_update.await_args.kwargs["fields_set"]

    def test_build_temporary_mcp_server_record_preserves_forward_fields(self) -> None:
        from litellm.proxy.management_endpoints.mcp_management_endpoints import (
            _build_temporary_mcp_server_record,
        )

        payload = NewMCPServerRequest(
            server_name="billing",
            url="https://billing.example.com/mcp",
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth_delegate,
            forward_authorized_token=True,
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        record = _build_temporary_mcp_server_record(payload, created_by="admin-1", server_id="srv-1")
        assert record.forward_authorized_token is True
        assert record.accepted_audiences == ["api://att-billing-mcp"]
        assert record.required_scopes == ["Mcp.Invoke"]
        assert record.scopes_jwt_field == "roles"

    @pytest.mark.asyncio
    async def test_db_primary_update_rejects_forward_flag_on_non_oauth_delegate_row(self) -> None:
        from litellm.proxy.mcp_server.db import _update_mcp_server_row

        primary_stored = SimpleNamespace(server_id="srv-1", auth_type=MCPAuth.bearer_token)
        mock_table = MagicMock()
        mock_table.find_unique = AsyncMock(return_value=primary_stored)
        mock_table.update = AsyncMock()
        mock_prisma = MagicMock()
        mock_prisma.db.litellm_mcpservertable = mock_table

        with pytest.raises(HTTPException) as exc_info:
            await _update_mcp_server_row(
                mock_prisma,
                server_id="srv-1",
                data_dict={"forward_authorized_token": True},
            )

        assert exc_info.value.status_code == 400
        mock_table.update.assert_not_awaited()
