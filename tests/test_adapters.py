"""
Tests for Phase 2 Provider Adapters.

All tests use mocked httpx to avoid needing real API keys.
AnthropicClient tests mock the anthropic SDK.
"""
from __future__ import annotations

import json
from typing import Dict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from toolproxy import (
    ModelResponse,
    ToolCall,
    get_client,
)
from toolproxy.adapters import (
    GeminiClient,
    AzureOpenAIClient,
    GroqClient,
    CohereClient,
)
from toolproxy.schemas import Message


# ---------------------------------------------------------------------------
# get_client routing
# ---------------------------------------------------------------------------

class TestGetClientRouting:
    def test_routes_anthropic_prefix(self):
        """get_client('anthropic/...') returns an AnthropicClient."""
        # AnthropicClient raises ImportError if pkg missing; catch that
        try:
            client = get_client("anthropic/claude-3-5-sonnet-20241022", api_key="test")
            from toolproxy.adapters.anthropic import AnthropicClient
            assert isinstance(client, AnthropicClient)
        except ImportError:
            pytest.skip("anthropic package not installed")

    def test_routes_gemini_prefix(self):
        """get_client('gemini/...') returns a GeminiClient."""
        client = get_client("gemini/gemini-1.5-pro", api_key="fake")
        assert isinstance(client, GeminiClient)

    def test_routes_groq_prefix(self):
        """get_client('groq/...') returns a GroqClient."""
        client = get_client("groq/llama-3.3-70b-versatile", api_key="fake")
        assert isinstance(client, GroqClient)

    def test_routes_cohere_prefix(self):
        """get_client('cohere/...') returns a CohereClient."""
        client = get_client("cohere/command-r-plus", api_key="fake")
        assert isinstance(client, CohereClient)

    def test_routes_azure_prefix(self):
        """get_client('azure/...') returns an AzureOpenAIClient."""
        client = get_client("azure/gpt-4o", api_key="fake")
        assert isinstance(client, AzureOpenAIClient)

    def test_unknown_prefix_returns_openai_client(self):
        """Unknown model strings default to OpenAIClient."""
        from toolproxy.llm_client import OpenAIClient
        client = get_client("gpt-4o", api_key="fake")
        assert isinstance(client, OpenAIClient)


# ---------------------------------------------------------------------------
# GeminiClient
# ---------------------------------------------------------------------------

class TestGeminiClient:
    def test_native_tools_for_supported_model(self):
        """Gemini 1.5 Pro supports native tool calling."""
        client = GeminiClient(model="gemini-1.5-pro", api_key="test")
        assert client.supports_native_tools() is True

    def test_base_url_is_google(self):
        """GeminiClient uses Google's OpenAI-compat endpoint."""
        client = GeminiClient(model="gemini-1.5-pro", api_key="test")
        assert "generativelanguage.googleapis.com" in client._base_url

    def test_api_key_from_env(self, monkeypatch):
        """GeminiClient reads GEMINI_API_KEY from environment."""
        monkeypatch.setenv("GEMINI_API_KEY", "env-key-abc")
        client = GeminiClient(model="gemini-1.5-flash")
        assert client._api_key == "env-key-abc"

    def test_google_api_key_fallback(self, monkeypatch):
        """GeminiClient falls back to GOOGLE_API_KEY if GEMINI_API_KEY unset."""
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("GOOGLE_API_KEY", "google-key-xyz")
        client = GeminiClient(model="gemini-2.0-flash")
        assert client._api_key == "google-key-xyz"

    @pytest.mark.asyncio
    async def test_agenerate_calls_openai_compat_endpoint(self):
        """GeminiClient.agenerate sends request to Google endpoint."""
        client = GeminiClient(model="gemini-1.5-pro", api_key="test")
        messages = [Message(role="user", content="Hello")]

        response_body = {
            "choices": [{"message": {"content": "Hi from Gemini!", "tool_calls": None}}]
        }
        mock_response = MagicMock()
        mock_response.json.return_value = response_body
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as mock_http:
            mock_ctx = AsyncMock()
            mock_ctx.post = AsyncMock(return_value=mock_response)
            mock_http.return_value.__aenter__ = AsyncMock(return_value=mock_ctx)
            mock_http.return_value.__aexit__ = AsyncMock(return_value=False)

            result = await client.agenerate(messages)

        assert result.raw_text == "Hi from Gemini!"
        call_url = mock_ctx.post.call_args[0][0]
        assert "generativelanguage.googleapis.com" in call_url


# ---------------------------------------------------------------------------
# GroqClient
# ---------------------------------------------------------------------------

class TestGroqClient:
    def test_base_url_is_groq(self):
        """GroqClient uses Groq's API endpoint."""
        client = GroqClient(model="llama-3.3-70b-versatile", api_key="test")
        assert "groq.com" in client._base_url

    def test_native_tools_for_supported_model(self):
        """Llama 3.3 on Groq supports native tools."""
        client = GroqClient(model="llama-3.3-70b-versatile", api_key="test")
        assert client.supports_native_tools() is True

    def test_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "groq-key-123")
        client = GroqClient(model="llama-3.3-70b-versatile")
        assert client._api_key == "groq-key-123"

    @pytest.mark.asyncio
    async def test_agenerate_returns_model_response(self):
        """GroqClient.agenerate returns a ModelResponse from a mocked response."""
        client = GroqClient(model="llama-3.3-70b-versatile", api_key="test")
        messages = [Message(role="user", content="Hello")]

        response_body = {
            "choices": [{"message": {"content": "Hello from Llama!", "tool_calls": None}}]
        }
        mock_response = MagicMock()
        mock_response.json.return_value = response_body
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as mock_http:
            mock_ctx = AsyncMock()
            mock_ctx.post = AsyncMock(return_value=mock_response)
            mock_http.return_value.__aenter__ = AsyncMock(return_value=mock_ctx)
            mock_http.return_value.__aexit__ = AsyncMock(return_value=False)

            result = await client.agenerate(messages)

        assert result.raw_text == "Hello from Llama!"


# ---------------------------------------------------------------------------
# CohereClient
# ---------------------------------------------------------------------------

class TestCohereClient:
    def test_base_url_is_cohere(self):
        """CohereClient uses Cohere's compatibility endpoint."""
        client = CohereClient(model="command-r-plus", api_key="test")
        assert "cohere.com" in client._base_url

    def test_native_tools_for_command_r_plus(self):
        """Command R+ supports native tool calling."""
        client = CohereClient(model="command-r-plus", api_key="test")
        assert client.supports_native_tools() is True

    def test_api_key_from_co_api_key_env(self, monkeypatch):
        monkeypatch.setenv("CO_API_KEY", "co-key-abc")
        client = CohereClient(model="command-r-plus")
        assert client._api_key == "co-key-abc"

    def test_api_key_from_cohere_api_key_env(self, monkeypatch):
        monkeypatch.delenv("CO_API_KEY", raising=False)
        monkeypatch.setenv("COHERE_API_KEY", "cohere-key-xyz")
        client = CohereClient(model="command-r-plus")
        assert client._api_key == "cohere-key-xyz"


# ---------------------------------------------------------------------------
# AzureOpenAIClient
# ---------------------------------------------------------------------------

class TestAzureOpenAIClient:
    def test_chat_url_contains_deployment_and_version(self):
        """AzureOpenAIClient builds the correct deployment URL."""
        client = AzureOpenAIClient(
            model="gpt-4o",
            api_key="test",
            endpoint="https://myresource.openai.azure.com",
            deployment="my-gpt4o-deployment",
        )
        url = client._chat_url()
        assert "my-gpt4o-deployment" in url
        assert "api-version=" in url

    def test_uses_api_key_header(self):
        """AzureOpenAIClient uses 'api-key' header (not Authorization)."""
        client = AzureOpenAIClient(model="gpt-4o", api_key="my-azure-key")
        headers = client._headers()
        assert headers.get("api-key") == "my-azure-key"
        assert "Authorization" not in headers

    def test_endpoint_from_env(self, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://env-resource.openai.azure.com")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "env-azure-key")
        client = AzureOpenAIClient(model="gpt-4o")
        assert "env-resource.openai.azure.com" in client._endpoint
        assert client._api_key == "env-azure-key"

    def test_deployment_defaults_to_model(self):
        """Deployment defaults to the model name if not specified."""
        client = AzureOpenAIClient(
            model="gpt-4o",
            endpoint="https://x.openai.azure.com",
            api_key="test",
        )
        assert client._deployment == "gpt-4o"

    @pytest.mark.asyncio
    async def test_agenerate_uses_azure_url(self):
        """AzureOpenAIClient.agenerate posts to the Azure deployment endpoint."""
        client = AzureOpenAIClient(
            model="gpt-4o",
            api_key="test",
            endpoint="https://myresource.openai.azure.com",
            deployment="my-deploy",
            native_tools=False,
        )
        messages = [Message(role="user", content="Hello")]
        response_body = {
            "choices": [{"message": {"content": "Azure response", "tool_calls": None}}]
        }
        mock_response = MagicMock()
        mock_response.json.return_value = response_body
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as mock_http:
            mock_ctx = AsyncMock()
            mock_ctx.post = AsyncMock(return_value=mock_response)
            mock_http.return_value.__aenter__ = AsyncMock(return_value=mock_ctx)
            mock_http.return_value.__aexit__ = AsyncMock(return_value=False)

            result = await client.agenerate(messages)

        assert result.raw_text == "Azure response"
        url = mock_ctx.post.call_args[0][0]
        assert "my-deploy" in url


# ---------------------------------------------------------------------------
# AnthropicClient (only if package installed)
# ---------------------------------------------------------------------------

class TestAnthropicClient:
    def test_import_error_without_anthropic(self, monkeypatch):
        """AnthropicClient raises ImportError if anthropic pkg not installed."""
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "anthropic":
                raise ImportError("No module named 'anthropic'")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            with pytest.raises(ImportError, match="anthropic"):
                from toolproxy.adapters.anthropic import AnthropicClient  # noqa
                AnthropicClient(model="claude-3-5-sonnet-20241022", api_key="test")

    def test_supports_native_tools_always_true(self):
        """All Claude models support native tool calling."""
        try:
            from toolproxy.adapters.anthropic import AnthropicClient
            client = AnthropicClient(model="claude-3-5-sonnet-20241022", api_key="test")
            assert client.supports_native_tools() is True
        except ImportError:
            pytest.skip("anthropic package not installed")

    def test_message_conversion_separates_system(self):
        """AnthropicClient places system messages as a top-level param."""
        try:
            from toolproxy.adapters.anthropic import _convert_messages_to_anthropic
        except ImportError:
            pytest.skip("anthropic package not installed")

        messages = [
            Message(role="system", content="You are helpful."),
            Message(role="user", content="Hello"),
        ]
        system, anthropic_msgs = _convert_messages_to_anthropic(messages)
        assert system == "You are helpful."
        assert len(anthropic_msgs) == 1
        assert anthropic_msgs[0]["role"] == "user"

    def test_tool_conversion_to_anthropic_format(self):
        """Tools are converted from OpenAI format to Anthropic format."""
        try:
            from toolproxy.adapters.anthropic import _convert_tools_to_anthropic
        except ImportError:
            pytest.skip("anthropic package not installed")

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ]
        anthropic_tools = _convert_tools_to_anthropic(openai_tools)
        assert anthropic_tools[0]["name"] == "get_weather"
        assert "input_schema" in anthropic_tools[0]
        assert "type" not in anthropic_tools[0]  # no 'type: function' wrapper
