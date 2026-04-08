# tests/test_router.py
import pytest
from unittest.mock import AsyncMock, patch
from engine.router import ModelRouter, RouterError, RouterConfig


@pytest.mark.asyncio
async def test_router_returns_text():
    """Router returns stripped string from LLM response."""
    router = ModelRouter()
    with patch.object(ModelRouter, "_call_anthropic", new=AsyncMock(return_value="  Hello world  ")):
        result = await router.complete(
            messages=[{"role": "user", "content": "test"}],
            system="You are a test.",
            model="smart",
        )
    assert result == "Hello world"


@pytest.mark.asyncio
async def test_router_raises_on_empty_response():
    """RouterError raised if LLM returns empty content."""
    router = ModelRouter()
    with patch.object(ModelRouter, "_call_anthropic", new=AsyncMock(return_value="")):
        with pytest.raises(RouterError):
            await router.complete(
                messages=[{"role": "user", "content": "test"}],
                model="smart",
            )


@pytest.mark.asyncio
async def test_router_raises_on_none_response():
    """RouterError raised if LLM returns None content."""
    router = ModelRouter()
    with patch.object(ModelRouter, "_call_anthropic", new=AsyncMock(return_value=None)):
        with pytest.raises(RouterError):
            await router.complete(
                messages=[{"role": "user", "content": "test"}],
                model="smart",
            )


def test_alias_resolution_anthropic():
    cfg = RouterConfig()
    route = cfg.resolve("smart")
    assert route["provider"] == "anthropic"
    assert route["model"].startswith("claude")


def test_alias_resolution_google():
    cfg = RouterConfig()
    route = cfg.resolve("fast")
    assert route["provider"] == "google"
    assert "gemini" in route["model"].lower()


def test_alias_resolution_openai_compatible():
    """openai_compatible alias surfaces base_url and api_key_env."""
    cfg = RouterConfig()
    route = cfg.resolve("groq-llama")
    assert route["provider"] == "openai_compatible"
    assert route["base_url"] == "https://api.groq.com/openai/v1"
    assert route["api_key_env"] == "GROQ_API_KEY"


def test_qualified_provider_model_string():
    """Non-alias strings must be `provider:model` qualified."""
    cfg = RouterConfig()
    route = cfg.resolve("anthropic:claude-3-5-sonnet-20241022")
    assert route["provider"] == "anthropic"
    assert route["model"] == "claude-3-5-sonnet-20241022"


def test_unqualified_unknown_model_raises():
    cfg = RouterConfig()
    with pytest.raises(RouterError):
        cfg.resolve("not-an-alias-and-not-qualified")


def test_default_model_from_env(monkeypatch):
    """DEFAULT_MODEL env var controls default model."""
    monkeypatch.setenv("DEFAULT_MODEL", "openai:gpt-4o")
    cfg = RouterConfig()
    route = cfg.resolve(None)
    assert route["provider"] == "openai"
    assert route["model"] == "gpt-4o"


@pytest.mark.asyncio
async def test_openai_compatible_dispatch_uses_base_url():
    """An openai_compatible alias routes through _call_openai_compatible with base_url."""
    router = ModelRouter()
    mock = AsyncMock(return_value="hi")
    with patch.object(ModelRouter, "_call_openai_compatible", new=mock):
        result = await router.complete(
            messages=[{"role": "user", "content": "test"}],
            model="groq-llama",
        )
    assert result == "hi"
    _, kwargs = mock.call_args
    assert kwargs["base_url"] == "https://api.groq.com/openai/v1"
    assert kwargs["api_key_env"] == "GROQ_API_KEY"
