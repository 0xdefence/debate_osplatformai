# tests/test_router.py
import pytest
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock
from engine.router import ModelRouter, RouterError


@pytest.mark.asyncio
async def test_router_returns_text():
    """Router returns stripped string from LLM response."""
    router = ModelRouter()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "  Hello world  "

    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_response)):
        result = await router.complete(
            messages=[{"role": "user", "content": "test"}],
            system="You are a test.",
        )
    assert result == "Hello world"


@pytest.mark.asyncio
async def test_router_raises_on_empty_response():
    """RouterError raised if LLM returns empty content."""
    router = ModelRouter()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = ""

    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_response)):
        with pytest.raises(RouterError):
            await router.complete(messages=[{"role": "user", "content": "test"}])


@pytest.mark.asyncio
async def test_router_alias_resolution():
    """'fast' alias resolves to Gemini Flash model string."""
    router = ModelRouter()
    resolved = router._cfg.resolve("fast")
    assert "gemini" in resolved.lower() or "flash" in resolved.lower()


def test_router_default_model_from_env(monkeypatch):
    """DEFAULT_MODEL env var controls default model."""
    monkeypatch.setenv("DEFAULT_MODEL", "gpt-4o")
    router = ModelRouter()
    resolved = router._cfg.resolve(None)
    assert resolved == "gpt-4o"


@pytest.mark.asyncio
async def test_router_raises_on_none_response():
    """RouterError raised if LLM returns None content."""
    router = ModelRouter()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = None

    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_response)):
        with pytest.raises(RouterError):
            await router.complete(messages=[{"role": "user", "content": "test"}])
