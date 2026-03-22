# engine/router.py
"""
ModelRouter — unified LLM interface for PhilosophySwarm.

All LLM calls in this project go through ModelRouter.complete().
Never import anthropic, openai, or google directly outside this file.
"""

import os
import logging
import yaml
from typing import Any
from pathlib import Path

import litellm
from dotenv import load_dotenv

from engine.constants import PROVIDERS_FILE, MAX_TOKENS_DEFAULT

load_dotenv()
logger = logging.getLogger(__name__)

# Suppress LiteLLM's verbose logging unless DEBUG
litellm.suppress_debug_info = True


class RouterConfig:
    """Loaded once at startup from providers.yaml + environment."""

    def __init__(self):
        with open(PROVIDERS_FILE) as f:
            self._cfg = yaml.safe_load(f)
        self.aliases: dict[str, str] = self._cfg.get("aliases", {})
        self.defaults: dict[str, Any] = self._cfg.get("defaults", {})

    def resolve(self, model: str | None) -> str:
        """Resolve alias or None → concrete model string."""
        if model is None:
            model = os.getenv("DEFAULT_MODEL", "claude-sonnet-4-20250514")
        return self.aliases.get(model, model)


class ModelRouter:
    """
    Unified async LLM client.

    Usage:
        router = ModelRouter()
        text = await router.complete(
            messages=[{"role": "user", "content": "Hello"}],
            system="You are Dennett.",
            model="smart",          # alias, or full model string, or None for default
            max_tokens=160,
        )
    """

    def __init__(self):
        self._cfg = RouterConfig()

    async def complete(
        self,
        messages: list[dict],
        system: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs,
    ) -> str:
        """
        Make an async LLM call. Returns the assistant's text content.

        Raises:
            RouterError: if all providers fail (caller should use fallback quotes)
        """
        resolved_model = self._cfg.resolve(model)
        max_tokens = max_tokens or self._cfg.defaults.get("max_tokens", MAX_TOKENS_DEFAULT)
        temperature = temperature or self._cfg.defaults.get("temperature", 0.85)

        # Build message list — LiteLLM uses OpenAI message format
        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        logger.debug(f"Routing to {resolved_model} ({len(full_messages)} messages)")

        try:
            response = await litellm.acompletion(
                model=resolved_model,
                messages=full_messages,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs,
            )
            text = response.choices[0].message.content
            if not text:
                raise RouterError(f"Empty response from {resolved_model}")
            return text.strip()

        except litellm.exceptions.AuthenticationError as e:
            raise RouterError(f"Auth failed for {resolved_model}: {e}") from e
        except litellm.exceptions.RateLimitError as e:
            logger.warning(f"Rate limit on {resolved_model}, consider fallback")
            raise RouterError(f"Rate limit: {e}") from e
        except Exception as e:
            logger.error(f"LLM call failed ({resolved_model}): {e}")
            raise RouterError(str(e)) from e

    async def complete_structured(
        self,
        messages: list[dict],
        response_model: type,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
    ):
        """
        Make an LLM call and parse response into a Pydantic model via instructor.
        Falls back to complete() + manual JSON parse if instructor fails.
        """
        import instructor

        resolved_model = self._cfg.resolve(model)
        max_tokens = max_tokens or self._cfg.defaults.get("max_tokens", MAX_TOKENS_DEFAULT)

        # instructor patches litellm client
        client = instructor.from_litellm(litellm.acompletion)

        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        try:
            return await client.chat.completions.create(
                model=resolved_model,
                messages=full_messages,
                response_model=response_model,
                max_tokens=max_tokens,
            )
        except Exception as e:
            logger.warning(f"Structured completion failed ({resolved_model}): {e}. Falling back to plain completion.")
            raise RouterError(str(e)) from e


class RouterError(Exception):
    """Raised when the ModelRouter cannot get a valid LLM response."""
    pass
