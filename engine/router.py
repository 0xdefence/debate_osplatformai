# engine/router.py
"""
ModelRouter — unified LLM interface for PhilosophySwarm.

All LLM calls in this project go through ModelRouter.complete().
Never import anthropic, openai, or google directly outside this file.

Routing is configured per-alias in providers.yaml. Each alias declares a
provider (anthropic | openai | google | openai_compatible), the concrete
model id, and — for openai_compatible — a base_url and api_key_env.

This module replaces a prior dependency on litellm with a small, auditable
in-house dispatcher.
"""

import os
import logging
from typing import Any

import yaml
import anthropic
import openai
from google import genai
from google.genai import types as genai_types
from dotenv import load_dotenv

from engine.constants import PROVIDERS_FILE, MAX_TOKENS_DEFAULT

load_dotenv()
logger = logging.getLogger(__name__)


SUPPORTED_PROVIDERS = {"anthropic", "openai", "google", "openai_compatible"}


class RouterError(Exception):
    """Raised when the ModelRouter cannot get a valid LLM response."""
    pass


def _parse_qualified(spec: str) -> dict[str, Any]:
    """Parse a fully-qualified `provider:model` string into a route dict."""
    if ":" not in spec:
        raise RouterError(
            f"Model '{spec}' is not an alias and not a qualified provider:model string"
        )
    provider, model = spec.split(":", 1)
    if provider not in SUPPORTED_PROVIDERS:
        raise RouterError(f"Unknown provider '{provider}' in '{spec}'")
    return {"provider": provider, "model": model}


class RouterConfig:
    """Loaded once at startup from providers.yaml + environment."""

    def __init__(self):
        with open(PROVIDERS_FILE) as f:
            self._cfg = yaml.safe_load(f) or {}
        self.aliases: dict[str, Any] = self._cfg.get("aliases", {}) or {}
        self.defaults: dict[str, Any] = self._cfg.get("defaults", {}) or {}

    def resolve(self, model: str | None) -> dict[str, Any]:
        """
        Resolve an alias name (or qualified `provider:model` string, or None)
        into a route dict: {provider, model, base_url?, api_key_env?}.
        """
        if model is None:
            model = os.getenv("DEFAULT_MODEL", "smart")

        entry = self.aliases.get(model)
        if entry is None:
            return _parse_qualified(model)

        if not isinstance(entry, dict) or "provider" not in entry or "model" not in entry:
            raise RouterError(
                f"Alias '{model}' must be a mapping with 'provider' and 'model' fields"
            )
        provider = entry["provider"]
        if provider not in SUPPORTED_PROVIDERS:
            raise RouterError(f"Alias '{model}' uses unsupported provider '{provider}'")
        return {
            "provider": provider,
            "model": entry["model"],
            "base_url": entry.get("base_url"),
            "api_key_env": entry.get("api_key_env"),
        }


class ModelRouter:
    """
    Unified async LLM client.

    Usage:
        router = ModelRouter()
        text = await router.complete(
            messages=[{"role": "user", "content": "Hello"}],
            system="You are Dennett.",
            model="smart",          # alias name, or "provider:model", or None
            max_tokens=160,
        )
    """

    def __init__(self):
        self._cfg = RouterConfig()
        self._anthropic: anthropic.AsyncAnthropic | None = None
        self._google: genai.Client | None = None
        # cache one openai client per (base_url, api_key_env) pair
        self._oai_clients: dict[tuple[str | None, str | None], openai.AsyncOpenAI] = {}

    # ------------------------------------------------------------------ clients

    def _anthropic_client(self) -> anthropic.AsyncAnthropic:
        if self._anthropic is None:
            self._anthropic = anthropic.AsyncAnthropic()
        return self._anthropic

    def _google_client(self) -> genai.Client:
        if self._google is None:
            self._google = genai.Client(
                api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            )
        return self._google

    def _openai_client(
        self, base_url: str | None = None, api_key_env: str | None = None
    ) -> openai.AsyncOpenAI:
        key = (base_url, api_key_env)
        client = self._oai_clients.get(key)
        if client is None:
            api_key = os.getenv(api_key_env) if api_key_env else None
            if api_key is None and base_url is None:
                api_key = os.getenv("OPENAI_API_KEY")
            client = openai.AsyncOpenAI(
                api_key=api_key or "missing",
                base_url=base_url,
            )
            self._oai_clients[key] = client
        return client

    # ------------------------------------------------------------------ public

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
            RouterError: if the call fails (caller may use fallback quotes).
        """
        route = self._cfg.resolve(model)
        max_tokens = max_tokens or self._cfg.defaults.get("max_tokens", MAX_TOKENS_DEFAULT)
        temperature = (
            temperature if temperature is not None
            else self._cfg.defaults.get("temperature", 0.85)
        )

        provider = route["provider"]
        bare_model = route["model"]
        logger.debug(f"Routing to {provider}:{bare_model} ({len(messages)} messages)")

        try:
            if provider == "anthropic":
                text = await self._call_anthropic(
                    bare_model, messages, system, max_tokens, temperature, **kwargs
                )
            elif provider in ("openai", "openai_compatible"):
                text = await self._call_openai_compatible(
                    bare_model, messages, system, max_tokens, temperature,
                    base_url=route.get("base_url"),
                    api_key_env=route.get("api_key_env"),
                    **kwargs,
                )
            elif provider == "google":
                text = await self._call_google(
                    bare_model, messages, system, max_tokens, temperature, **kwargs
                )
            else:
                raise RouterError(f"Unknown provider: {provider}")

            if not text:
                raise RouterError(f"Empty response from {provider}:{bare_model}")
            return text.strip()

        except (anthropic.AuthenticationError, openai.AuthenticationError) as e:
            raise RouterError(f"Auth failed for {provider}:{bare_model}: {e}") from e
        except (anthropic.RateLimitError, openai.RateLimitError) as e:
            logger.warning(f"Rate limit on {provider}:{bare_model}, consider fallback")
            raise RouterError(f"Rate limit: {e}") from e
        except RouterError:
            raise
        except Exception as e:
            logger.error(f"LLM call failed ({provider}:{bare_model}): {e}")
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
        Make an LLM call and parse the response into a Pydantic model via instructor.
        Supported on anthropic, openai, and openai_compatible providers.
        """
        import instructor

        route = self._cfg.resolve(model)
        max_tokens = max_tokens or self._cfg.defaults.get("max_tokens", MAX_TOKENS_DEFAULT)
        provider = route["provider"]
        bare_model = route["model"]

        try:
            if provider == "anthropic":
                client = instructor.from_anthropic(self._anthropic_client())
                return await client.messages.create(
                    model=bare_model,
                    messages=messages,
                    system=system or anthropic.NOT_GIVEN,
                    max_tokens=max_tokens,
                    response_model=response_model,
                )
            elif provider in ("openai", "openai_compatible"):
                oai = self._openai_client(
                    base_url=route.get("base_url"),
                    api_key_env=route.get("api_key_env"),
                )
                client = instructor.from_openai(oai)
                full = ([{"role": "system", "content": system}] if system else []) + messages
                return await client.chat.completions.create(
                    model=bare_model,
                    messages=full,
                    max_tokens=max_tokens,
                    response_model=response_model,
                )
            else:
                raise RouterError(
                    f"complete_structured not supported for provider: {provider}"
                )
        except RouterError:
            raise
        except Exception as e:
            logger.warning(f"Structured completion failed ({provider}:{bare_model}): {e}.")
            raise RouterError(str(e)) from e

    # ------------------------------------------------------------ provider impls

    async def _call_anthropic(
        self, model: str, messages: list[dict], system: str | None,
        max_tokens: int, temperature: float, **kwargs,
    ) -> str:
        client = self._anthropic_client()
        resp = await client.messages.create(
            model=model,
            messages=messages,
            system=system or anthropic.NOT_GIVEN,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )
        return resp.content[0].text if resp.content else ""

    async def _call_openai_compatible(
        self, model: str, messages: list[dict], system: str | None,
        max_tokens: int, temperature: float,
        base_url: str | None = None, api_key_env: str | None = None,
        **kwargs,
    ) -> str:
        client = self._openai_client(base_url=base_url, api_key_env=api_key_env)
        full = ([{"role": "system", "content": system}] if system else []) + messages
        resp = await client.chat.completions.create(
            model=model,
            messages=full,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )
        return resp.choices[0].message.content or ""

    async def _call_google(
        self, model: str, messages: list[dict], system: str | None,
        max_tokens: int, temperature: float, **kwargs,
    ) -> str:
        client = self._google_client()
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user",
             "parts": [{"text": m["content"]}]}
            for m in messages
        ]
        config = genai_types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
            temperature=temperature,
        )
        resp = await client.aio.models.generate_content(
            model=model, contents=contents, config=config,
        )
        return resp.text or ""
