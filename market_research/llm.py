"""Multi-provider LLM factory with safe structured output and content-block parsing."""

import json
import logging
import re
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from market_research.config import Settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

DEFAULT_MODELS = {
    "openrouter": "openai/gpt-4o-mini",
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-2.5-flash",
}

_NON_RETRYABLE_TOKENS = ("401", "403", "429", "timeout", "timed out", "api key", "unauthorized", "rate limit")


def build_chat_model(settings: Settings, temperature: float = 0.2) -> BaseChatModel | None:
    """Create a chat model for the resolved provider, or None in demo mode."""
    provider = settings.resolved_provider()
    if provider == "demo":
        return None

    model_name = settings.llm_model.strip() or DEFAULT_MODELS[provider]
    timeout = settings.request_timeout_sec

    if provider == "openrouter":
        if not settings.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is required when LLM_PROVIDER=openrouter.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=settings.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=temperature,
            timeout=timeout,
            max_tokens=3600,
        )

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=settings.openai_api_key,
            temperature=temperature,
            timeout=timeout,
            max_tokens=3600,
        )

    if provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=settings.groq_api_key,
            base_url="https://api.groq.com/openai/v1",
            temperature=temperature,
            timeout=timeout,
            max_tokens=3600,
        )

    if provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is required when LLM_PROVIDER=gemini.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=settings.google_api_key,
            temperature=temperature,
            timeout=timeout,
            max_output_tokens=3600,
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")


def content_to_text(content: Any) -> str:
    """Normalize string or list-of-blocks AIMessage content (e.g. Gemini 4 / OpenAI) into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _extract_json_object(text: str) -> str:
    """Strip markdown code fences and decode the first balanced JSON object."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    start = cleaned.find("{")
    if start == -1:
        return cleaned
    decoder = json.JSONDecoder()
    obj, end = decoder.raw_decode(cleaned, start)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object from LLM response.")
    return cleaned[start:end]


def _should_fallback_to_json_mode(exc: Exception) -> bool:
    """Skip costly second LLM calls on auth, rate-limit, or timeout errors."""
    if isinstance(exc, (ValidationError, json.JSONDecodeError, NotImplementedError, TypeError, ValueError)):
        return True
    msg = str(exc).lower()
    return not any(tok in msg for tok in _NON_RETRYABLE_TOKENS)


def invoke_structured(
    llm: BaseChatModel,
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
) -> T:
    """Invoke structured output with a safe JSON-mode fallback for schema/feature errors."""
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    try:
        structured = llm.with_structured_output(schema)
        result = structured.invoke(messages)
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
    except Exception as exc:
        if not _should_fallback_to_json_mode(exc):
            raise
        logger.warning("with_structured_output failed for %s (%s); falling back to JSON mode.", schema.__name__, exc)

    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    fallback_messages = [
        SystemMessage(
            content=f"{system_prompt}\nReturn ONLY valid JSON matching this schema:\n{schema_json}"
        ),
        HumanMessage(content=user_prompt),
    ]
    raw = llm.invoke(fallback_messages)
    return schema.model_validate_json(_extract_json_object(content_to_text(raw.content)))
