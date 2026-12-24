"""LLM utilities for Ollama / LangChain structured extraction and parsing."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import date, datetime
from pathlib import Path
from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def check_ollama_connection(base_url: str, model: str) -> tuple[bool, str | None]:
    """Check if Ollama is reachable and whether the requested model is available."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", [])]
        if models and not any(m == model or m.startswith(f"{model}:") for m in models):
            return True, f"Ollama is running, but model '{model}' was not found in /api/tags (available: {', '.join(models[:5])})."
        return True, None
    except Exception as exc:
        return False, f"Cannot reach Ollama at {base_url} ({exc}). Start Ollama with 'ollama serve' for full AI extraction and matching."


def is_local_url(base_url: str) -> bool:
    """Return True if base_url points to localhost / 127.0.0.1."""
    host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def find_ollama_executable() -> str | None:
    """Locate the ollama CLI executable in PATH or standard macOS/Linux locations."""
    found = shutil.which("ollama")
    if found:
        return found
    candidates = [
        Path("/Applications/Ollama.app/Contents/Resources/ollama"),
        Path.home() / "Applications/Ollama.app/Contents/Resources/ollama",
        Path("/opt/homebrew/bin/ollama"),
        Path("/usr/local/bin/ollama"),
        Path.home() / ".local/bin/ollama",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def ensure_ollama_running(
    base_url: str,
    model: str,
    auto_start: bool = True,
    startup_timeout: float = 15.0,
) -> tuple[bool, subprocess.Popen[bytes] | None, str | None]:
    """Ensure Ollama is reachable, optionally starting `ollama serve` for local URLs.

    Returns (is_ready, started_process, message).
    """
    ok, msg = check_ollama_connection(base_url=base_url, model=model)
    if ok:
        return True, None, msg

    if not auto_start or not is_local_url(base_url):
        return False, None, msg

    ollama_bin = find_ollama_executable()
    if not ollama_bin:
        return (
            False,
            None,
            "Ollama is not running and no 'ollama' executable was found in PATH or standard locations. "
            "Install Ollama (e.g. 'brew install ollama' or https://ollama.com/download) and pull 'bonsai-2'.",
        )

    proc = subprocess.Popen(
        [ollama_bin, "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False, None, f"'ollama serve' exited unexpectedly with code {proc.returncode}."
        ok, msg = check_ollama_connection(base_url=base_url, model=model)
        if ok:
            return True, proc, msg
        time.sleep(0.5)

    proc.terminate()
    return False, None, f"Timed out waiting {startup_timeout:.0f}s for 'ollama serve' to become ready."


def create_ollama_llm(
    model: str = "bonsai-2",
    base_url: str = "http://localhost:11434",
    temperature: float = 0.0,
    reasoning: bool = False,
    num_ctx: int = 4096,
) -> ChatOllama:
    """Create a configured ChatOllama instance."""
    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=temperature,
        reasoning=reasoning,
        num_ctx=num_ctx,
    )


def extract_json_from_text(text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM response string."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))

    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        return json.loads(brace_match.group(0))

    raise ValueError(f"No JSON object found in model output: {text[:200]!r}")


def invoke_structured(
    llm: BaseChatModel,
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
) -> T:
    """Invoke a chat model and parse output into a Pydantic schema.

    Uses LangChain's `with_structured_output(..., include_raw=True)` first so
    that if schema parsing fails on a returned message, JSON can be extracted
    from the raw response without making a second LLM call. Falls back to
    prompted JSON extraction only when structured output is unsupported or fails
    to produce a parseable response.
    """
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    try:
        structured_llm = llm.with_structured_output(schema, include_raw=True)
        result = structured_llm.invoke(messages)
        if isinstance(result, schema):
            logger.debug("invoke_structured(%s): succeeded via with_structured_output.", schema.__name__)
            return result
        if isinstance(result, dict):
            if "parsed" in result or "raw" in result:
                parsed = result.get("parsed")
                if isinstance(parsed, schema):
                    logger.debug("invoke_structured(%s): succeeded via with_structured_output.", schema.__name__)
                    return parsed
                if isinstance(parsed, dict):
                    logger.debug("invoke_structured(%s): succeeded via with_structured_output.", schema.__name__)
                    return schema.model_validate(parsed)
                raw = result.get("raw")
                if raw is not None:
                    raw_content = raw.content if hasattr(raw, "content") else raw
                    content_str = raw_content if isinstance(raw_content, str) else str(raw_content)
                    if content_str.strip():
                        logger.debug(
                            "invoke_structured(%s): parsed JSON from raw response of with_structured_output.",
                            schema.__name__,
                        )
                        return schema.model_validate(extract_json_from_text(content_str))
            else:
                logger.debug("invoke_structured(%s): succeeded via with_structured_output.", schema.__name__)
                return schema.model_validate(result)
    except Exception as exc:
        logger.debug(
            "invoke_structured(%s): with_structured_output unavailable/failed (%s: %s); falling back to prompted JSON.",
            schema.__name__,
            type(exc).__name__,
            exc,
        )

    json_schema_hint = json.dumps(schema.model_json_schema(), indent=2)
    fallback_messages = [
        SystemMessage(
            content=(
                f"{system_prompt}\n\n"
                "Return ONLY a valid JSON object matching this JSON Schema. "
                "Do not include markdown commentary outside the JSON.\n"
                f"{json_schema_hint}"
            )
        ),
        HumanMessage(content=user_prompt),
    ]
    response = llm.invoke(fallback_messages)
    content = response.content if isinstance(response.content, str) else str(response.content)
    data = extract_json_from_text(content)
    logger.debug("invoke_structured(%s): succeeded via prompted JSON fallback.", schema.__name__)
    return schema.model_validate(data)


def parse_flexible_date(value: Any) -> date | None:
    """Parse common date representations into a Python date."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"nan", "nat", "none", "null", "-"}:
        return None
    for fmt in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%m/%d/%Y",
        "%m-%d-%Y",
        "%b %d, %Y",
        "%B %d, %Y",
        "%d %b %Y",
        "%d %B %Y",
    ):
        try:
            return datetime.strptime(text[:20], fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def parse_flexible_amount(value: Any) -> float | None:
    """Parse currency strings like '$1,234.56', '1.234,56 €', '(500.00)', or '-42,10' into float."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if value != value:  # NaN check
            return None
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "-", ""}:
        return None
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    cleaned = re.sub(r"[^\d.,\-+]", "", text)
    if not cleaned or cleaned in {"-", "+", ".", ","}:
        return None

    # Normalize European vs US decimal/thousands separators
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            # European: 1.234,56 -> 1234.56
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            # US: 1,234.56 -> 1234.56
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts) == 2 and len(parts[1]) <= 2:
            # Decimal comma: 19,00 -> 19.00
            cleaned = cleaned.replace(",", ".")
        else:
            # Thousands comma: 1,234 -> 1234
            cleaned = cleaned.replace(",", "")

    try:
        amount = float(cleaned)
        return -abs(amount) if negative else amount
    except ValueError:
        return None
