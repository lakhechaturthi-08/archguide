"""HTTPS client for xAI's long-context API (https://api.x.ai/v1)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from archguide.config import DEFAULT_BASE_URL, DEFAULT_MAX_OUTPUT_TOKENS

EndpointKind = Literal["chat", "responses"]
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_MAX_TOKENIZE_CHARS = 350_000


class XAIAPIError(RuntimeError):
    """Raised when an xAI API request fails."""

    def __init__(self, status_code: int, message: str, response_body: str = "") -> None:
        self.status_code = status_code
        self.message = message
        self.response_body = response_body
        super().__init__(f"xAI API error ({status_code}): {message}")


@dataclass(frozen=True)
class ChatCompletionResult:
    """Normalized response returned by either /v1/chat/completions or /v1/responses."""

    content: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


TransportFn = Callable[[urllib.request.Request, float], tuple[int, dict[str, str], bytes]]


def _default_transport(request: urllib.request.Request, timeout: float) -> tuple[int, dict[str, str], bytes]:
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, headers, resp.read()


def _extract_error_message(raw_body: bytes) -> tuple[str, str]:
    text = raw_body.decode("utf-8", errors="replace").strip()
    if not text:
        return "Empty error response", ""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text[:400], text

    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"]), text
        if isinstance(err, str):
            return err, text
        if parsed.get("message"):
            return str(parsed["message"]), text
    return text[:400], text


def _chunk_text_for_tokenize(text: str, max_chars: int = _MAX_TOKENIZE_CHARS) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            nl = text.rfind("\n", start, end)
            if nl > start:
                end = nl + 1
        chunks.append(text[start:end])
        start = end
    return chunks


def _parse_chat_completion_response(data: dict[str, Any], fallback_model: str) -> ChatCompletionResult:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise XAIAPIError(502, "Unexpected xAI response: missing 'choices' list.")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        # Join multi-part text content blocks if returned in structured form.
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in {"text", "output_text"}
        )
    if not isinstance(content, str) or not content.strip():
        raise XAIAPIError(502, "xAI returned empty completion content.")

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    prompt_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    return ChatCompletionResult(
        content=content,
        model=str(data.get("model") or fallback_model),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        total_tokens=usage.get("total_tokens"),
        cached_tokens=prompt_details.get("cached_tokens"),
        raw=data,
    )


def _parse_responses_api_response(data: dict[str, Any], fallback_model: str) -> ChatCompletionResult:
    output_text = data.get("output_text")
    text_parts: list[str] = [output_text] if isinstance(output_text, str) and output_text else []

    if not text_parts:
        output_items = data.get("output")
        if isinstance(output_items, list):
            for item in output_items:
                if not isinstance(item, dict) or item.get("type") != "message":
                    continue
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("type") in {"output_text", "text"}:
                        txt = part.get("text")
                        if isinstance(txt, str):
                            text_parts.append(txt)

    combined = "".join(text_parts)
    if not combined.strip():
        raise XAIAPIError(502, "xAI Responses API returned empty output text.")

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    input_details = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), dict) else {}
    return ChatCompletionResult(
        content=combined,
        model=str(data.get("model") or fallback_model),
        prompt_tokens=usage.get("input_tokens"),
        completion_tokens=usage.get("output_tokens"),
        total_tokens=usage.get("total_tokens"),
        cached_tokens=input_details.get("cached_tokens"),
        raw=data,
    )


class XAIClient:
    """Minimal dependency-free HTTPS client for https://api.x.ai/v1."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 300.0,
        max_retries: int = 2,
        transport: TransportFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        clean_key = api_key.strip()
        if not clean_key:
            raise ValueError("xAI API key must not be empty.")
        self.api_key = clean_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self._transport = transport or _default_transport
        self._sleep = sleep_fn

    def _post_json(self, path: str, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "archguide/0.1.0",
        }
        req_timeout = self.timeout if timeout is None else timeout

        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                status, _resp_headers, raw_bytes = self._transport(request, req_timeout)
                if status >= 400:
                    msg, raw_text = _extract_error_message(raw_bytes)
                    if status in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                        self._sleep(float(2**attempt))
                        continue
                    raise XAIAPIError(status, msg, raw_text)
                try:
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise XAIAPIError(502, f"Invalid JSON response from xAI: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise XAIAPIError(502, "Expected JSON object from xAI API.")
                return parsed
            except urllib.error.HTTPError as exc:
                raw_err = exc.read()
                msg, raw_text = _extract_error_message(raw_err)
                if exc.code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else float(2**attempt)
                    self._sleep(delay)
                    continue
                raise XAIAPIError(exc.code, msg, raw_text) from exc
            except urllib.error.URLError as exc:
                if attempt < self.max_retries:
                    self._sleep(float(2**attempt))
                    continue
                raise XAIAPIError(0, f"Network error reaching {url}: {exc.reason}") from exc

        raise XAIAPIError(0, f"Exhausted retries reaching {url}")

    def tokenize_text(self, text: str, model: str) -> int:
        """Count exact tokens using xAI's POST /v1/tokenize-text endpoint."""
        if not text:
            return 0
        total = 0
        for chunk in _chunk_text_for_tokenize(text):
            data = self._post_json("tokenize-text", {"model": model, "text": chunk}, timeout=60.0)
            token_ids = data.get("token_ids")
            if not isinstance(token_ids, list):
                raise XAIAPIError(502, "Unexpected /tokenize-text response: missing 'token_ids' list.")
            total += len(token_ids)
        return total

    def generate_architecture(
        self,
        messages: list[dict[str, str]],
        model: str,
        endpoint: EndpointKind = "chat",
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        temperature: float = 0.2,
    ) -> ChatCompletionResult:
        """Call xAI's /v1/chat/completions or /v1/responses endpoint to generate ARCHITECTURE.md."""
        if endpoint == "responses":
            payload: dict[str, Any] = {
                "model": model,
                "input": messages,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
            data = self._post_json("responses", payload)
            return _parse_responses_api_response(data, fallback_model=model)

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_output_tokens,
        }
        data = self._post_json("chat/completions", payload)
        return _parse_chat_completion_response(data, fallback_model=model)
