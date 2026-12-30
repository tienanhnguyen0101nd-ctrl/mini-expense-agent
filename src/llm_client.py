"""Wrapper gọi LLM API chuẩn OpenAI và MockLLMClient chạy test offline."""

from __future__ import annotations

import copy
import os
from abc import ABC, abstractmethod
from typing import Any, Callable

from dotenv import load_dotenv

NormalizedResponse = dict[str, Any]


def normalize_response(raw: dict[str, Any]) -> NormalizedResponse:
    """Chuẩn hóa phản hồi từ LLM về đúng cấu trúc nội bộ."""
    tool_calls: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw.get("tool_calls") or [], start=1):
        normalized_tc: dict[str, Any] = {
            "id": str(tc.get("id") or f"call_{idx}"),
            "name": str(tc.get("name") or ""),
            "arguments": str(
                tc.get("arguments") if tc.get("arguments") is not None else "{}"
            ),
        }
        # Giữ lại extra_content (vd: google.thought_signature của Gemini 3.x) nếu có
        if tc.get("extra_content"):
            normalized_tc["extra_content"] = tc["extra_content"]
        tool_calls.append(normalized_tc)

    usage_raw = raw.get("usage") or {}
    prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
    completion_tokens = int(usage_raw.get("completion_tokens") or 0)
    total_tokens = int(
        usage_raw.get("total_tokens") or (prompt_tokens + completion_tokens)
    )

    return {
        "content": raw.get("content"),
        "tool_calls": tool_calls,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    }


def has_configured_api_key() -> bool:
    """Kiểm tra nhanh biến LLM_API_KEY đã được cấu hình hợp lệ trong môi trường/.env chưa."""
    load_dotenv()
    api_key = (os.getenv("LLM_API_KEY") or "").strip()
    return bool(api_key and api_key != "your_api_key_here")


class BaseLLMClient(ABC):
    """Giao diện chung cho mọi LLM client."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> NormalizedResponse:
        """Gửi mảng messages (+ tùy chọn tools) và nhận về dict đã chuẩn hóa."""


class OpenAICompatibleClient(BaseLLMClient):
    """Client dùng thư viện openai tương thích OpenAI, Gemini, Hugging Face Router."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        load_dotenv()
        self.api_key = (api_key or os.getenv("LLM_API_KEY") or "").strip()
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or "").strip() or None
        self.model = (model or os.getenv("LLM_MODEL") or "gpt-4o-mini").strip()

        if not self.api_key or self.api_key == "your_api_key_here":
            raise ValueError(
                "Thiếu LLM_API_KEY! Hãy sao chép .env.example thành .env và điền API key thật."
            )

        from openai import OpenAI

        client_kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        self._client = OpenAI(**client_kwargs)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> NormalizedResponse:
        """Gọi Chat Completions API và chuẩn hóa kết quả trả về."""
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        # Không truyền tools=None trực tiếp để tránh lỗi 400 trên một số endpoint tương thích OpenAI
        if tools:
            request_kwargs["tools"] = tools

        completion = self._client.chat.completions.create(**request_kwargs)
        message = completion.choices[0].message

        tool_calls: list[dict[str, Any]] = []
        if getattr(message, "tool_calls", None):
            for tc in message.tool_calls:
                tc_item: dict[str, Any] = {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                }
                dumped = tc.model_dump(exclude_none=True) if hasattr(tc, "model_dump") else {}
                extra_content = dumped.get("extra_content") or (
                    getattr(tc, "model_extra", None) or {}
                ).get("extra_content")
                if extra_content:
                    tc_item["extra_content"] = extra_content
                tool_calls.append(tc_item)

        usage_obj = getattr(completion, "usage", None)
        usage = {
            "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
        }

        return normalize_response(
            {
                "content": message.content,
                "tool_calls": tool_calls,
                "usage": usage,
            }
        )


ScriptedStep = dict[str, Any] | Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], dict[str, Any]]


class MockLLMClient(BaseLLMClient):
    """Client giả lập theo kịch bản để chạy demo offline và pytest không cần API key."""

    def __init__(self, responses: list[ScriptedStep]) -> None:
        self._responses = list(responses)
        self._index = 0
        self.call_history: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> NormalizedResponse:
        self.call_history.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
            }
        )
        if self._index >= len(self._responses):
            raise RuntimeError(
                f"MockLLMClient đã hết kịch bản trả lời ở lần gọi thứ {self._index + 1}."
            )
        step = self._responses[self._index]
        self._index += 1
        raw = step(messages, tools) if callable(step) else step
        return normalize_response(raw)
