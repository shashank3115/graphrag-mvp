from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod


class LLMClient(ABC):
    @abstractmethod
    def complete(self, prompt: str, system: str | None = None) -> str:
        raise NotImplementedError


class OfflineLLM(LLMClient):
    def complete(self, prompt: str, system: str | None = None) -> str:
        return json.dumps({"message": "offline"})


class OpenAICompatibleLLM(LLMClient):
    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str | None = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for llm=openai")

    def complete(self, prompt: str, system: str | None = None) -> str:
        payload = {
            "model": self.model,
            "input": [
                *([{"role": "system", "content": [{"type": "input_text", "text": system}]}] if system else []),
                {"role": "user", "content": [{"type": "input_text", "text": prompt}]},
            ],
        }
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url=f"{self.base_url}/responses",
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"OpenAI API error: {error.code} {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Network error calling OpenAI API: {error}") from error

        output_text = []
        for item in body.get("output", []):
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    output_text.append(content.get("text", ""))
        return "\n".join(output_text).strip()


def get_openai_env_status() -> dict[str, str]:
    api_key = os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    return {
        "api_key_present": "yes" if bool(api_key) else "no",
        "api_key_preview": f"{api_key[:7]}..." if api_key else "",
        "base_url": base_url,
        "model": model,
    }


def classify_llm_error(error: Exception) -> str:
    message = str(error).lower()
    if "insufficient_quota" in message or "quota" in message or "429" in message:
        return "quota"
    if "network error" in message or "urlopen error" in message or "forbidden by its access permissions" in message:
        return "network"
    if "401" in message or "403" in message or "api key" in message:
        return "auth"
    return "unknown"


def build_llm(name: str) -> LLMClient | None:
    if name == "none":
        return None
    if name == "offline":
        return OfflineLLM()
    if name == "openai":
        return OpenAICompatibleLLM()
    raise ValueError(f"Unknown llm mode: {name}")
