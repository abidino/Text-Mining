import time
from typing import Optional

import requests


class LlmConnector:
    """HTTP connector for communicating with LLM APIs.
    Supports two providers:
      - "ollama": Ollama native API (/api/generate)
      - "openai": OpenAI-compatible API (/v1/chat/completions) — works with proxies
    Includes retry logic with exponential backoff."""

    def __init__(self, baseUrl: str, modelName: str, provider: str = "ollama", timeout: int = 120, maxRetries: int = 3):
        self.baseUrl = baseUrl.rstrip("/")
        self.modelName = modelName
        self.provider = provider
        self.timeout = timeout
        self.maxRetries = maxRetries

    def healthCheck(self) -> bool:
        try:
            if self.provider == "ollama":
                response = requests.get(f"{self.baseUrl}/api/tags", timeout=10)
            else:
                response = requests.get(f"{self.baseUrl}/v1/models", timeout=10)
            return response.status_code == 200
        except requests.RequestException:
            return False

    def generate(self, prompt: str, temperature: float = 0.7) -> Optional[str]:
        for attemptNumber in range(self.maxRetries):
            try:
                if self.provider == "ollama":
                    responseText = self.callOllama(prompt, temperature)
                else:
                    responseText = self.callOpenAiCompatible(prompt, temperature)
                return responseText
            except requests.RequestException as exception:
                waitSeconds = 2 ** attemptNumber * 5
                print(f"    [ERROR] LLM call failed (attempt {attemptNumber + 1}/{self.maxRetries}): {exception}")
                if attemptNumber < self.maxRetries - 1:
                    print(f"    [RETRY] Waiting {waitSeconds}s...")
                    time.sleep(waitSeconds)
        return None

    def callOllama(self, prompt: str, temperature: float) -> Optional[str]:
        response = requests.post(
            f"{self.baseUrl}/api/generate",
            json={
                "model": self.modelName,
                "prompt": prompt,
                "stream": False,
                "temperature": temperature,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()

    def callOpenAiCompatible(self, prompt: str, temperature: float) -> Optional[str]:
        response = requests.post(
            f"{self.baseUrl}/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            json={
                "model": self.modelName,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "temperature": temperature,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "").strip()
        return None
