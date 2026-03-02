import os
import httpx
import asyncio
import json
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

class OpenRouterClient:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY must be set in environment or provided.")
        self.base_url = "https://openrouter.ai/api/v1"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://github.com/andkamau/positional-bias-evals",
            "X-Title": "LLM Positional Bias Evaluation",
            "Content-Type": "application/json"
        }

    async def generate_completion(self, model: str, prompt: str, temperature: float = 0.7) -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=300.0) as client:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "response_format": {"type": "json_object"}
            }
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload
            )
            response.raise_for_status()
            return response.json()

    async def get_model_pricing(self, model: str) -> Dict[str, Any]:
        # Fetching specific model metadata is a bit complex on OpenRouter via one call
        # but for dry-run we can assume some defaults or fetch the whole list
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{self.base_url}/models", headers=self.headers)
            response.raise_for_status()
            models = response.json().get("data", [])
            for m in models:
                if m["id"] == model:
                    return {
                        "prompt": float(m.get("pricing", {}).get("prompt", 0)),
                        "completion": float(m.get("pricing", {}).get("completion", 0))
                    }
        return {"prompt": 0, "completion": 0}
