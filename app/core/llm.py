import logging

import httpx

from app.core.config import settings

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS = [
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
]
OLLAMA_URL = "http://localhost:11434/api/generate"

logger = logging.getLogger(__name__)


def check_response(response: httpx.Response, name: str) -> None:
    if response.is_error:
        raise RuntimeError(f"{name} error {response.status_code}: {response.text}")


def generate_openrouter(prompt: str) -> str:
    if not settings.OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is missing from .env")

    response = httpx.post(
        OPENROUTER_URL,
        headers={"Authorization": f"Bearer {settings.OPENROUTER_API_KEY}"},
        json={
            "models": OPENROUTER_MODELS,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        },
        timeout=60,
    )
    check_response(response, "OpenRouter")

    data = response.json()
    if "choices" not in data:
        raise RuntimeError(f"OpenRouter error: {data.get('error', data)}")

    content = data["choices"][0]["message"]["content"]
    if not content:
        raise RuntimeError("OpenRouter returned an empty answer")
    logger.warning("Answered by %s", data.get("model"))
    return content.strip()


def generate_local(prompt: str) -> str:
    response = httpx.post(
        OLLAMA_URL,
        json={
            "model": settings.LOCAL_LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 4096},
        },
        timeout=300,
    )
    check_response(response, "Ollama")
    return response.json()["response"].strip()


def generate(prompt: str, provider: str = "auto") -> str:
    if provider == "local":
        return generate_local(prompt)
    if provider == "openrouter":
        return generate_openrouter(prompt)
    if provider != "auto":
        raise ValueError(f"unknown provider: {provider}")

    try:
        return generate_openrouter(prompt)
    except (httpx.HTTPError, RuntimeError, ValueError) as error:
        logger.warning("OpenRouter failed (%s), using the local model", error)
        return generate_local(prompt)
