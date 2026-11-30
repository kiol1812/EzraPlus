import os
from dataclasses import dataclass
from typing import Optional

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
# Built per machine from deploy/ollama/Modelfile.{dev,lab}.
DEFAULT_MODEL = "ezra"
DEFAULT_EMBEDDING_MODEL = "embeddinggemma"
# Ollama ignores the key, but the OpenAI client requires a non-empty one.
DEFAULT_API_KEY = "ollama"
# Used when neither EZRA_CONTEXT_TOKENS nor the model's num_ctx says otherwise.
DEFAULT_CONTEXT_TOKENS = 4096
MIN_CONTEXT_TOKENS = 2048


def context_from_env() -> Optional[int]:
    value = os.getenv("EZRA_CONTEXT_TOKENS")
    if not value:
        return None
    try:
        tokens = int(value)
    except ValueError:
        tokens = 0
    if tokens < MIN_CONTEXT_TOKENS:
        raise ValueError(
            f"EZRA_CONTEXT_TOKENS must be a number of at least {MIN_CONTEXT_TOKENS}."
        )
    return tokens


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    api_key: str = DEFAULT_API_KEY
    temperature: float = 0.0
    context_tokens: Optional[int] = None

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            base_url=os.getenv("EZRA_BASE_URL", DEFAULT_BASE_URL),
            model=os.getenv("EZRA_MODEL", DEFAULT_MODEL),
            embedding_model=os.getenv("EZRA_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            api_key=os.getenv("EZRA_API_KEY", DEFAULT_API_KEY),
            temperature=float(os.getenv("EZRA_TEMPERATURE", "0")),
            context_tokens=context_from_env(),
        )
