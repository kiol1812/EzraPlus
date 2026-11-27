import os
from dataclasses import dataclass

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
# Built per machine from deploy/ollama/Modelfile.{dev,lab}.
DEFAULT_MODEL = "ezra"
DEFAULT_EMBEDDING_MODEL = "embeddinggemma"
# Ollama ignores the key, but the OpenAI client requires a non-empty one.
DEFAULT_API_KEY = "ollama"


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    api_key: str = DEFAULT_API_KEY
    temperature: float = 0.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            base_url=os.getenv("EZRA_BASE_URL", DEFAULT_BASE_URL),
            model=os.getenv("EZRA_MODEL", DEFAULT_MODEL),
            embedding_model=os.getenv("EZRA_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            api_key=os.getenv("EZRA_API_KEY", DEFAULT_API_KEY),
            temperature=float(os.getenv("EZRA_TEMPERATURE", "0")),
        )
