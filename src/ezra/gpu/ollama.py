import json
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

MIB = 1024 * 1024
TIMEOUT = 5


def api_root(base_url: str) -> str:
    """Ollama's native API root from the OpenAI-compatible base URL."""
    root = base_url.rstrip("/")
    return root[: -len("/v1")] if root.endswith("/v1") else root


def full_name(model: str) -> str:
    return model if ":" in model else f"{model}:latest"


def request(root: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Any:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        root + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as response:
        return json.loads(response.read() or b"{}")


def loaded_models(root: str) -> Dict[str, int]:
    """Loaded model name -> VRAM in MiB. Empty when Ollama cannot be reached."""
    try:
        models = request(root, "/api/ps").get("models", [])
    except (OSError, ValueError, urllib.error.URLError):
        return {}
    return {m["name"]: m.get("size_vram", 0) // MIB for m in models}


def model_size_mib(root: str, model: str) -> Optional[int]:
    """Size of the model's weights on disk, or None if unknown."""
    try:
        models = request(root, "/api/tags").get("models", [])
    except (OSError, ValueError, urllib.error.URLError):
        return None
    for m in models:
        if m["name"] == full_name(model):
            return m.get("size", 0) // MIB
    return None


def unload(root: str, model: str) -> bool:
    # Embedding models reject /api/generate, so fall back to /api/embed.
    for path, payload in (
        ("/api/generate", {"model": model, "keep_alive": 0}),
        ("/api/embed", {"model": model, "input": [], "keep_alive": 0}),
    ):
        try:
            request(root, path, payload)
            return True
        except (OSError, ValueError, urllib.error.URLError):
            continue
    return False
