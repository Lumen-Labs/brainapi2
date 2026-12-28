import threading
import time

import requests

from src.adapters.interfaces.embeddings import EmbeddingsClient
from src.config import config


def _ollama_embed_host(host: str | None) -> str:
    value = (host or "127.0.0.1").strip() or "127.0.0.1"
    if value in {"localhost", "::1"}:
        return "127.0.0.1"
    return value


class OllamaEmbeddingsClient(EmbeddingsClient):
    def __init__(self):
        self._lock = threading.BoundedSemaphore(4)
        host = _ollama_embed_host(config.ollama.host)
        self._url = f"http://{host}:{config.ollama.port}/api/embeddings"
        self.model = config.embeddings.local_model

    def embed_text(self, text: str) -> list[float]:
        last_exc: Exception | None = None
        for attempt in range(3):
            if not self._lock.acquire(timeout=35.0):
                raise TimeoutError("ollama embeddings lock timed out")
            try:
                response = requests.post(
                    self._url,
                    json={"model": self.model, "prompt": text},
                    timeout=(3.05, 30.0),
                )
                response.raise_for_status()
                payload = response.json()
                return list(payload["embedding"])
            except requests.HTTPError as exc:
                last_exc = exc
                status = int(getattr(exc.response, "status_code", 0) or 0)
                if status and status < 500:
                    raise
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_exc = exc
            finally:
                self._lock.release()
            if attempt < 2:
                time.sleep(0.4 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_text(text) for text in texts]


_embeddings_ollama_client = OllamaEmbeddingsClient()
