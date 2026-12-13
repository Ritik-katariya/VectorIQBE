import os
from typing import List, Optional
import httpx
from dotenv import load_dotenv

load_dotenv()

GEMINI_EMBED_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_EMBED_MODEL = "gemini-embedding-001"
MAX_BATCH_SIZE = 100


class GeminiEmbeddings:
    """Lightweight Gemini REST embeddings client (no local PyTorch/ML deps)."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
    ):
        self.model = model or os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBED_MODEL)
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Gemini API key not found. Set GEMINI_API_KEY in .env.")
        self.timeout = timeout

    def _model_path(self) -> str:
        return self.model if self.model.startswith("models/") else f"models/{self.model}"

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string via Gemini embedContent."""
        model_path = self._model_path()
        url = f"{GEMINI_EMBED_BASE_URL}/{model_path}:embedContent"
        payload = {
            "model": model_path,
            "content": {"parts": [{"text": text}]},
            "taskType": "RETRIEVAL_QUERY",
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, params={"key": self.api_key}, json=payload)
            resp.raise_for_status()
            return resp.json()["embedding"]["values"]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of document chunks via Gemini batchEmbedContents."""
        if not texts:
            return []
        model_path = self._model_path()
        url = f"{GEMINI_EMBED_BASE_URL}/{model_path}:batchEmbedContents"
        all_embeddings: List[List[float]] = []

        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), MAX_BATCH_SIZE):
                batch = texts[start : start + MAX_BATCH_SIZE]
                payload = {
                    "requests": [
                        {
                            "model": model_path,
                            "content": {"parts": [{"text": text}]},
                            "taskType": "RETRIEVAL_DOCUMENT",
                        }
                        for text in batch
                    ]
                }
                resp = client.post(url, params={"key": self.api_key}, json=payload)
                resp.raise_for_status()
                all_embeddings.extend(item["values"] for item in resp.json()["embeddings"])

        return all_embeddings
