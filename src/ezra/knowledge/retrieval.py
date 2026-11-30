import json
import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import openai

from ezra import labenv
from ezra.gpu import GpuGate
from ezra.llm import LLMClient

from .documents import Chunk, iter_documents, load_chunks

INDEX_VERSION = 2
# Weight of the dense score after min-max normalising both signals; tuned with
# evals/retrieval.py, where dense retrieval clearly beats bigram BM25.
DENSE_WEIGHT = 0.8
EMBED_BATCH = 32
TOKEN = re.compile(r"[a-z0-9_]+|[\u3400-\u4dbf\u4e00-\u9fff]+")


def default_index_path() -> Path:
    base = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
    return Path(os.getenv("EZRA_KNOWLEDGE_INDEX", base / "ezra" / "knowledge.json"))


def tokenize(text: str) -> List[str]:
    """Latin words as-is, CJK runs as overlapping character bigrams."""
    tokens: List[str] = []
    for match in TOKEN.finditer(text.lower()):
        word = match.group()
        if word.isascii() or len(word) == 1:
            tokens.append(word)
        else:
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


class BM25:
    def __init__(self, documents: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.freqs = [Counter(doc) for doc in documents]
        self.lengths = [len(doc) for doc in documents]
        self.average = sum(self.lengths) / len(documents) if documents else 0.0
        self.df = Counter(term for doc in documents for term in set(doc))
        self.n = len(documents)

    def scores(self, query: List[str]) -> List[float]:
        result = [0.0] * self.n
        for term in set(query):
            df = self.df.get(term)
            if not df:
                continue
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for i, freq in enumerate(self.freqs):
                tf = freq.get(term, 0)
                if tf:
                    norm = 1 - self.b + self.b * self.lengths[i] / (self.average or 1)
                    result[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return result


def normalize(vector: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def min_max(scores: List[float]) -> List[float]:
    low, high = min(scores), max(scores)
    if high <= low:
        return [0.0] * len(scores)
    return [(x - low) / (high - low) for x in scores]


def combine(sparse: List[float], dense: Optional[List[float]]) -> List[float]:
    if dense is None:
        return sparse
    return [
        DENSE_WEIGHT * d + (1 - DENSE_WEIGHT) * s
        for s, d in zip(min_max(sparse), min_max(dense))
    ]


def document_prompt(model: str, chunk: Chunk) -> str:
    if "embeddinggemma" in model:
        return f"title: {chunk.title} | text: {chunk.text}"
    return f"{chunk.title}\n{chunk.text}"


def query_prompt(model: str, query: str) -> str:
    if "embeddinggemma" in model:
        return f"task: search result | query: {query}"
    return query


@dataclass
class Hit:
    chunk: Chunk
    score: float


class KnowledgeBase:
    def __init__(
        self,
        llm: LLMClient,
        paths: List[Path],
        index_path: Path,
        gate: Optional[GpuGate] = None,
    ):
        self.llm = llm
        self.gate = gate
        self.paths = paths
        self.index_path = index_path
        self.chunks: List[Chunk] = []
        self.vectors: Optional[List[List[float]]] = None
        self.notice = ""
        self.save_error = ""
        self._bm25: Optional[BM25] = None

    @property
    def model(self) -> str:
        return self.llm.config.embedding_model

    def fingerprint(self) -> Dict[str, object]:
        """Source files and the lab.env values substituted into them."""
        files = {str(p): p.stat().st_mtime for p in iter_documents(self.paths)}
        return {"files": files, "lab_env": labenv.digest(labenv.load())}

    def stale_reason(self, data: dict) -> Optional[str]:
        """Why a saved index must be rebuilt, or None when it can be used."""
        if data.get("version") != INDEX_VERSION:
            return "it was built by another Ezra version"
        if data.get("embedding_model") != self.model:
            return f"it was built with {data.get('embedding_model')}, not {self.model}"
        if data.get("fingerprint") != self.fingerprint():
            return "the docs or lab.env changed after it was built"
        # An index without vectors is rebuilt so it upgrades once embeddings work.
        if not data.get("vectors"):
            return "it has no embeddings"
        return None

    def ensure_loaded(self) -> None:
        if self._bm25 is None:
            if not self._load():
                self.build()
            self._bm25 = BM25([tokenize(f"{c.title}\n{c.text}") for c in self.chunks])

    def _load(self) -> bool:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if self.stale_reason(data):
            return False
        self.chunks = [Chunk(**c) for c in data["chunks"]]
        self.vectors = data.get("vectors")
        return True

    def build(self) -> None:
        self.chunks = load_chunks(self.paths, labenv.load())
        self.vectors = self._embed_chunks()
        self._bm25 = None
        data = {
            "version": INDEX_VERSION,
            "embedding_model": self.model,
            "fingerprint": self.fingerprint(),
            "chunks": [asdict(c) for c in self.chunks],
            "vectors": self.vectors,
        }
        try:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            self.index_path.write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8"
            )
        except OSError as e:
            # A read-only shared index still works from memory for this session.
            self.save_error = f"Could not save the index to {self.index_path}: {e}"

    def gpu_busy(self) -> str:
        if self.gate is None:
            return ""
        reason = self.gate.check(self.model, "EZRA_EMBEDDING_VRAM_MIB")
        return f"GPU busy, using keyword search only. {reason}" if reason else ""

    def _embed_chunks(self) -> Optional[List[List[float]]]:
        busy = self.gpu_busy()
        if busy:
            self.notice = busy
            return None
        vectors: List[List[float]] = []
        try:
            for start in range(0, len(self.chunks), EMBED_BATCH):
                batch = self.chunks[start : start + EMBED_BATCH]
                embedded = self.llm.embed(
                    [document_prompt(self.model, c) for c in batch]
                )
                vectors.extend([round(x, 6) for x in normalize(v)] for v in embedded)
        except openai.OpenAIError as e:
            self.notice = (
                f"Embedding model unavailable, using keyword search only ({e})."
            )
            return None
        return vectors

    def search(self, query: str, top_k: int = 4) -> Tuple[List[Hit], str]:
        """Return the best chunks and a note about degraded search, if any."""
        self.ensure_loaded()
        if not self.chunks:
            return [], "The knowledge base is empty."

        sparse = self._bm25.scores(tokenize(query))
        dense, note = self.dense_scores(query)
        scores = combine(sparse, dense)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        best = [i for i in order[:top_k] if scores[i] > 0]
        return [Hit(self.chunks[i], scores[i]) for i in best], note

    def dense_scores(self, query: str) -> Tuple[Optional[List[float]], str]:
        if not self.vectors:
            return None, self.notice
        busy = self.gpu_busy()
        if busy:
            return None, busy
        try:
            q = normalize(self.llm.embed([query_prompt(self.model, query)])[0])
        except openai.OpenAIError as e:
            return None, f"Embedding model unavailable, used keyword search only ({e})."
        return [sum(a * b for a, b in zip(q, v)) for v in self.vectors], ""
