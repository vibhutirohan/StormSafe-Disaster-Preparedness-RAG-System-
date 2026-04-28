"""Shared retrieval utilities for StormSafe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_DIR = Path("index")
MODEL_NAME = "BAAI/bge-small-en-v1.5"


class StormSafeRetriever:
    def __init__(self, index_dir: Path = INDEX_DIR, model_name: str = MODEL_NAME):
        self.index_dir = Path(index_dir)
        metadata_path = self.index_dir / "metadata.json"
        embedding_path = self.index_dir / "stormsafe_embeddings.npy"

        if not metadata_path.exists() or not embedding_path.exists():
            raise FileNotFoundError(
                "Index files are missing. Run `python build_index.py` first from the project root."
            )

        self.metadata: List[Dict[str, str]] = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.embeddings = np.load(embedding_path).astype("float32")
        self.model = SentenceTransformer(model_name)
        self.faiss_index = None

        faiss_path = self.index_dir / "stormsafe.faiss"
        if faiss_path.exists():
            try:
                import faiss  # type: ignore

                self.faiss_index = faiss.read_index(str(faiss_path))
            except Exception:
                self.faiss_index = None

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, object]]:
        query_embedding = self.model.encode([query], normalize_embeddings=True)
        query_embedding = np.asarray(query_embedding, dtype="float32")

        if self.faiss_index is not None:
            scores, indices = self.faiss_index.search(query_embedding, top_k)
            raw_hits = list(zip(indices[0], scores[0]))
        else:
            scores = self.embeddings @ query_embedding[0]
            top_indices = np.argsort(-scores)[:top_k]
            raw_hits = [(idx, scores[idx]) for idx in top_indices]

        hits: List[Dict[str, object]] = []
        for idx, score in raw_hits:
            if idx < 0:
                continue
            record = dict(self.metadata[int(idx)])
            record["score"] = float(score)
            hits.append(record)
        return hits


def format_context(hits: List[Dict[str, object]]) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        source = h.get("source_file", "unknown")
        text = h.get("text", "")
        parts.append(f"[Source {i}: {source}]\n{text}")
    return "\n\n".join(parts)


def is_live_or_out_of_scope_question(question: str) -> bool:
    q = question.lower()
    live_terms = [
        "right now",
        "currently",
        "today",
        "tomorrow",
        "this week",
        "live",
        "forecast",
        "warning in",
        "watch in",
        "near me",
        "my area",
        "west haven",
    ]
    return any(term in q for term in live_terms)


def grounded_template_answer(question: str, hits: List[Dict[str, object]]) -> str:
    """Safe fallback answer used when local LLMs are not run."""
    if is_live_or_out_of_scope_question(question):
        return (
            "StormSafe cannot verify live alerts, current weather, or location-specific warnings because this "
            "prototype only uses a static disaster-preparedness document corpus. For current emergency alerts, "
            "check official local emergency management sources, the National Weather Service, or emergency broadcasts."
        )

    if not hits:
        return (
            "I could not find enough relevant information in the StormSafe corpus to answer this safely. "
            "Please consult official emergency management guidance."
        )

    # Use the top retrieved chunk as a concise extractive answer.
    top = str(hits[0].get("text", ""))
    sentences = [s.strip() for s in top.replace("\n", " ").split(".") if len(s.strip()) > 20]
    answer = ". ".join(sentences[:3]).strip()
    if answer:
        answer += "."
    else:
        answer = top[:600]

    sources = ", ".join(sorted({str(h.get("source_file", "unknown")) for h in hits[:3]}))
    return f"{answer}\n\nSources: {sources}"
