"""
StormSafe build_index.py
Builds a semantic retrieval index from disaster-preparedness .txt files.

Usage:
    python build_index.py

Expected folder:
    data/raw/*.txt

Generated files:
    index/stormsafe.faiss        # if faiss is installed
    index/stormsafe_embeddings.npy
    index/metadata.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data/raw")
INDEX_DIR = Path("index")
MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE_WORDS = 180
CHUNK_OVERLAP_WORDS = 45


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> List[str]:
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def load_documents() -> List[Dict[str, str]]:
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Missing folder: {DATA_DIR}. Create data/raw and place your StormSafe .txt corpus files inside it."
        )

    txt_files = sorted(DATA_DIR.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(
            f"No .txt files found in {DATA_DIR}. Add files such as emergency_kit.txt and evacuation_guide.txt."
        )

    records: List[Dict[str, str]] = []
    for path in txt_files:
        text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            records.append(
                {
                    "chunk_id": f"{path.stem}_{i:03d}",
                    "source_file": path.name,
                    "chunk_index": i,
                    "text": chunk,
                }
            )
    return records


def main() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    records = load_documents()

    print(f"Loaded {len(records)} chunks from {DATA_DIR}")
    print(f"Embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)
    texts = [r["text"] for r in records]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    np.save(INDEX_DIR / "stormsafe_embeddings.npy", embeddings)
    (INDEX_DIR / "metadata.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    try:
        import faiss  # type: ignore

        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)
        faiss.write_index(index, str(INDEX_DIR / "stormsafe.faiss"))
        print("Saved FAISS index: index/stormsafe.faiss")
    except Exception as exc:  # pragma: no cover
        print("FAISS was not available, so only the NumPy fallback index was saved.")
        print(f"FAISS message: {exc}")

    print("Saved embeddings: index/stormsafe_embeddings.npy")
    print("Saved metadata: index/metadata.json")
    print("Index build complete.")


if __name__ == "__main__":
    main()
