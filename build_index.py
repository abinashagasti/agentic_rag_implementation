"""Step 3 (offline): embed every chunk and store it in a Chroma database.

    data/chunks.json  ->  data/chroma/

An embedding is a vector that represents a text's meaning, so texts about the
same thing end up close together. Searching means embedding the question and
finding the nearest chunk vectors.

Chroma stores three things per chunk:
  * the embedding  - what we search by
  * the text       - what we give to the LLM
  * the metadata   - what we filter by and cite (paper, section)

Run:  uv run build_index.py   (after chunk.py)
"""

import json
from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("data/chunks.json")
CHROMA_DIR = Path("data/chroma")
CHUNK_COLLECTION = "chunks"

# Small, runs locally, and reads up to 512 tokens. (The popular
# all-MiniLM-L6-v2 stops at 256, which would cut off many of our chunks.)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# This model was trained with an instruction in front of questions only.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# --- Embedding ---------------------------------------------------------------

@lru_cache(maxsize=1)
def load_model() -> SentenceTransformer:
    """Load the model once and reuse it (it picks the Mac's GPU by itself)."""
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed the texts that will be searched."""
    return load_model().encode(texts, normalize_embeddings=True).tolist()


def embed_query(question: str) -> list[float]:
    """Embed a question, using the same model as the stored texts."""
    return load_model().encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()


# --- Database ----------------------------------------------------------------

def get_client():
    """Open the database folder on disk."""
    settings = chromadb.Settings(anonymized_telemetry=False)
    return chromadb.PersistentClient(path=str(CHROMA_DIR), settings=settings)


def save_collection(name: str, ids: list[str], embeddings: list[list[float]],
                    documents: list[str], metadatas: list[dict]) -> None:
    """Create a collection from scratch, so no outdated entries remain."""
    client = get_client()
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)

    collection = client.create_collection(
        name,
        embedding_function=None,                      # we embed the texts ourselves
        configuration={"hnsw": {"space": "cosine"}},  # compare by angle
    )
    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    print(f"Stored {collection.count()} entries in the '{name}' collection")


def main() -> None:
    chunks = json.loads(CHUNKS_PATH.read_text())

    # Embed each chunk together with its paper title and section heading: a chunk
    # often says "this strategy" without naming it, and these add the context.
    embeddings = embed_texts([f"{c['title']}\n{c['path']}\n{c['text']}" for c in chunks])

    metadata_fields = ("paper_id", "title", "section_id", "path", "prev_id", "next_id")
    save_collection(
        CHUNK_COLLECTION,
        ids=[c["chunk_id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[{field: c[field] for field in metadata_fields} for c in chunks],
    )


if __name__ == "__main__":
    main()
