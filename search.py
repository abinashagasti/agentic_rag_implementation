"""Search functions: find_papers (coarse) and search_chunks (fine).

Plain RAG calls search_chunks once, without filters. The agent can call both
repeatedly: first find the right papers, then search inside them.
"""

from build_index import CHUNK_COLLECTION, embed_query, get_client
from paper_index import PAPER_COLLECTION


def find_papers(query: str, top_k: int = 3) -> list[dict]:
    """Return the top_k papers whose description best matches the query."""
    collection = get_client().get_collection(PAPER_COLLECTION, embedding_function=None)
    result = collection.query(query_embeddings=[embed_query(query)], n_results=top_k)
    return [
        {"paper_id": paper_id, "score": 1 - distance, **metadata}
        for paper_id, distance, metadata in zip(
            result["ids"][0], result["distances"][0], result["metadatas"][0]
        )
    ]


def search_chunks(query: str, top_k: int = 5, paper_id: str = "",
                  section_ids: list[str] | None = None) -> list[dict]:
    """Return the top_k chunks closest in meaning to the query, best first.

    The search can be limited to one paper, and to some of its sections.
    """
    conditions = []
    if paper_id:
        conditions.append({"paper_id": paper_id})
    if section_ids:
        conditions.append({"section_id": {"$in": section_ids}})

    # Chroma takes one condition directly, but several must be wrapped in "$and".
    if not conditions:
        where = None
    elif len(conditions) == 1:
        where = conditions[0]
    else:
        where = {"$and": conditions}

    collection = get_client().get_collection(CHUNK_COLLECTION, embedding_function=None)
    result = collection.query(
        query_embeddings=[embed_query(query)], n_results=top_k, where=where
    )
    # Chroma answers a list of queries; we sent one, so take the first of each.
    return [
        {"chunk_id": chunk_id, "text": text, "score": 1 - distance, **metadata}
        for chunk_id, text, distance, metadata in zip(
            result["ids"][0], result["documents"][0],
            result["distances"][0], result["metadatas"][0],
        )
    ]


def get_chunk_with_neighbours(chunk_id: str) -> list[dict]:
    """Return a chunk and the ones before and after it, in reading order.

    This follows the stored links instead of searching. An unknown ID gives [].
    """
    collection = get_client().get_collection(CHUNK_COLLECTION, embedding_function=None)

    def fetch(ids):
        result = collection.get(ids=ids)
        return {
            id_: {"chunk_id": id_, "text": text, **metadata}
            for id_, text, metadata in zip(result["ids"], result["documents"], result["metadatas"])
        }

    found = fetch([chunk_id])
    if not found:
        return []
    chunk = found[chunk_id]
    wanted = [id_ for id_ in (chunk["prev_id"], chunk_id, chunk["next_id"]) if id_]
    chunks = fetch(wanted)
    return [chunks[id_] for id_ in wanted]
