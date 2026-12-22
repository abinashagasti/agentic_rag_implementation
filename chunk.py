"""Step 2 (offline): split each section into chunks small enough to search.

    data/parsed/<paper_id>.json  ->  data/chunks.json

Every chunk is linked to the one before and after it in the same paper, so the
text around a search result can be fetched later.

Two rules:
  * A chunk never crosses a section boundary, so it has exactly one citation.
  * A chunk is made of whole paragraphs where possible, and whole sentences
    where a paragraph is too long.

Run:  uv run chunk.py   (after parse.py)
"""

import json
import re
from pathlib import Path

PARSED_DIR = Path("data/parsed")
CHUNKS_PATH = Path("data/chunks.json")

MAX_WORDS = 200  # big enough to hold an idea, small enough to be specific
MIN_WORDS = 40   # a shorter leftover is merged into the chunk before it


def word_count(text: str) -> int:
    return len(text.split())


def split_into_pieces(text: str) -> list[str]:
    """Split a section into paragraphs, and long paragraphs into sentences."""
    pieces = []
    for paragraph in text.split("\n\n"):
        if word_count(paragraph) <= MAX_WORDS:
            pieces.append(paragraph)
        else:
            pieces.extend(re.split(r"(?<=[.!?])\s+(?=[A-Z])", paragraph))
    return pieces


def chunk_text(text: str) -> list[str]:
    """Pack consecutive pieces together until the next one would not fit."""
    chunks = [[]]  # each chunk is a list of pieces
    for piece in split_into_pieces(text):
        size = sum(map(word_count, chunks[-1]))
        if chunks[-1] and size + word_count(piece) > MAX_WORDS:
            chunks.append([])
        chunks[-1].append(piece)

    # Avoid a tiny last chunk: it would have too little context to be useful.
    if len(chunks) > 1 and sum(map(word_count, chunks[-1])) < MIN_WORDS:
        leftover = chunks.pop()
        chunks[-1].extend(leftover)

    return ["\n".join(pieces) for pieces in chunks]


def chunk_paper(paper: dict) -> list[dict]:
    """Chunk every section, labelling each chunk with where it came from."""
    chunks = [
        {
            "chunk_id": f"{paper['paper_id']}/{section['section_id']}/{i}",
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "section_id": section["section_id"],
            "path": section["path"],
            "text": text,
        }
        for section in paper["sections"]
        for i, text in enumerate(chunk_text(section["text"]))
    ]
    link_neighbours(chunks)
    return chunks


def link_neighbours(chunks: list[dict]) -> None:
    """Add prev_id and next_id to each chunk of one paper, in reading order.

    Links may cross into the next section, because the text continues there. The
    first and last chunks get "" (Chroma metadata cannot store None).
    """
    ids = ["", *(c["chunk_id"] for c in chunks), ""]
    for i, chunk in enumerate(chunks, start=1):
        chunk["prev_id"], chunk["next_id"] = ids[i - 1], ids[i + 1]


def main() -> None:
    chunks = []
    for json_path in sorted(PARSED_DIR.glob("*.json")):
        paper_chunks = chunk_paper(json.loads(json_path.read_text()))
        chunks.extend(paper_chunks)
        print(f"{json_path.stem:<14} {len(paper_chunks):>3} chunks")

    CHUNKS_PATH.write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    print(f"{'total':<14} {len(chunks):>3} chunks -> {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
