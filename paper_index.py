"""Step 4 (offline): build the paper index, the coarse level of the search.

    data/parsed/<paper_id>.json  ->  data/keywords.json  ->  data/chroma/ ("papers")

The chunk index has 216 entries that each describe a small part of a paper. This
index has one entry per paper that describes all of it: title, abstract and
LLM-generated keywords. It answers "which papers should I look in?".

Why keywords? An abstract does not mention everything, and authors use different
words for the same idea ("evader", "attacker"). The keywords add those terms.

Run:  uv run paper_index.py   (after parse.py)
"""

import json
from pathlib import Path

from build_index import embed_texts, save_collection
from llm import get_llm

PARSED_DIR = Path("data/parsed")
KEYWORDS_PATH = Path("data/keywords.json")
PAPER_COLLECTION = "papers"

KEYWORD_PROMPT = """List 10 keywords that would help someone find this paper.

Cover the problem, the methods, the assumptions and the application. Use the
paper's own terms, and add a common synonym where other authors use another word.
Only include what the paper is really about, not topics it mentions in passing.

Reply with the keywords only, separated by commas.

{overview}"""


def get_abstract(paper: dict) -> str:
    return next(s["text"] for s in paper["sections"] if s["section_id"] == "Abstract")


def make_overview(paper: dict, words_per_section: int = 40) -> str:
    """Summarise a paper by its title, abstract and the start of every section.

    This shows the LLM what the whole paper covers for a fraction of the tokens.
    """
    openings = [
        f"{s['path']}: {' '.join(s['text'].split()[:words_per_section])}..."
        for s in paper["sections"] if s["section_id"] != "Abstract"
    ]
    return f"Title: {paper['title']}\n\nAbstract: {get_abstract(paper)}\n\n" + "\n".join(openings)


def load_keywords(papers: list[dict]) -> dict[str, list[str]]:
    """Return keywords per paper, asking the LLM only for papers not done before.

    The results are saved after every paper. To regenerate them, delete the file.
    """
    cache = json.loads(KEYWORDS_PATH.read_text()) if KEYWORDS_PATH.exists() else {}
    for paper in papers:
        if paper["paper_id"] not in cache:
            print(f"Asking the LLM for keywords: {paper['paper_id']}")
            reply = get_llm().invoke(KEYWORD_PROMPT.format(overview=make_overview(paper)))
            cache[paper["paper_id"]] = [k.strip(" .\n") for k in reply.content.split(",") if k.strip()]
            KEYWORDS_PATH.write_text(json.dumps(cache, indent=2, ensure_ascii=False))
    return cache


def main() -> None:
    papers = [json.loads(path.read_text()) for path in sorted(PARSED_DIR.glob("*.json"))]
    keywords = {pid: ", ".join(words) for pid, words in load_keywords(papers).items()}

    descriptions = [
        f"{p['paper_id']}: {p['title']}\n{get_abstract(p)}\nKeywords: {keywords[p['paper_id']]}"
        for p in papers
    ]
    save_collection(
        PAPER_COLLECTION,
        ids=[p["paper_id"] for p in papers],
        embeddings=embed_texts(descriptions),
        documents=descriptions,
        metadatas=[{"title": p["title"], "keywords": keywords[p["paper_id"]]} for p in papers],
    )


if __name__ == "__main__":
    main()
