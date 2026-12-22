"""Plain RAG: the baseline that the agent is compared against.

    question -> one search -> top 5 chunks -> LLM -> answer with citations

There are no decisions here: the search runs once, over all papers, using the
question exactly as written. If the right chunk is not in the top 5, the LLM
never sees it and has no way to look again.

Run:  uv run rag.py "your question"
"""

import re
import sys

from llm import get_llm
from search import search_chunks

TOP_K = 5

SYSTEM_PROMPT = """You are a research assistant who explains papers on pursuit-evasion games.

Write a clear answer that makes sense to someone who has not read the passages:
- Start with a direct answer to the question, in one or two sentences.
- Then explain it in your own words. Connect the ideas and say why they matter.
  Do not copy sentences or list disconnected facts.
- You may add general background knowledge to help the reader. Start such a
  sentence with "In general," and give it no citation.

Stay faithful to the papers:
- Anything you say about a specific paper must come from the passages and end
  with its source, exactly like this: [lee_2024, Section IV-B].
- If the passages do not cover part of the question, say what is missing. Never
  fill the gap with a guess about what a paper says.

Use plain text for a terminal: no LaTeX, no Markdown, no equations. Describe
formulas in words. At most 250 words."""

USER_PROMPT = """Passages:
{context}

Question: {question}"""


def format_chunks(chunks: list[dict]) -> str:
    """Label each chunk with its source, so the LLM can cite it."""
    return "\n\n".join(
        f"[{c['paper_id']}, Section {c['section_id']}] {c['path']}\n{c['text']}"
        for c in chunks
    )


def tidy_citations(answer: str) -> str:
    """Repair citations: this LLM sometimes puts stray spaces inside paper IDs."""
    def tidy(match):
        paper_id = re.sub(r"[\s\u200b]", "", match[1])
        section = match[3].replace("\u200b", "").strip()
        return f"[{paper_id}, {match[2]} {section}]"
    return re.sub(r"\[([^\[\],]+),\s*(Sections?)\s*([^\[\]]+)\]", tidy, answer)


def answer_from_chunks(question: str, chunks: list[dict]) -> str:
    """Write the final answer. The agent uses this too, so only retrieval differs."""
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT.format(context=format_chunks(chunks), question=question)),
    ]
    return tidy_citations(get_llm().invoke(messages).content)


def plain_rag(question: str) -> dict:
    """Retrieve once, then answer. Returns the answer and the chunks used."""
    chunks = search_chunks(question, top_k=TOP_K)
    return {"answer": answer_from_chunks(question, chunks), "chunks": chunks}


def main() -> None:
    question = " ".join(sys.argv[1:]) or "How is the evader's position estimated from noisy measurements?"
    result = plain_rag(question)

    print(f"\nQUESTION\n{question}\n\nRETRIEVED")
    for c in result["chunks"]:
        print(f"  {c['score']:.2f}  {c['paper_id']:<14} {c['path']}")
    print(f"\nANSWER\n{result['answer']}")


if __name__ == "__main__":
    main()
