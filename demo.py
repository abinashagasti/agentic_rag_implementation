"""The demo: plain RAG and the agent, side by side, on three harder and harder questions.

Both use the same chunks, the same embedding model, the same LLM and the same
answer prompt. Only the retrieval differs, so that is what we measure:

    recall = parts of the question with a correct passage / parts in total

The correct passages were chosen by reading the papers, before running the demo.
The questions describe papers by topic, not by ID: plain RAG searches text that
contains the titles but not the IDs, so using IDs would put it at a disadvantage.

Run:  uv run demo.py    (about 25 LLM requests)

The full output is saved to results/, so it can be shown again without any.
"""

import io
from contextlib import redirect_stdout
from pathlib import Path

from agent import agentic_rag
from llm import get_llm
from rag import TOP_K, plain_rag
from search import search_chunks

RESULTS_DIR = Path("results")

# "needed" lists the parts of each question. A part counts as found if at least
# one of its passages was retrieved, because several of them state the same fact.
QUESTIONS = [
    {
        "level": "1. Single fact",
        "question": "How much faster is the reformulated COIP guidance law than the original one?",
        "needed": {"speed-up": ["mohanan_2019/VII-A/3", "mohanan_2019/X/0"]},
    },
    {
        "level": "2. Section-specific",
        "question": "What original contributions are listed in the paper on real-time autonomous "
                    "target area protection?",
        "needed": {"contributions": ["mohanan_2019/V-B/0"]},
    },
    {
        "level": "3. Cross-paper comparison",
        "question": "Compare what the players are assumed to know in three papers: the differential "
                    "game of incomplete information, missile guidance with bearings-only "
                    "measurements, and target guarding with noise-corrupted measurements.",
        "needed": {
            "hexner_1979": ["hexner_1979/Abstract/0", "hexner_1979/1/4", "hexner_1979/2/0",
                            "hexner_1979/5/0", "hexner_1979/6/0"],
            "shima_2013": ["shima_2013/Abstract/0", "shima_2013/I/1", "shima_2013/I/2",
                           "shima_2013/II/0", "shima_2013/II-A/0", "shima_2013/VI/0"],
            "mohanan_2020": ["mohanan_2020/Abstract/0", "mohanan_2020/1/3", "mohanan_2020/2/3",
                             "mohanan_2020/3/0", "mohanan_2020/3/1", "mohanan_2020/4.2/2",
                             "mohanan_2020/7/0", "mohanan_2020/8/0"],
        },
    },
]


def recall(chunks: list[dict], needed: dict[str, list[str]]) -> str:
    """Count the parts of the question that the retrieved chunks cover."""
    retrieved = {c["chunk_id"] for c in chunks}
    found = sum(bool(retrieved & set(passages)) for passages in needed.values())
    return f"{found}/{len(needed)}"


def run_question(item: dict) -> tuple[str, dict]:
    """Answer one question both ways. Returns a Markdown report and its scores."""
    question, needed = item["question"], item["needed"]

    plain = plain_rag(question)

    trace = io.StringIO()  # collect the agent's printed trace for the report
    with redirect_stdout(trace):
        agent = agentic_rag(question)

    # The agent reads more passages, which helps recall by itself. As a fair
    # check, give plain RAG twice as many too (search only, no LLM).
    plain_wide = search_chunks(question, top_k=2 * TOP_K)

    scores = {
        "level": item["level"],
        "plain": recall(plain["chunks"], needed),
        "plain_wide": recall(plain_wide, needed),
        "agent": recall(agent["chunks"], needed),
        "rounds": agent["steps"],
    }
    retrieved = "\n".join(f"{c['score']:.2f}  {c['chunk_id']}" for c in plain["chunks"])
    report = f"""## {item['level']}

**{question}**

### Plain RAG (recall {scores['plain']})

```
{retrieved}
```

{plain['answer']}

### Agent (recall {scores['agent']})

```
{trace.getvalue().strip()}
```

{agent['answer']}
"""
    return report, scores


def make_table(all_scores: list[dict]) -> str:
    lines = [
        f"| Question | Plain RAG (top {TOP_K}) | Plain RAG (top {2 * TOP_K}) | Agent | Agent rounds |",
        "|---|---|---|---|---|",
    ]
    for s in all_scores:
        lines.append(f"| {s['level']} | {s['plain']} | {s['plain_wide']} | {s['agent']} | {s['rounds']} |")
    return "\n".join(lines)


def main() -> None:
    llm = get_llm()
    model = getattr(llm, "model_name", None) or llm.model  # Groq / Ollama naming
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"demo_{model.replace('/', '_').replace(':', '_')}.md"

    reports, all_scores = [], []
    for item in QUESTIONS:
        report, scores = run_question(item)
        reports.append(report)
        all_scores.append(scores)
        print(report)

        # Save after every question, so a rate limit cannot lose finished work.
        header = f"# Plain RAG vs agent ({model})\n\n## Recall\n\n{make_table(all_scores)}\n\n"
        out_path.write_text(header + "\n".join(reports))

    print(f"RECALL\n{make_table(all_scores)}\n\nSaved to {out_path}")


if __name__ == "__main__":
    main()
