"""A second agent: a fixed chain of steps, followed by a check of the answer.

    START -> plan -> find_papers -> search -> answer -> check -> END
                                      ^         ^         |
                                      |         +---------+ a claim or citation is wrong
                                      +-------------------+ a part is not answered

In agent.py the LLM chooses every step, and judges the evidence before answering.
Here our code fixes the order of the steps, and the LLM judges the finished answer.
If the check fails, its feedback goes into the State, so the second attempt has
something new to work with. Running again without it would change very little.

The planner, the search and the answer prompt are shared with agent.py.

Run:  uv run chain_agent.py "your question"
"""

import re
import sys
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

import search
from agent import MAX_EVIDENCE, select_evidence, split_question
from llm import TOOL_CALL_ERRORS, get_llm
from rag import TOP_K, answer_from_chunks, format_chunks

MAX_RETRIES = 1  # how often a failed check may send the answer back

CHECK_PROMPT = """You review an answer that was written from passages of research papers.

1. For each numbered part of the question, decide if the answer covers it. It is not
   covered if the answer skips it, or says that the information is missing. For a part
   that is not covered, write a search phrase describing the information to look for.
2. List the claims about the papers that the passages do not support. Copy each one from
   the answer. Rewording a passage is fine. Skip sentences that start with "In general,":
   they are background knowledge. If every claim is supported, leave the list empty."""


class PartReview(BaseModel):
    number: int = Field(description="Number of the part")
    covered: bool = Field(description="True if the answer covers this part")
    search_phrase: str = Field(description="What to search for if not covered, else empty")


class Review(BaseModel):
    """The form that the LLM fills in when it checks. Yes/no questions, not a score:
    a model's 7/10 has no fixed meaning, so a threshold on it would be arbitrary."""
    parts: list[PartReview]
    unsupported_claims: list[str]


class State(TypedDict):
    """Everything the steps share."""
    question: str
    plan: dict[str, list[str]]        # part of the question -> papers found, best first
    searches: list[tuple[str, str]]   # (query, paper_id) pairs to run next
    evidence: dict[str, dict]         # chunk_id -> passage, so duplicates disappear
    answer: str
    feedback: list[str]               # problems found by the last check
    failed_checks: int


# --- Nodes -------------------------------------------------------------------

def plan(state: State) -> dict:
    """Split the question into parts (LLM)."""
    return {"plan": {part: [] for part in split_question(state["question"])}}


def find_papers(state: State) -> dict:
    """Coarse search: look up the papers for each part, and choose the best match."""
    print("\nFIND PAPERS")
    papers = {}
    for part in state["plan"]:
        papers[part] = [p["paper_id"] for p in search.find_papers(part)]
        print(f"  {part}: {', '.join(papers[part])}")

    # A part names a paper's topic, not what is asked about it. So search inside the
    # paper with the whole question. Two parts can share a paper: search it once.
    best = dict.fromkeys(found[0] for found in papers.values())
    return {"plan": papers, "searches": [(state["question"], paper) for paper in best]}


def search_passages(state: State) -> dict:
    """Fine search: run the requested searches, sharing the evidence limit fairly."""
    print("\nSEARCH")
    evidence = dict(state["evidence"])
    top_k = max(1, min(TOP_K, MAX_EVIDENCE // len(state["searches"])))
    for query, paper_id in state["searches"]:
        chunks = search.search_chunks(query, top_k=top_k, paper_id=paper_id)
        print(f"  {paper_id}: {', '.join(c['chunk_id'] for c in chunks)}")
        for rank, chunk in enumerate(chunks):
            evidence.setdefault(chunk["chunk_id"], {**chunk, "rank": rank})
    return {"evidence": evidence}


def answer(state: State) -> dict:
    """Write the answer as plain RAG does. On a retry, revise it using the feedback."""
    chunks = select_evidence(state["evidence"])
    question = state["question"]
    if state["feedback"]:
        question += (f"\n\nEarlier answer:\n{state['answer']}\n\n"
                     "A reviewer found these problems in it:\n- " + "\n- ".join(state["feedback"])
                     + "\n\nRevise the earlier answer to fix them. Keep everything else that is "
                       "correct, and do not mention the review.")
    print(f"\nANSWER from {len(chunks)} of {len(state['evidence'])} passages found")
    return {"answer": answer_from_chunks(question, chunks)}


def check(state: State) -> dict:
    """Review the answer. Code checks the citations; the LLM checks the content."""
    chunks = select_evidence(state["evidence"])
    feedback = check_citations(state["answer"], chunks)
    searches = []

    parts = list(state["plan"])
    review = review_content(state["question"], parts, state["answer"], chunks)
    if review:
        for item in review.parts:
            if item.covered or not 1 <= item.number <= len(parts):
                continue
            part = parts[item.number - 1]
            feedback.append(f"This part was not answered: {part}")
            # The best match was not enough, so now search every paper found for it.
            query = item.search_phrase.strip() or part
            searches += [(query, paper) for paper in state["plan"][part]]
        feedback += [f"The passages do not support this claim: {claim}"
                     for claim in review.unsupported_claims if claim.strip()]

    verdict = "failed" if feedback else "passed" if review else "passed for citations only"
    print(f"\nCHECK {verdict}")
    for problem in feedback:
        print(f"  - {problem}")
    return {"feedback": feedback, "searches": searches,
            "failed_checks": state["failed_checks"] + bool(feedback)}


# --- Helpers -----------------------------------------------------------------

def check_citations(text: str, chunks: list[dict]) -> list[str]:
    """Find citations of sections that the LLM was never given. No LLM needed."""
    given = {(c["paper_id"], c["section_id"]) for c in chunks}
    cited = set()
    for paper_id, sections in re.findall(r"(\w+_\d{4}),\s*Sections? ([^\[\];]+)", text):
        cited |= {(paper_id, s.strip()) for s in re.split(r",| and ", sections) if s.strip()}

    if not cited:
        return ["The answer has no citations. Every claim about a paper needs one, "
                "for example [lee_2024, Section IV-B]."]
    return [f"No passage from {paper_id}, Section {section} was given, so do not cite it."
            for paper_id, section in sorted(cited - given)]


def review_content(question: str, parts: list[str], text: str, chunks: list[dict]) -> Review | None:
    """Ask the LLM to review the answer. Returns None if it gives no valid review."""
    numbered = "\n".join(f"{number}. {part}" for number, part in enumerate(parts, 1))
    prompt = (f"Passages:\n{format_chunks(chunks)}\n\nQuestion: {question}\n\n"
              f"Parts of the question:\n{numbered}\n\nAnswer to review:\n{text}")
    try:
        return get_llm().with_structured_output(Review).invoke(
            [SystemMessage(CHECK_PROMPT), HumanMessage(prompt)])
    except (*TOOL_CALL_ERRORS, ValueError) as error:  # ValueError: not a valid Review
        print(f"\n  ! The review was rejected: {str(error)[:150]}")
        return None


# --- Edges -------------------------------------------------------------------

def after_check(state: State) -> str:
    """Stop, search for what is missing, or only rewrite the answer."""
    if not state["feedback"] or state["failed_checks"] > MAX_RETRIES:
        return END
    return "search" if state["searches"] else "answer"


def build_chain():
    graph = StateGraph(State)
    graph.add_node("plan", plan)
    graph.add_node("find_papers", find_papers)
    graph.add_node("search", search_passages)
    graph.add_node("answer", answer)
    graph.add_node("check", check)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "find_papers")
    graph.add_edge("find_papers", "search")
    graph.add_edge("search", "answer")
    graph.add_edge("answer", "check")
    graph.add_conditional_edges("check", after_check, ["search", "answer", END])
    return graph.compile()


def chain_rag(question: str) -> dict:
    """Run the chain. Returns the answer and the chunks used, like plain_rag.

    "problems" lists what the last check still found wrong (empty if it passed).
    """
    final = build_chain().invoke({
        "question": question,
        "plan": {},
        "searches": [],
        "evidence": {},
        "answer": "",
        "feedback": [],
        "failed_checks": 0,
    })
    return {
        "answer": final["answer"],
        "chunks": select_evidence(final["evidence"]),
        "problems": final["feedback"],
    }


def main() -> None:
    question = " ".join(sys.argv[1:]) or (
        "Compare what the papers hexner_1979, shima_2013 and mohanan_2020 "
        "each assume the players know."
    )
    print(f"\nQUESTION\n{question}\n")
    print(f"\nFINAL ANSWER\n{chain_rag(question)['answer']}")


if __name__ == "__main__":
    main()
