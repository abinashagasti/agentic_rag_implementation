"""The agentic RAG: an LLM that decides, step by step, what to look up next.

    START -> select_tools -> agent --(tool call)--> run_tools
                  ^            |                        |
                  |            | enough evidence        | steps left?
                  |            v                        |
                  |          answer <------- no --------+
                  +-------------------- yes ------------+

Plain RAG searches once and must live with the result. Here the LLM sees what it
found and can search again, in another paper or with other words.

The nodes never call each other. Each one reads the shared State and returns the
fields it changed, and LangGraph passes the State on to the next node. That is
what "orchestration" means here: passing context between steps.

Run:  uv run agent.py "your question"
"""

import sys
from collections import Counter
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from llm import TOOL_CALL_ERRORS, get_llm
from rag import answer_from_chunks
from tools import TOOLS, available_tools, learned_from

MAX_STEPS = 6      # tool rounds per question (the free tier is limited)
MAX_EVIDENCE = 10  # passages given to the answer step

AGENT_PROMPT = """You collect evidence from research papers to answer a question.
You do not write the answer: another step does that, from the passages you find.

Work from coarse to fine:
1. Find the relevant papers by topic.
2. Search each relevant paper as a whole, giving only its paper_id. If the question
   needs several papers, do this for every one of them before going deeper.
3. Only if a paper's passages do not answer the question, go deeper: list its
   sections and search the best one, or use other words. Never repeat a search.

Write each search as a full descriptive phrase, for example "which measurements the
pursuer receives", not a single word. Section IDs differ between papers, so only use
one that you have seen for that paper.

Your rounds are limited. Stop as soon as every part of the question is covered:
reply with only DONE."""


class State(TypedDict):
    """Everything the steps share."""
    question: str
    messages: Annotated[list, add_messages]  # add_messages appends, not replaces
    known: set[str]            # kinds of information found so far (see tool graph)
    tools: list[str]           # tools the agent may use in this round
    evidence: dict[str, dict]  # chunk_id -> passage, so duplicates disappear
    steps: int


# --- Nodes -------------------------------------------------------------------

def select_tools(state: State) -> dict:
    """Search the tool graph for the tools that can be used now. No LLM."""
    return {"tools": available_tools(state["known"])}


def agent(state: State) -> dict:
    """Let the LLM choose the next tool calls, or decide that it is done."""
    # Until there is evidence, the LLM must call a tool. This stops it from
    # answering out of its own memory.
    llm = get_llm().bind_tools(
        [TOOLS[name] for name in state["tools"]],
        tool_choice="auto" if state["evidence"] else "required",
    )
    try:
        # The progress note is not stored, so the LLM only ever sees the latest.
        reply = llm.invoke(state["messages"] + [HumanMessage(progress_note(state))])
    except TOOL_CALL_ERRORS as error:
        # The LLM wrote a malformed tool call. Continue with what we have.
        print(f"  ! The tool call was rejected: {str(error)[:150]}")
        reply = AIMessage("DONE")
    return {"messages": [reply]}


def run_tools(state: State) -> dict:
    """Run the requested tools, print the trace and store what was found."""
    step = state["steps"] + 1
    print(f"\nSTEP {step}   available: {', '.join(state['tools'])}")

    messages, known, evidence = [], set(state["known"]), dict(state["evidence"])
    for call in state["messages"][-1].tool_calls:
        result = TOOLS[call["name"]].invoke(call)
        messages.append(result)

        arguments = ", ".join(f"{k}={v!r}" for k, v in call["args"].items() if v)
        print(f"  -> {call['name']}({arguments})")
        print(f"     {summarise(call['name'], result)}")

        if result.artifact:
            known |= learned_from(call["name"])
        if call["name"] in ("search_chunks", "expand_context"):
            for rank, chunk in enumerate(result.artifact or []):
                evidence.setdefault(chunk["chunk_id"], {**chunk, "rank": rank})

    return {"messages": messages, "known": known, "evidence": evidence, "steps": step}


def answer(state: State) -> dict:
    """Write the answer from the collected passages, exactly as plain RAG does."""
    chunks = select_evidence(state["evidence"])
    print(f"\nANSWERING from {len(chunks)} of {len(state['evidence'])} passages found")
    return {"messages": [AIMessage(answer_from_chunks(state["question"], chunks))]}


# --- Helpers -----------------------------------------------------------------

def progress_note(state: State) -> str:
    """Tell the LLM where it stands: rounds left, and passages found per paper."""
    per_paper = Counter(chunk["paper_id"] for chunk in state["evidence"].values())
    found = ", ".join(f"{paper} ({n})" for paper, n in per_paper.items()) or "none"
    return f"Rounds left: {MAX_STEPS - state['steps']}. Passages found so far: {found}."


def summarise(tool_name: str, result) -> str:
    """Describe a tool result in one line, for the trace."""
    if not result.artifact:
        return result.content  # an error message or an empty result
    if tool_name == "find_papers":
        return "found " + ", ".join(p["paper_id"] for p in result.artifact)
    if tool_name == "list_sections":
        return f"{len(result.artifact)} sections"
    return "found " + ", ".join(c["chunk_id"] for c in result.artifact)


def select_evidence(evidence: dict[str, dict]) -> list[dict]:
    """Keep the most useful passages: the best hit of every search comes first.

    So if there are too many, each search still contributes its top results.
    """
    return sorted(evidence.values(), key=lambda chunk: chunk["rank"])[:MAX_EVIDENCE]


# --- Edges -------------------------------------------------------------------

def after_agent(state: State) -> str:
    return "run_tools" if state["messages"][-1].tool_calls else "answer"


def after_tools(state: State) -> str:
    return "select_tools" if state["steps"] < MAX_STEPS else "answer"


def build_agent():
    graph = StateGraph(State)
    for node in (select_tools, agent, run_tools, answer):
        graph.add_node(node.__name__, node)

    graph.add_edge(START, "select_tools")
    graph.add_edge("select_tools", "agent")
    graph.add_conditional_edges("agent", after_agent, ["run_tools", "answer"])
    graph.add_conditional_edges("run_tools", after_tools, ["select_tools", "answer"])
    graph.add_edge("answer", END)
    return graph.compile()


def agentic_rag(question: str) -> dict:
    """Run the agent. Returns the answer and the chunks used, like plain_rag."""
    final = build_agent().invoke({
        "question": question,
        "messages": [SystemMessage(AGENT_PROMPT), HumanMessage(question)],
        "known": {"question"},
        "tools": [],
        "evidence": {},
        "steps": 0,
    })
    return {
        "answer": final["messages"][-1].content,
        "chunks": select_evidence(final["evidence"]),
        "steps": final["steps"],
    }


def main() -> None:
    question = " ".join(sys.argv[1:]) or (
        "Compare what the papers hexner_1979, shima_2013 and mohanan_2020 "
        "each assume the players know."
    )
    print(f"\nQUESTION\n{question}")
    print(f"\nANSWER\n{agentic_rag(question)['answer']}")


if __name__ == "__main__":
    main()
