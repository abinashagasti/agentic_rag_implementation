"""The agent's four tools, and the graph that decides which ones it may use.

A tool is an ordinary Python function plus a description. The LLM never runs
anything: it reads the descriptions and replies "call this tool with these
arguments". Our code runs the function and sends the result back.

    find_papers     coarse: which papers cover this topic?
    list_sections   middle: how is this paper organised?
    search_chunks   fine:   which passages answer this?
    expand_context  follow the links to the text around a passage

Each tool returns two things:
  * content  - short text for the LLM to read
  * artifact - the raw results, which our own code keeps (the LLM never sees it)

Run:  uv run tools.py   (prints the tool graph; makes no LLM calls)
"""

import json
from pathlib import Path

import networkx as nx
from langchain_core.tools import tool

import search
from rag import format_chunks

PARSED_DIR = Path("data/parsed")
PREVIEW_WORDS = 100


# --- Helpers -----------------------------------------------------------------

def get_outline(paper_id: str) -> dict[str, str]:
    """Return {section_id: heading path} for a paper, or {} if it is unknown."""
    # Compare with the real file names: paper_id comes from the LLM.
    paths = {path.stem: path for path in PARSED_DIR.glob("*.json")}
    if paper_id not in paths:
        return {}
    paper = json.loads(paths[paper_id].read_text())
    return {s["section_id"]: s["path"] for s in paper["sections"]}


def with_subsections(section_id: str, outline: dict[str, str]) -> list[str]:
    """Return the section and its subsections: "IV" -> IV, IV-A, IV-B."""
    return [s for s in outline
            if s == section_id or s.startswith((f"{section_id}-", f"{section_id}."))]


def show_chunks(chunks: list[dict]) -> str:
    """Show passages to the LLM, with the ID that expand_context needs.

    Long passages are shortened. The agent rereads all earlier results at every
    step, so this saves many tokens. The full text is kept in the artifact.
    """
    def preview(chunk):
        words = chunk["text"].split(" ")
        if len(words) > PREVIEW_WORDS:
            return {**chunk, "text": " ".join(words[:PREVIEW_WORDS]) + " ... [preview, full text saved]"}
        return chunk
    return "\n\n".join(f"chunk_id: {c['chunk_id']}\n{format_chunks([preview(c)])}" for c in chunks)


# --- Tools -------------------------------------------------------------------
# The docstrings below are sent to the LLM. They are its only instructions on
# when and how to use each tool. When it passes a wrong ID, the reply says how to
# recover, so it can correct itself instead of crashing the run.

@tool(response_format="content_and_artifact")
def find_papers(query: str):
    """Find the papers that cover a topic. Returns paper IDs, titles and keywords.

    Use a short topic, such as "noisy measurements". To compare several topics,
    search for each one separately.
    """
    papers = search.find_papers(query)
    content = "\n\n".join(
        f"paper_id: {p['paper_id']}\ntitle: {p['title']}\nkeywords: {p['keywords']}" for p in papers
    )
    return content, papers


@tool(response_format="content_and_artifact")
def list_sections(paper_id: str):
    """List the section IDs and headings of one paper.

    Use this when searching the whole paper did not find the right passages.
    """
    outline = get_outline(paper_id)
    if not outline:
        return f"Unknown paper_id '{paper_id}'. Use find_papers to get valid IDs.", []
    return "\n".join(f"{sid}: {path}" for sid, path in outline.items()), list(outline)


@tool(response_format="content_and_artifact")
def search_chunks(query: str, paper_id: str = "", section_id: str = ""):
    """Find the passages that best match a query.

    Give a paper_id to search one whole paper. Add a section_id from list_sections
    to search only that section and its subsections. When a question is about
    several papers, search each paper separately.
    """
    section_ids = None
    if paper_id:
        outline = get_outline(paper_id)
        if not outline:
            return f"Unknown paper_id '{paper_id}'. Use find_papers to get valid IDs.", []
        if section_id:
            section_ids = with_subsections(section_id, outline)
            if not section_ids:
                return f"No section '{section_id}' in {paper_id}. Valid: {', '.join(outline)}", []
    elif section_id:
        return "A section_id also needs a paper_id.", []

    chunks = search.search_chunks(query, top_k=3, paper_id=paper_id, section_ids=section_ids)
    return show_chunks(chunks), chunks


@tool(response_format="content_and_artifact")
def expand_context(chunk_id: str):
    """Get a passage together with the text just before and after it.

    Use this when a relevant passage depends on what comes before or after it.
    """
    chunks = search.get_chunk_with_neighbours(chunk_id)
    if not chunks:
        return f"Unknown chunk_id '{chunk_id}'. Copy one from a search_chunks result.", []
    return show_chunks(chunks), chunks


TOOLS = {t.name: t for t in (find_papers, list_sections, search_chunks, expand_context)}
for t in TOOLS.values():
    t.handle_validation_error = True  # wrong arguments: tell the LLM, do not crash


# --- Tool graph --------------------------------------------------------------

def build_tool_graph() -> nx.DiGraph:
    """Connect tools through the information they need and produce.

        question -> find_papers -> paper_id -> list_sections
                                   paper_id -> search_chunks -> chunk_id -> expand_context

    An arrow into a tool means "needs this"; an arrow out means "produces this".
    """
    graph = nx.DiGraph()
    graph.add_edges_from([
        ("question", "find_papers"), ("find_papers", "paper_id"),
        ("paper_id", "list_sections"),
        ("paper_id", "search_chunks"), ("search_chunks", "chunk_id"),
        ("chunk_id", "expand_context"),
    ])
    return graph


TOOL_GRAPH = build_tool_graph()


def available_tools(known: set[str]) -> list[str]:
    """Search the graph for the tools that can be used now.

    Starting from the kinds of information we have, follow one arrow forward.
    This enforces coarse -> fine: passages cannot be searched before papers.
    """
    reachable = {name for item in known for name in TOOL_GRAPH.successors(item)}
    return [name for name in TOOLS if name in reachable]


def learned_from(tool_name: str) -> set[str]:
    """Return the kinds of information that a successful call to a tool adds."""
    return set(TOOL_GRAPH.successors(tool_name))


def main() -> None:
    known = {"question"}
    for tool_name in (None, "find_papers", "search_chunks"):
        if tool_name:
            known |= learned_from(tool_name)
        print(f"after {tool_name or 'the question':<14} known: {', '.join(sorted(known)):<30} "
              f"tools: {', '.join(available_tools(known))}")


if __name__ == "__main__":
    main()
