# Agentic RAG on research papers

Answers questions about six papers on pursuit-evasion games, and cites the paper and section. It compares three methods that share the same passages, LLM and answer prompt:

| Method | How it finds evidence |
|---|---|
| **Plain RAG** (`rag.py`) | One search, top 5 passages |
| **Agent** (`agent.py`) | Plans, then the LLM chooses its own searches, up to 6 rounds |
| **Chain with check** (`chain_agent.py`) | Plans, then follows fixed steps. The answer is checked and can be retried once |

## How it works

**Offline, run once:**

```
PDFs -> parse.py -> sections -> chunk.py -> 216 linked chunks -> build_index.py -> Chroma
                        \-----> paper_index.py -> abstract + keywords per paper -> Chroma
```

**Online, for each question:**

```
Agent:  plan -> run_tools -> select_tools -> agent -> answer
                    ^                          |
                    +-------- tool call -------+

Chain:  plan -> find_papers -> search -> answer -> check -> end
                                 ^         ^         |
                                 +---------+---------+ one retry, with feedback
```

The steps are LangGraph nodes. They never call each other: each one reads a shared state and updates it.

## Ideas behind the design

| Idea | Where it is |
|---|---|
| An agent is a tool mechanism; orchestration is passing context | The four tools in `tools.py`; the `State` in `agent.py` |
| Better recall than plain RAG | Planning and repeated searches; measured in `demo.ipynb` |
| Hierarchical search, coarse to fine | `find_papers` -> `list_sections` -> `search_chunks` |
| Keyword -> list -> tool call -> data | Topic -> paper IDs -> search inside a paper -> passages |
| Graph search to find the right tool | The tool graph in `tools.py`: a tool is offered once the information it needs is known |
| Keep the relations between chunks | Each chunk stores its section and neighbours; `expand_context` follows the links |

## Setup

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/). Put the PDFs in `data/papers/` and create a `.env` file:

```
LLM_PROVIDER=ollama        # local model qwen3.5:4b, or "groq" for the API
GROQ_API_KEY=...           # needed for groq only
```

Build the index:

```bash
uv sync
uv run parse.py
uv run chunk.py
uv run build_index.py
uv run paper_index.py
```

## Usage

Open `demo.ipynb` to compare the three methods side by side, or ask one of them directly:

```bash
uv run agent.py "How is the evader's position estimated from noisy measurements?"
```

`rag.py` and `chain_agent.py` work the same way.

## Results

Recall = parts of the question with a correct passage retrieved / all parts. Local model `qwen3.5:4b`:

| Question | Plain RAG | Plain RAG, 10 passages | Agent | Chain |
|---|---|---|---|---|
| 1. Single fact | 1/1 | 1/1 | 1/1 | 1/1 |
| 2. Section-specific | 1/1 | 1/1 | 1/1 | 1/1 |
| 3. Three-paper comparison | 2/3 | 2/3 | **3/3** | **3/3** |

On question 3, the plan looks up each topic separately, so no paper is forgotten.

## Limitations

- **Small test:** three questions, and question 3 was also used to improve the agent. New questions are needed before claiming a general improvement.
- **Only recall is measured**, not whether the answers are correct.
- **Search uses embeddings only**, so it can miss exact words. Adding keyword search (BM25) is the next step.
- **Citations are not guaranteed.** The small model often leaves them out, and only the chain checks for them.
- **Equations are rough** after PDF parsing.
