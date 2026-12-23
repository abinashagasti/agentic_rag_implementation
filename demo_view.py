"""How demo.ipynb shows its results. Only layout: nothing is searched or scored here.

Each function takes the results made in the notebook and returns HTML. Colours are
half transparent, so they work in both light and dark notebooks.
"""

import re
from html import escape

from IPython.display import HTML

GREEN = "rgba(40, 160, 90, 0.25)"
RED = "rgba(210, 70, 60, 0.25)"
BLUE = "rgba(70, 130, 220, 0.22)"
BORDER = "1px solid rgba(128, 128, 128, 0.4)"

NAMES = {"plain": "Plain RAG", "agent": "Agent", "chain": "Chain with check"}


def format_answer(answer: str) -> str:
    """Keep the line breaks and highlight the citations, e.g. [lee_2024, Section I]."""
    text = re.sub(
        r"\[[^\[\]]+, Sections? [^\[\]]+\]",
        lambda m: f'<span style="background:{BLUE};border-radius:3px;padding:0 3px">{m[0]}</span>',
        escape(answer),
    )
    return f'<div style="white-space:pre-wrap;line-height:1.5">{text}</div>'


def format_parts(parts: dict[str, bool]) -> str:
    """One label per part of the question: green if a correct passage was found."""
    return " ".join(
        f'<span style="background:{GREEN if found else RED};border-radius:3px;padding:1px 6px;white-space:nowrap">'
        f'{"✓" if found else "✗"} {escape(part)}</span>'
        for part, found in parts.items()
    )


def format_passages(chunks: list[dict], correct: set[str]) -> str:
    """List the passages the LLM was given. Click one to read it."""
    rows = "".join(
        f'<details><summary style="cursor:pointer">{"✓ " if c["chunk_id"] in correct else ""}'
        f'<code>{escape(c["chunk_id"])}</code></summary>'
        f'<div style="white-space:pre-wrap;padding:4px 16px;opacity:0.85">{escape(c["text"])}</div>'
        f"</details>"
        for c in chunks
    )
    return (f'<details style="margin-top:10px"><summary style="cursor:pointer"><b>{len(chunks)} '
            f'passages used</b></summary><div style="padding-left:14px">{rows}</div></details>')


def format_trace(side: dict) -> str:
    """What the method printed while it worked. Plain RAG prints nothing."""
    if not side.get("trace"):
        return ""
    rounds = f' ({side["steps"]} rounds)' if "steps" in side else ""
    return (f'<details open style="margin-top:10px"><summary style="cursor:pointer"><b>Trace{rounds}'
            f'</b></summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px">'
            f'{escape(side["trace"])}</pre></details>')


def format_problems(problems: list[str]) -> str:
    """What the chain's last check still found wrong with the answer shown."""
    if not problems:
        return ""
    items = "".join(f"<li>{escape(problem)}</li>" for problem in problems)
    return (f'<div style="background:{RED};border-radius:3px;padding:6px 10px;margin-top:10px">'
            f'<b>The check still found problems:</b><ul style="margin:4px 0">{items}</ul></div>')


def format_column(name: str, side: dict, correct: set[str]) -> str:
    """One method: its recall, answer, trace and passages."""
    return (f'<div style="flex:1 1 300px;min-width:0;border:{BORDER};border-radius:6px;'
            f'padding:12px;text-align:left"><h4 style="margin:0 0 8px">{name}</h4>'
            f'<div style="margin-bottom:10px">{format_parts(side["parts"])}</div>'
            f'{format_answer(side["answer"])}{format_problems(side.get("problems", []))}'
            f'{format_trace(side)}{format_passages(side["chunks"], correct)}</div>')


def show_comparison(result: dict) -> HTML:
    """All methods next to each other, for one question."""
    correct = set(result["correct"])
    columns = "".join(format_column(name, result[key], correct) for key, name in NAMES.items())
    return HTML(f'<h3>{escape(result["question"])}</h3>'
                f'<div style="display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start">'
                f'{columns}</div>')


def show_recall(results: dict[str, dict]) -> HTML:
    """The recall table: one row per question, one column per method."""
    columns = {**NAMES, "plain_wide": "Plain RAG, twice the passages"}
    cell = f'style="border:{BORDER};padding:6px 12px;text-align:left"'

    header = "".join(f"<th {cell}>{name}</th>" for name in ["Question", *columns.values(), "Agent rounds"])
    rows = ""
    for level, result in results.items():
        rows += f"<tr><td {cell}>{escape(level)}</td>"
        for key in columns:
            parts = result[key]["parts"]
            rows += (f"<td {cell}><b>{sum(parts.values())}/{len(parts)}</b> "
                     f"{format_parts(parts)}</td>")
        rows += f'<td {cell}>{result["agent"]["steps"]}</td></tr>'
    return HTML(f'<table style="border-collapse:collapse"><tr>{header}</tr>{rows}</table>')
