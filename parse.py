"""Step 1 (offline): turn each PDF into a list of clean, correctly nested sections.

    data/papers/<paper_id>.pdf  ->  data/parsed/<paper_id>.json

Pipeline for one paper:

    PDF --pymupdf4llm--> typed blocks (text, formula, picture, page-header, ...)
        --> put blocks in reading order (left column, then right column)
        --> drop clutter (headers, footers, pictures, footnotes)
        --> start a new section at every numbered heading

The section structure is the backbone of the hierarchical search: a chunk is
later filtered by, and cited with, the section it belongs to.

Known limits:
  * Equations are only roughly readable, especially in scanned papers.
  * Only numbered headings are recognised ("IV.", "A.", "4.2.", "Appendix B").

Run:  uv run parse.py
"""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pymupdf
import pymupdf4llm

PAPERS_DIR = Path("data/papers")
PARSED_DIR = Path("data/parsed")

# Block types that carry no searchable content.
CLUTTER = {"page-header", "page-footer", "footnote", "picture"}

# Clutter that the converter labels as ordinary text.
CONTACT_INFO = re.compile(r"\S+@\S+|https?://")                  # affiliations, copyright
RUNNING_HEADER = re.compile(r"^JOTA: VOL\. .{0,25}?\d{4}\s*")     # hexner_1979


# --- 1. PDF -> blocks in reading order ---------------------------------------

def read_blocks(pdf_path: Path) -> list[dict]:
    """Return the paper's blocks as {page, kind, raw, top, bottom}, in reading order."""
    pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True, use_ocr=False)
    page_width = pymupdf.open(pdf_path)[0].rect.width

    blocks = []
    for page_number, page in enumerate(pages, start=1):
        for box in in_reading_order(page["page_boxes"], page_width):
            start, end = box["pos"]
            raw = page["text"][start:end].strip()
            if raw and box["class"] not in CLUTTER:
                _, top, _, bottom = box["bbox"]
                blocks.append({"page": page_number, "kind": box["class"], "raw": raw,
                               "top": top, "bottom": bottom})
    return blocks


def in_reading_order(boxes: list[dict], page_width: float) -> list[dict]:
    """Sort a two-column page: left column first, then right column.

    The converter sometimes jumps between columns, which would put text in the
    wrong section. Full-width blocks (title, wide figures) split the page into
    horizontal bands, and each band is read left column first.
    """
    middle = page_width / 2

    def is_full_width(box):
        x0, _, x1, _ = box["bbox"]
        return x0 < middle - 20 and x1 > middle + 20

    text_boxes = [b for b in boxes if b["class"] == "text"]
    if sum(map(is_full_width, text_boxes)) > len(text_boxes) / 2:
        return boxes  # single-column page: the converter's order is fine

    ordered, band = [], []

    def flush_band():
        # False sorts before True, so the left column comes first.
        band.sort(key=lambda b: (b["bbox"][0] >= middle - 20, b["bbox"][1]))
        ordered.extend(band)
        band.clear()

    for box in sorted(boxes, key=lambda b: b["bbox"][1]):
        if is_full_width(box):
            flush_band()
            ordered.append(box)
        else:
            band.append(box)
    flush_band()
    return ordered


# --- 2. Cleaning -------------------------------------------------------------

def clean(raw: str) -> str:
    """Strip Markdown/HTML markup and unreadable symbols, keeping the words."""
    text = re.sub(r"<!--.*?-->", " ", raw)                  # "Start of picture text"
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)    # [label](url) -> label
    text = re.sub(r"<sup>(.*?)</sup>", r"^\1", text)        # 10<sup>3</sup> -> 10^3
    text = re.sub(r"<[a-z/][^>]*>", " ", text)              # <br> and other tags
    text = re.sub(r"^[#>\s]+", "", text)                    # heading / quote marks
    text = text.replace("**", "").replace("_", "")          # bold / italic
    text = re.sub(r"[\ue000-\uf8ff\ufffd]", "", text)       # broken bracket glyphs
    text = re.sub(r"\s+", " ", text).strip()
    return RUNNING_HEADER.sub("", text)


# --- 3. Headings -------------------------------------------------------------

# (pattern, level). The numbering decides the nesting, because the converter
# often gives "II." and "A." the same number of # marks. Roman numerals are
# tested before letters, so "V." is a section and not subsection V.
HEADING_PATTERNS = [
    (re.compile(r"^([IVX]+)\. ?(\S.*)$"), 1),                          # IV. MAIN RESULTS
    (re.compile(r"^([A-H])\. ?(\S.*)$"), 2),                           # A. Notation
    (re.compile(r"^(\d+\.\d+)\.? (\S.*)$"), 2),                        # 4.2. Dynamics
    (re.compile(r"^(\d+)\. (\S.*)$"), 1),                              # 4. Main Results
    (re.compile(r"^(Appendix(?: [A-Z]\b)?)[.:]? ?(.*)$", re.I), 1),    # Appendix B. ...
]


def parse_heading(block: dict) -> tuple[str, str, int] | None:
    """Return (number, title, level) if the block is a numbered heading."""
    raw, text = block["raw"], clean(block["raw"])

    # The converter misses some headings, so also accept short blocks that are
    # entirely upper case, bold or italic.
    looks_like_heading = block["kind"] == "section-header" or (
        len(text) < 150
        and (text.isupper() or re.fullmatch(r"\*\*[^*]+\*\*|_[^_]+_", raw))
    )
    if not looks_like_heading:
        return None
    for pattern, level in HEADING_PATTERNS:
        if match := pattern.match(text):
            return match[1], match[2], level
    return None


# --- 4. Abstract -------------------------------------------------------------

def parse_abstract(block: dict) -> str | None:
    """Return the abstract's text if this block contains it."""
    if block["kind"] == "table" and "a b s t r a c t" in block["raw"]:
        # Elsevier layout: a table with article info on the left and the
        # abstract on the right. Keep the last column, minus the header rows.
        rows = [line.strip("| ").split("|") for line in block["raw"].splitlines()]
        return clean(" ".join(row[-1] for row in rows[2:]))
    match = re.match(r"^Abstract\s*[—–.:-]*\s*(.+)$", clean(block["raw"]), re.I)
    return match[1] if match else None


# --- 5. Blocks -> sections ---------------------------------------------------

def drop_front_matter(blocks: list[dict]) -> list[dict]:
    """Remove author names, affiliations and copyright notices from page 1.

    They can sit in the right-hand column, where they would otherwise be read
    as part of the introduction.
    """
    abstract_top = next((b["top"] for b in blocks if parse_abstract(b)), 0)
    return [
        b for b in blocks
        if b["page"] > 1
        or (b["bottom"] > abstract_top and not CONTACT_INFO.search(clean(b["raw"])))
    ]


def add_paragraph(paragraphs: list[dict], kind: str, text: str) -> None:
    """Append a paragraph, re-joining sentences cut by a column or page break."""
    if kind == "text" and text[:1].islower():
        # Look past captions, which often sit between the two halves.
        body = [p for p in paragraphs if p["kind"] != "caption"]
        if body and body[-1]["kind"] == "text" and re.search(r"[\w,-]$", body[-1]["text"]):
            previous = body[-1]
            if previous["text"].endswith("-"):                  # "cir-" + "cle"
                previous["text"] = previous["text"][:-1] + text
            else:
                previous["text"] += " " + text
            return
    paragraphs.append({"kind": kind, "text": text})


def split_into_sections(blocks: list[dict]) -> list[dict]:
    """Group blocks under their headings and record each section's full path."""
    sections = []
    current = None   # section being filled; None = skip (front matter, references)
    parent = None    # latest level-1 section

    def open_section(section_id, path, page):
        section = {"section_id": section_id, "path": path, "page": page, "paragraphs": []}
        sections.append(section)
        return section

    for block in blocks:
        text = clean(block["raw"])

        if not sections and (abstract := parse_abstract(block)):
            current = open_section("Abstract", "Abstract", block["page"])
            add_paragraph(current["paragraphs"], "text", abstract)

        elif text.lower() == "references":
            current = None  # full of matching keywords, but no actual content

        elif (heading := parse_heading(block)) and (parent or heading[2] == 1):
            # A subsection needs a parent: this rejects "G. HEXNER" (an author).
            number, title, level = heading
            label = f"{number}. {title}".strip()
            if level == 1:
                current = parent = open_section(number, label, block["page"])
            else:
                # "B" repeats in every IEEE section, so make it unique: "IV-B".
                section_id = number if "." in number else f"{parent['section_id']}-{number}"
                current = open_section(section_id, f"{parent['path']} > {label}", block["page"])

        elif current is not None and text:
            add_paragraph(current["paragraphs"], block["kind"], text)

    # Flatten the paragraphs, and drop headings that have no text of their own
    # (their name still appears in the path of their subsections).
    for section in sections:
        section["text"] = "\n\n".join(p["text"] for p in section.pop("paragraphs"))
    return [s for s in sections if s["text"]]


# --- 6. Whole paper ----------------------------------------------------------

def parse_paper(pdf_path: Path) -> dict:
    """Parse one PDF into {paper_id, title, sections}."""
    return {
        "paper_id": pdf_path.stem,
        "title": pymupdf.open(pdf_path).metadata["title"] or pdf_path.stem,
        "sections": split_into_sections(drop_front_matter(read_blocks(pdf_path))),
    }


def print_tree(paper: dict) -> None:
    """Print the section tree, to compare with the PDF by eye."""
    print(f"\n{paper['paper_id']}: {paper['title']}")
    for s in paper["sections"]:
        words = len(s["text"].split())
        print(f"  p{s['page']:<3} {s['section_id']:<11} {words:>5} words   {s['path']}")


def main() -> None:
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    pdf_paths = sorted(PAPERS_DIR.glob("*.pdf"))
    # Papers are independent, so parse a few at a time.
    with ProcessPoolExecutor(max_workers=4) as pool:
        for paper in pool.map(parse_paper, pdf_paths):
            out_path = PARSED_DIR / f"{paper['paper_id']}.json"
            out_path.write_text(json.dumps(paper, indent=2, ensure_ascii=False))
            print_tree(paper)


if __name__ == "__main__":
    main()
