"""Load the curated protocol corpus into stable, citable evidence chunks.

Each `## ` section of a markdown file becomes one chunk whose id is
`<doc_stem>#<slug-of-heading>`. Ids are deterministic so traces, audit records
and UI citations stay valid across restarts. Nothing here is fetched at runtime.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

PROTOCOL_FILES = ["news2.md", "qsofa.md", "red_flags.md", "casualty_sop.md", "escalation_trends.md"]


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return re.sub(r"-{2,}", "-", s)


@dataclass(frozen=True)
class EvidenceChunk:
    id: str
    doc: str
    doc_title: str
    title: str
    text: str

    def to_dict(self) -> dict:
        return {"id": self.id, "doc": self.doc, "doc_title": self.doc_title, "title": self.title, "text": self.text}


def _parse_markdown(path: Path) -> list[EvidenceChunk]:
    raw = path.read_text(encoding="utf-8")
    stem = path.stem
    doc_title = stem.replace("_", " ").title()
    chunks: list[EvidenceChunk] = []
    cur_title: str | None = None
    cur_lines: list[str] = []

    def flush() -> None:
        if cur_title is None:
            return
        body = "\n".join(cur_lines).strip()
        # drop blockquote research-prototype banners from stored evidence text
        kept = [ln for ln in body.splitlines() if not ln.lstrip().startswith(">")]
        text = " ".join(" ".join(kept).split()).strip()
        if text:
            chunks.append(EvidenceChunk(
                id=f"{stem}#{slugify(cur_title)}", doc=stem, doc_title=doc_title,
                title=cur_title, text=text,
            ))

    for line in raw.splitlines():
        if line.startswith("# ") and not line.startswith("## "):
            doc_title = line[2:].strip()
            continue
        if line.startswith("## "):
            flush()
            cur_title = line[3:].strip()
            cur_lines = []
        elif cur_title is not None:
            cur_lines.append(line)
    flush()
    return chunks


def load_chunks(protocols_dir: Path | str, files: Iterable[str] | None = None) -> list[EvidenceChunk]:
    base = Path(protocols_dir)
    order = list(files) if files is not None else PROTOCOL_FILES
    out: list[EvidenceChunk] = []
    for name in order:
        p = base / name
        if p.exists():
            out.extend(_parse_markdown(p))
    return out
