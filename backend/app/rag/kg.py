"""Curated clinical concept graph: 1-hop expansion for query terms and evidence boosts.

Hand-authored JSON only (no automatic graph construction / no LLM-written KG).
Given structured findings (complaint category, red flags, missing vitals, trend,
history, positive scores) it returns expanded aliases and weights for the
protocol chunks those concepts point to.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class KGExpansion:
    seeds: list[str] = field(default_factory=list)
    reached: list[str] = field(default_factory=list)
    terms: list[str] = field(default_factory=list)
    doc_boosts: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seeds": self.seeds,
            "reached": self.reached[:24],
            "terms": self.terms[:24],
            "doc_boosts": {k: round(v, 4) for k, v in self.doc_boosts.items()},
        }


class ClinicalKG:
    def __init__(self, path: Path | str):
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        self.version = str(data.get("version", "unknown"))
        self.nodes: dict[str, dict] = {n["id"]: n for n in data.get("nodes", [])}
        self.adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for e in data.get("edges", []):
            self.adj[e["source"]].append((e["target"], e.get("relation", "related")))
            self.adj[e["target"]].append((e["source"], e.get("relation", "related")))

    def build_seeds(
        self,
        *,
        complaint_category: str | None = None,
        red_flags: Iterable[str] | None = None,
        history: Iterable[str] | None = None,
        missing_core: Iterable[str] | None = None,
        deteriorating: bool = False,
        qsofa_positive: bool = False,
    ) -> list[str]:
        seeds: list[str] = []
        if complaint_category:
            nid = f"complaint:{complaint_category}"
            if nid in self.nodes:
                seeds.append(nid)
        for rf in red_flags or []:
            nid = f"rf:{rf}"
            if nid in self.nodes:
                seeds.append(nid)
        for h in history or []:
            nid = f"history:{h}"
            if nid in self.nodes:
                seeds.append(nid)
        for v in missing_core or []:
            if v in ("spo2", "rr", "sbp", "hr", "consciousness"):
                seeds.append(f"vital:{v}")
        if deteriorating:
            seeds.append("concept:deterioration")
        if qsofa_positive:
            seeds.append("score:qsofa")
        return list(dict.fromkeys(seeds))

    def expand(self, seeds: Iterable[str], *, hops: int = 1, per_doc: float = 0.010, rel_hop: float = 0.004) -> KGExpansion:
        """1-hop expansion. Seed concepts contribute their own docs (+ their direct
        doc-type edge targets); neighbours contribute their aliases as query terms
        and any of their docs with a smaller boost."""
        seeds = [s for s in dict.fromkeys(seeds) if s in self.nodes]
        reached: list[str] = list(seeds)
        terms: list[str] = []
        boosts: dict[str, float] = defaultdict(float)

        def add_terms(node: dict) -> None:
            for t in [node.get("label", "")] + list(node.get("aliases") or []):
                t = str(t).strip()
                if t and t.lower() not in {x.lower() for x in terms}:
                    terms.append(t)

        for sid in seeds:
            node = self.nodes[sid]
            add_terms(node)
            for doc in node.get("docs") or []:
                boosts[doc] += per_doc
            for nb, _rel in self.adj.get(sid, []):
                if "#" in nb and nb not in self.nodes:  # edge straight to a document chunk
                    boosts[nb] += rel_hop
                    continue
                if nb not in self.nodes or nb in reached:
                    continue
                reached.append(nb)
                nb_node = self.nodes[nb]
                if nb_node.get("type") in ("doc",):
                    boosts[nb] += rel_hop
                    continue
                add_terms(nb_node)
                if hops >= 1:
                    for doc in nb_node.get("docs") or []:
                        boosts[doc] += rel_hop
                for nb2, _rel2 in self.adj.get(nb, []):
                    if "#" in nb2 and nb2 not in self.nodes:
                        boosts[nb2] += rel_hop * 0.5
        return KGExpansion(seeds=list(seeds), reached=reached, terms=terms, doc_boosts=dict(boosts))
