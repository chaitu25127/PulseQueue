"""Hybrid evidence retriever over the curated protocol corpus.

Always available : BM25 (lexical) + TF-IDF vector cosine, fused with Reciprocal
                   Rank Fusion, then a small curated knowledge-graph boost.
Optional         : local dense sentence embeddings (sentence-transformers
                   all-MiniLM-L6-v2) when EMBEDDING_BACKEND=auto|sentence_transformers.
                   If loading or encoding fails, the retriever falls back to the
                   lexical vector space, records the error, and the app reports
                   DEGRADED MODE explicitly instead of failing silently.

Retrieval never decides priority; it only supplies citable evidence chunks that
the explanation step may cite as [E1]..[Ek].
"""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from ..clinical import thresholds as T
from .kg import ClinicalKG
from .loader import EvidenceChunk, load_chunks

RRF_K = 60
_TOKEN_RX = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RX.findall((text or "").lower())


class HybridRetriever:
    def __init__(
        self,
        chunks: list[EvidenceChunk],
        kg: ClinicalKG,
        *,
        embedding_backend: str = "tfidf",
        sentence_model: str = "all-MiniLM-L6-v2",
    ):
        if not chunks:
            raise ValueError("No protocol chunks loaded; cannot build retriever.")
        self.chunks = list(chunks)
        self.by_id = {c.id: c for c in self.chunks}
        self.kg = kg
        self.requested_backend = embedding_backend
        self.sentence_model = sentence_model

        # BM25 index (title weighted by repeating it)
        corpus = [self._chunk_index_text(c) for c in self.chunks]
        self._bm25 = BM25Okapi([_tokens(t) for t in corpus])

        # TF-IDF vector space (always built: it is the fallback vector backend)
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self._tfidf_matrix = self._tfidf.fit_transform(corpus)

        self.dense_model = None
        self._dense_matrix: np.ndarray | None = None
        self.dense_error: str | None = None
        if embedding_backend in ("auto", "sentence_transformers"):
            self._try_init_dense()
        self.backend = "dense+bm25" if self.dense_model is not None else "tfidf+bm25"
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ setup
    def _chunk_index_text(self, c: EvidenceChunk) -> str:
        return f"{c.title}. {c.title}. {c.text}"

    def _try_init_dense(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            model = SentenceTransformer(self.sentence_model, device="cpu")
            emb = model.encode(
                [self._chunk_index_text(c) for c in self.chunks],
                normalize_embeddings=True, show_progress_bar=False,
            )
            self.dense_model = model
            self._dense_matrix = np.asarray(emb, dtype=float)
        except Exception as exc:  # fallback, never crash the app
            self.dense_model = None
            self._dense_matrix = None
            self.dense_error = f"{type(exc).__name__}: {str(exc)[:160]}"

    @property
    def degraded(self) -> bool:
        return self.requested_backend in ("auto", "sentence_transformers") and self.dense_model is None

    # ------------------------------------------------------------------ query building
    def build_query(
        self,
        *,
        complaint_category: str | None = None,
        red_flags: Iterable[str] | None = None,
        history: Iterable[str] | None = None,
        missing_core: Iterable[str] | None = None,
        news2_total: int | None = None,
        news2_band: str | None = None,
        qsofa_score: int | None = None,
        deteriorating: bool = False,
        trend_summary: str | None = None,
    ) -> dict[str, Any]:
        red_flags = list(red_flags or [])
        missing_core = list(missing_core or [])
        history = list(history or [])
        parts: list[str] = []
        if complaint_category:
            parts.append(T.HUMAN_LABELS.get(complaint_category, complaint_category.replace("_", " ")))
        for rf in red_flags:
            parts.append("red flag " + T.HUMAN_LABELS.get(rf, rf.replace("_", " ")))
        if news2_total is not None:
            parts.append(f"NEWS2 score {news2_total} {news2_band or ''}".strip())
        if qsofa_score is not None and qsofa_score >= 2:
            parts.append(f"qSOFA {qsofa_score} positive")
        if missing_core:
            parts.append("missing vitals " + " ".join(T.VITAL_LABELS.get(m, m) for m in missing_core))
        if deteriorating:
            parts.append("deteriorating trend escalation" + (f" {trend_summary}" if trend_summary else ""))
        for h in history[:4]:
            parts.append(T.HUMAN_LABELS.get(h, h))
        if not parts:
            parts.append("queue priority review")
        base_query = " ; ".join(parts)

        seeds = self.kg.build_seeds(
            complaint_category=complaint_category, red_flags=red_flags, history=history[:4],
            missing_core=missing_core, deteriorating=deteriorating,
            qsofa_positive=bool(qsofa_score is not None and qsofa_score >= 2),
        )
        expansion = self.kg.expand(seeds)
        # KG query expansion: aliases are appended (they are unseen lexical variants)
        expanded = base_query + " ; " + " ; ".join(expansion.terms[:14])
        return {"base": base_query, "expanded": expanded, "expansion": expansion}

    # ------------------------------------------------------------------ scoring
    def _ranks(self, scores: np.ndarray) -> list[int]:
        """Return rank positions (1-based) per chunk index with deterministic tie-break."""
        order = sorted(range(len(self.chunks)), key=lambda i: (-float(scores[i]), i))
        ranks = [0] * len(self.chunks)
        for pos, i in enumerate(order, start=1):
            ranks[i] = pos
        return ranks

    def retrieve(self, *, top_k: int = 3, **context: Any) -> dict[str, Any]:
        top_k = max(1, min(int(top_k), 6))
        q = self.build_query(**context)
        query_text = q["expanded"]
        base_text = q["base"]
        expansion = q["expansion"]

        bm25_scores = np.asarray(self._bm25.get_scores(_tokens(query_text)), dtype=float)
        bm25_ranks = self._ranks(bm25_scores)

        # vector channel: dense if available, otherwise TF-IDF
        vector_kind = "tfidf"
        if self.dense_model is not None and self._dense_matrix is not None:
            try:
                qv = self.dense_model.encode([query_text], normalize_embeddings=True, show_progress_bar=False)
                vec_scores = np.asarray(self._dense_matrix @ np.asarray(qv[0], dtype=float), dtype=float)
                vector_kind = "dense"
            except Exception as exc:  # runtime fallback if encoding fails
                self.dense_model = None
                self._dense_matrix = None
                self.dense_error = f"{type(exc).__name__}: {str(exc)[:160]}"
                self.backend = "tfidf+bm25"
                vec_scores = self._tfidf_scores(base_text)
        else:
            vec_scores = self._tfidf_scores(base_text)
        vec_ranks = self._ranks(vec_scores)

        w_bm25, w_vec = 1.0, 1.0
        results = []
        for i, c in enumerate(self.chunks):
            rrf = w_bm25 / (RRF_K + bm25_ranks[i]) + w_vec / (RRF_K + vec_ranks[i])
            kg_boost = float(expansion.doc_boosts.get(c.id, 0.0))
            score = rrf + kg_boost
            sources = []
            if bm25_ranks[i] <= top_k * 2:
                sources.append("bm25")
            if vec_ranks[i] <= top_k * 2:
                sources.append(vector_kind)
            if kg_boost > 0:
                sources.append("kg")
            results.append({
                "_idx": i, "chunk_id": c.id, "doc": c.doc, "doc_title": c.doc_title,
                "title": c.title, "text": c.text, "score": round(float(score), 5),
                "rrf": round(float(rrf), 5), "kg_boost": round(kg_boost, 5),
                "sources": sources,
            })
        results.sort(key=lambda r: (-r["score"], r["_idx"]))
        top = results[:top_k]
        evidence = []
        for pos, item in enumerate(top, start=1):
            evidence.append({
                "id": f"E{pos}", "chunk_id": item["chunk_id"], "doc": item["doc"],
                "doc_title": item["doc_title"], "title": item["title"], "text": item["text"],
                "score": item["score"], "rrf": item["rrf"], "kg_boost": item["kg_boost"],
                "sources": item["sources"],
            })
        return {
            "evidence": evidence,
            "retrieval": {
                "backend": self.backend,
                "vector_channel": vector_kind,
                "dense_requested": self.requested_backend,
                "dense_available": self.dense_model is not None,
                "dense_error": self.dense_error,
                "degraded": self.degraded,
                "kg_version": self.kg.version,
                "fusion": "RRF(k=60; bm25=1.0, vector=1.0) + KG 1-hop boost",
                "query": q["base"],
                "kg": expansion.to_dict(),
            },
        }

    def _tfidf_scores(self, base_query: str) -> np.ndarray:
        qv = self._tfidf.transform([base_query])
        sims = linear_kernel(qv, self._tfidf_matrix).ravel()
        return np.asarray(sims, dtype=float)

    def stats(self) -> dict[str, Any]:
        return {
            "chunks": len(self.chunks),
            "docs": len({c.doc for c in self.chunks}),
            "backend": self.backend,
            "vector_channel": "dense" if self.dense_model is not None else "tfidf",
            "dense_requested": self.requested_backend,
            "dense_available": self.dense_model is not None,
            "dense_error": self.dense_error,
            "degraded": self.degraded,
            "kg_version": self.kg.version,
            "kg_nodes": len(self.kg.nodes),
        }


def build_default_retriever(data_dir: Path, embedding_backend: str = "tfidf", sentence_model: str = "all-MiniLM-L6-v2") -> HybridRetriever:
    chunks = load_chunks(data_dir / "protocols")
    kg = ClinicalKG(data_dir / "kg" / "clinical_kg.json")
    return HybridRetriever(chunks, kg, embedding_backend=embedding_backend, sentence_model=sentence_model)
