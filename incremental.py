"""
Incremental Clustering Module

Assigns new concern segments to existing clusters using LLM-based
semantic matching, without requiring full re-clustering. New clusters
are formed when no suitable existing cluster is found.
"""

import json
import re
from dataclasses import dataclass

import anthropic
import numpy as np
from sentence_transformers import SentenceTransformer

from clusterer import TopicCluster
from segmenter import ConcernSegment

MATCH_PROMPT = """\
You are deciding whether a new customer support concern belongs to an existing
topic cluster or represents a genuinely new issue category.

New concern: {concern}

Existing clusters:
{clusters}

Rules:
- Choose the best matching cluster if the concern clearly fits its theme.
- Return "new_cluster" if no cluster is a good fit (threshold: semantic
  similarity should be obvious, not forced).

Return ONLY valid JSON:
{{"decision": "<cluster_id or 'new_cluster'>", "confidence": <0.0-1.0>}}
"""

NEW_CLUSTER_LABEL_PROMPT = """\
Generate a short (3-6 word) label for a new topic cluster based on this
customer concern:

{concern}

Return ONLY valid JSON: {{"label": "<short label>"}}
"""


@dataclass
class AssignmentResult:
    segment_id: str
    cluster_id: int | str  # int for existing, "new_<n>" for new
    is_new_cluster: bool
    confidence: float


class IncrementalClusterer:
    """
    Assigns new concerns to existing clusters or creates new ones.

    Uses a two-stage approach:
    1. Cosine similarity pre-filter: if max sim > threshold, assign directly.
    2. LLM semantic matching for ambiguous cases.
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        clusters: list[TopicCluster],
        encoder: SentenceTransformer,
        llm_model: str = "claude-sonnet-4-6",
        similarity_threshold: float = 0.75,
        llm_fallback_threshold: float = 0.50,
    ):
        self.client = client
        self.llm_model = llm_model
        self.encoder = encoder
        self.similarity_threshold = similarity_threshold
        self.llm_fallback_threshold = llm_fallback_threshold
        self._clusters = list(clusters)
        self._new_cluster_counter = 0

        # Pre-compute centroids as unit vectors for fast cosine similarity
        self._centroids: list[np.ndarray] = []
        for c in self._clusters:
            if c.centroid is not None:
                norm = np.linalg.norm(c.centroid)
                self._centroids.append(c.centroid / (norm + 1e-8))
            else:
                self._centroids.append(None)

    def assign(self, segment: ConcernSegment) -> AssignmentResult:
        """Assign a single new concern segment to a cluster."""
        emb = np.array(self.encoder.encode([segment.concern_summary])[0])
        emb_norm = emb / (np.linalg.norm(emb) + 1e-8)

        # Stage 1: fast cosine similarity check
        best_idx, best_sim = self._find_best_match(emb_norm)

        if best_sim >= self.similarity_threshold and best_idx is not None:
            cluster = self._clusters[best_idx]
            self._update_centroid(best_idx, emb)
            cluster.segment_ids.append(segment.segment_id)
            return AssignmentResult(
                segment_id=segment.segment_id,
                cluster_id=cluster.cluster_id,
                is_new_cluster=False,
                confidence=float(best_sim),
            )

        # Stage 2: LLM semantic matching for ambiguous cases
        if best_sim >= self.llm_fallback_threshold and self._clusters:
            decision, confidence = self._llm_match(segment)
            if decision != "new_cluster":
                match_idx = self._find_cluster_by_id(decision)
                if match_idx is not None:
                    cluster = self._clusters[match_idx]
                    self._update_centroid(match_idx, emb)
                    cluster.segment_ids.append(segment.segment_id)
                    return AssignmentResult(
                        segment_id=segment.segment_id,
                        cluster_id=cluster.cluster_id,
                        is_new_cluster=False,
                        confidence=confidence,
                    )

        # Create a new cluster
        return self._create_new_cluster(segment, emb)

    def _find_best_match(
        self, emb_norm: np.ndarray
    ) -> tuple[int | None, float]:
        best_idx = None
        best_sim = -1.0
        for i, c in enumerate(self._centroids):
            if c is None:
                continue
            sim = float(np.dot(emb_norm, c))
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        return best_idx, best_sim

    def _llm_match(self, segment: ConcernSegment) -> tuple[str, float]:
        cluster_descriptions = "\n".join(
            f"- id={c.cluster_id}: {c.label} (service: {c.service_group})"
            for c in self._clusters
        )
        prompt = MATCH_PROMPT.format(
            concern=segment.concern_summary,
            clusters=cluster_descriptions,
        )
        resp = self.client.messages.create(
            model=self.llm_model,
            max_tokens=128,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        parsed = json.loads(raw)
        return str(parsed.get("decision", "new_cluster")), float(parsed.get("confidence", 0.5))

    def _find_cluster_by_id(self, cluster_id_str: str) -> int | None:
        try:
            cid = int(cluster_id_str)
        except (ValueError, TypeError):
            return None
        for i, c in enumerate(self._clusters):
            if c.cluster_id == cid:
                return i
        return None

    def _update_centroid(self, idx: int, new_emb: np.ndarray) -> None:
        """Running average centroid update."""
        old = self._clusters[idx].centroid
        n = len(self._clusters[idx].segment_ids)
        if old is None:
            self._clusters[idx].centroid = new_emb
        else:
            updated = (old * n + new_emb) / (n + 1)
            self._clusters[idx].centroid = updated
            norm = np.linalg.norm(updated)
            self._centroids[idx] = updated / (norm + 1e-8)

    def _create_new_cluster(
        self, segment: ConcernSegment, emb: np.ndarray
    ) -> AssignmentResult:
        self._new_cluster_counter += 1
        new_id = f"new_{self._new_cluster_counter}"

        # LLM label for the new cluster
        prompt = NEW_CLUSTER_LABEL_PROMPT.format(concern=segment.concern_summary)
        resp = self.client.messages.create(
            model=self.llm_model,
            max_tokens=64,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        try:
            label = json.loads(raw)["label"]
        except Exception:
            label = segment.concern_summary[:40]

        new_cluster = TopicCluster(
            cluster_id=new_id,
            label=label,
            service_group=segment.service_keywords[0] if segment.service_keywords else "other",
            segment_ids=[segment.segment_id],
            centroid=emb,
        )
        self._clusters.append(new_cluster)
        norm = np.linalg.norm(emb)
        self._centroids.append(emb / (norm + 1e-8))

        return AssignmentResult(
            segment_id=segment.segment_id,
            cluster_id=new_id,
            is_new_cluster=True,
            confidence=1.0,
        )

    @property
    def clusters(self) -> list[TopicCluster]:
        return self._clusters
