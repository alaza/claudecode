"""
Topic Clustering Module

Creates interpretable topic clusters from concern segments using
UMAP dimensionality reduction followed by HDBSCAN density clustering,
with LLM-generated cluster labels.
"""

import json
import re
from dataclasses import dataclass, field

import anthropic
import hdbscan
import numpy as np
import umap
from sentence_transformers import SentenceTransformer
from sklearn.metrics import davies_bouldin_score, silhouette_score

from segmenter import ConcernSegment


@dataclass
class TopicCluster:
    cluster_id: int
    label: str
    service_group: str
    segment_ids: list[str] = field(default_factory=list)
    centroid: np.ndarray | None = None
    # Quality metrics
    cohesion: float = 0.0
    silhouette: float = 0.0


@dataclass
class ClusteringResult:
    clusters: list[TopicCluster]
    noise_segment_ids: list[str]  # HDBSCAN label == -1
    dbi: float  # Davies-Bouldin Index (lower = better)
    silhouette: float  # Silhouette Score (higher = better)
    embeddings: np.ndarray | None = None
    reduced_embeddings: np.ndarray | None = None


LABEL_PROMPT = """\
You are labeling a cluster of cloud customer support concerns.
Here are representative summaries from the cluster:

{summaries}

Produce a short (3-6 word) cluster label that captures the common theme.
Return ONLY valid JSON: {{"label": "<short label>"}}
"""


class TopicClusterer:
    """
    Full clustering pipeline:
      1. Embed concern summaries with sentence-transformers
      2. Reduce dimensions with UMAP
      3. Cluster with HDBSCAN
      4. Label clusters with LLM
      5. Compute quality metrics
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        embed_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "claude-sonnet-4-6",
        umap_n_components: int = 10,
        umap_n_neighbors: int = 15,
        hdbscan_min_cluster_size: int = 5,
        hdbscan_min_samples: int = 3,
    ):
        self.client = client
        self.llm_model = llm_model
        self.encoder = SentenceTransformer(embed_model)
        self.umap_n_components = umap_n_components
        self.umap_n_neighbors = umap_n_neighbors
        self.hdbscan_min_cluster_size = hdbscan_min_cluster_size
        self.hdbscan_min_samples = hdbscan_min_samples

    def embed(self, segments: list[ConcernSegment]) -> np.ndarray:
        """Encode concern summaries into dense embeddings."""
        texts = [seg.concern_summary for seg in segments]
        embeddings = self.encoder.encode(texts, show_progress_bar=False)
        for seg, emb in zip(segments, embeddings):
            seg.embedding = emb.tolist()
        return embeddings

    def reduce(self, embeddings: np.ndarray) -> np.ndarray:
        """UMAP dimensionality reduction."""
        n_components = min(self.umap_n_components, embeddings.shape[0] - 2)
        reducer = umap.UMAP(
            n_components=max(2, n_components),
            n_neighbors=min(self.umap_n_neighbors, embeddings.shape[0] - 1),
            metric="cosine",
            random_state=42,
        )
        return reducer.fit_transform(embeddings)

    def cluster(
        self,
        segments: list[ConcernSegment],
        service_group: str,
    ) -> ClusteringResult:
        """Run the full clustering pipeline for a service group's segments."""
        if len(segments) < 2:
            # Not enough data to cluster
            cluster = TopicCluster(
                cluster_id=0,
                label="singleton",
                service_group=service_group,
                segment_ids=[s.segment_id for s in segments],
            )
            return ClusteringResult(
                clusters=[cluster],
                noise_segment_ids=[],
                dbi=0.0,
                silhouette=0.0,
            )

        embeddings = self.embed(segments)
        reduced = self.reduce(embeddings)

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min(self.hdbscan_min_cluster_size, max(2, len(segments) // 5)),
            min_samples=min(self.hdbscan_min_samples, max(1, len(segments) // 10)),
            metric="euclidean",
            cluster_selection_method="eom",
        )
        labels = clusterer.fit_predict(reduced)

        # Separate noise from clustered points
        noise_ids = [
            seg.segment_id for seg, lbl in zip(segments, labels) if lbl == -1
        ]
        valid_mask = labels != -1

        clusters_dict: dict[int, list[int]] = {}
        for idx, lbl in enumerate(labels):
            if lbl >= 0:
                clusters_dict.setdefault(lbl, []).append(idx)

        # Compute global quality metrics
        dbi = 0.0
        sil = 0.0
        if len(set(labels[valid_mask])) >= 2:
            dbi = davies_bouldin_score(reduced[valid_mask], labels[valid_mask])
            sil = silhouette_score(reduced[valid_mask], labels[valid_mask])

        # Build TopicCluster objects with LLM labels
        topic_clusters: list[TopicCluster] = []
        for cid, indices in clusters_dict.items():
            cluster_segs = [segments[i] for i in indices]
            cluster_embs = embeddings[indices]
            centroid = cluster_embs.mean(axis=0)
            cohesion = float(np.mean(
                [np.dot(e, centroid) / (np.linalg.norm(e) * np.linalg.norm(centroid) + 1e-8)
                 for e in cluster_embs]
            ))

            # LLM label from up to 5 representative summaries
            sample_summaries = [seg.concern_summary for seg in cluster_segs[:5]]
            label = self._generate_label(sample_summaries)

            tc = TopicCluster(
                cluster_id=cid,
                label=label,
                service_group=service_group,
                segment_ids=[seg.segment_id for seg in cluster_segs],
                centroid=centroid,
                cohesion=cohesion,
                silhouette=sil,
            )
            topic_clusters.append(tc)

        return ClusteringResult(
            clusters=topic_clusters,
            noise_segment_ids=noise_ids,
            dbi=dbi,
            silhouette=sil,
            embeddings=embeddings,
            reduced_embeddings=reduced,
        )

    def _generate_label(self, summaries: list[str]) -> str:
        prompt = LABEL_PROMPT.format(summaries="\n".join(f"- {s}" for s in summaries))
        resp = self.client.messages.create(
            model=self.llm_model,
            max_tokens=64,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        try:
            return json.loads(raw)["label"]
        except Exception:
            return raw[:60]
