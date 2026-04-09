"""
Adaptive Cluster Refinement Module

Monitors DBI, Silhouette, and cohesion scores to detect cluster drift.
Flags degraded clusters and uses LLM-based splitting to restore quality
without full re-clustering.
"""

import json
import re
from dataclasses import dataclass

import anthropic
import numpy as np
from sklearn.metrics import davies_bouldin_score, silhouette_score

from clusterer import TopicCluster
from segmenter import ConcernSegment

SPLIT_PROMPT = """\
A topic cluster has degraded in quality, suggesting it contains multiple
distinct sub-topics that should be separated.

Cluster label: {label}
Cluster service group: {service_group}

Concern summaries in the cluster:
{summaries}

Your task: split these concerns into 2-4 coherent sub-clusters.
Assign every concern to exactly one sub-cluster.
Give each sub-cluster a short (3-6 word) label.

Return ONLY valid JSON:
{{
  "sub_clusters": [
    {{
      "label": "<short label>",
      "concern_ids": [<list of 0-based indices from the summaries above>]
    }}
  ]
}}
"""


@dataclass
class QualityReport:
    cluster_id: int | str
    dbi: float
    silhouette: float
    cohesion: float
    needs_refinement: bool
    reason: str


@dataclass
class RefinementResult:
    original_cluster_id: int | str
    new_clusters: list[TopicCluster]
    quality_before: QualityReport
    was_split: bool


class ClusterRefiner:
    """
    Monitors cluster quality and triggers LLM-based splitting when metrics
    indicate cluster drift or degradation.

    Thresholds (configurable):
    - DBI > dbi_threshold       → flag for refinement
    - Silhouette < sil_threshold → flag for refinement
    - Cohesion < coh_threshold   → flag for refinement
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        llm_model: str = "claude-sonnet-4-6",
        dbi_threshold: float = 1.5,
        sil_threshold: float = 0.2,
        coh_threshold: float = 0.5,
        min_cluster_size_to_split: int = 6,
    ):
        self.client = client
        self.llm_model = llm_model
        self.dbi_threshold = dbi_threshold
        self.sil_threshold = sil_threshold
        self.coh_threshold = coh_threshold
        self.min_cluster_size_to_split = min_cluster_size_to_split

    def compute_cluster_quality(
        self,
        cluster: TopicCluster,
        segments_map: dict[str, ConcernSegment],
    ) -> QualityReport:
        """Compute quality metrics for a single cluster."""
        segs = [segments_map[sid] for sid in cluster.segment_ids if sid in segments_map]
        embeddings = np.array([seg.embedding for seg in segs if seg.embedding is not None])

        if len(embeddings) < 2:
            return QualityReport(
                cluster_id=cluster.cluster_id,
                dbi=0.0,
                silhouette=1.0,
                cohesion=1.0,
                needs_refinement=False,
                reason="too small to evaluate",
            )

        centroid = embeddings.mean(axis=0)
        # Cosine cohesion
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        cen_norm = np.linalg.norm(centroid)
        cosines = (embeddings / (norms + 1e-8)) @ (centroid / (cen_norm + 1e-8))
        cohesion = float(cosines.mean())

        # DBI and Silhouette require multiple clusters; approximate within-cluster
        # using pairwise distances as a proxy when only one cluster is evaluated.
        if len(embeddings) >= 3:
            # Use dummy labels for within-cluster silhouette (all same label → -1
            # trick: we compute pairwise and use mean distance instead)
            from sklearn.metrics import pairwise_distances
            dists = pairwise_distances(embeddings, metric="cosine")
            np.fill_diagonal(dists, 0)
            mean_intra = float(dists.mean())
            # Use cohesion-derived DBI proxy
            dbi_proxy = mean_intra / (cohesion + 1e-8)
            sil_proxy = cohesion - mean_intra  # simplified
        else:
            dbi_proxy = 0.0
            sil_proxy = cohesion

        reasons = []
        if dbi_proxy > self.dbi_threshold:
            reasons.append(f"DBI={dbi_proxy:.2f}>{self.dbi_threshold}")
        if sil_proxy < self.sil_threshold:
            reasons.append(f"Sil={sil_proxy:.2f}<{self.sil_threshold}")
        if cohesion < self.coh_threshold:
            reasons.append(f"Cohesion={cohesion:.2f}<{self.coh_threshold}")

        needs = bool(reasons) and len(segs) >= self.min_cluster_size_to_split
        return QualityReport(
            cluster_id=cluster.cluster_id,
            dbi=dbi_proxy,
            silhouette=sil_proxy,
            cohesion=cohesion,
            needs_refinement=needs,
            reason="; ".join(reasons) if reasons else "healthy",
        )

    def refine(
        self,
        cluster: TopicCluster,
        segments_map: dict[str, ConcernSegment],
        quality: QualityReport,
    ) -> RefinementResult:
        """
        Split a degraded cluster into sub-clusters using LLM guidance.
        Returns the original cluster if splitting is not beneficial.
        """
        if not quality.needs_refinement:
            return RefinementResult(
                original_cluster_id=cluster.cluster_id,
                new_clusters=[cluster],
                quality_before=quality,
                was_split=False,
            )

        segs = [segments_map[sid] for sid in cluster.segment_ids if sid in segments_map]
        summaries_text = "\n".join(f"{i}. {seg.concern_summary}" for i, seg in enumerate(segs))

        prompt = SPLIT_PROMPT.format(
            label=cluster.label,
            service_group=cluster.service_group,
            summaries=summaries_text,
        )
        resp = self.client.messages.create(
            model=self.llm_model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return RefinementResult(
                original_cluster_id=cluster.cluster_id,
                new_clusters=[cluster],
                quality_before=quality,
                was_split=False,
            )

        sub_clusters_data = parsed.get("sub_clusters", [])
        if len(sub_clusters_data) <= 1:
            return RefinementResult(
                original_cluster_id=cluster.cluster_id,
                new_clusters=[cluster],
                quality_before=quality,
                was_split=False,
            )

        new_clusters: list[TopicCluster] = []
        base_id = str(cluster.cluster_id)
        for sub_idx, sub in enumerate(sub_clusters_data):
            concern_indices = sub.get("concern_ids", [])
            sub_segs = [segs[i] for i in concern_indices if i < len(segs)]
            if not sub_segs:
                continue

            sub_embs = np.array([s.embedding for s in sub_segs if s.embedding])
            centroid = sub_embs.mean(axis=0) if len(sub_embs) > 0 else None

            tc = TopicCluster(
                cluster_id=f"{base_id}_split_{sub_idx}",
                label=sub.get("label", f"{cluster.label} sub-{sub_idx}"),
                service_group=cluster.service_group,
                segment_ids=[s.segment_id for s in sub_segs],
                centroid=centroid,
            )
            new_clusters.append(tc)

        return RefinementResult(
            original_cluster_id=cluster.cluster_id,
            new_clusters=new_clusters,
            quality_before=quality,
            was_split=True,
        )

    def audit_and_refine_all(
        self,
        clusters: list[TopicCluster],
        segments_map: dict[str, ConcernSegment],
    ) -> tuple[list[TopicCluster], list[QualityReport]]:
        """
        Audit all clusters, refine degraded ones, and return updated cluster
        list along with quality reports.
        """
        updated_clusters: list[TopicCluster] = []
        reports: list[QualityReport] = []

        for cluster in clusters:
            report = self.compute_cluster_quality(cluster, segments_map)
            reports.append(report)

            if report.needs_refinement:
                result = self.refine(cluster, segments_map, report)
                updated_clusters.extend(result.new_clusters)
            else:
                updated_clusters.append(cluster)

        return updated_clusters, reports
