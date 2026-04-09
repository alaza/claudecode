"""
LLM-Guided Lifecycle-Aware Clustering System

Main orchestrator that ties together:
  - ChatSegmenter   : multi-turn chat → concern segments
  - ServiceGroupClassifier : concern → cloud service group
  - TopicClusterer  : segments → UMAP+HDBSCAN topic clusters
  - IncrementalClusterer   : new segments → existing or new clusters
  - ClusterRefiner  : DBI/Silhouette/cohesion monitoring + LLM splitting

Reference: "LLM-Guided Lifecycle-Aware Clustering of Multi-Turn Customer
Support Conversations", IJCNLP-AACL 2025
"""

import json
from dataclasses import dataclass, field
from datetime import datetime

import anthropic
from sentence_transformers import SentenceTransformer

from classifier import ServiceGroupClassifier
from clusterer import ClusteringResult, TopicCluster, TopicClusterer
from incremental import AssignmentResult, IncrementalClusterer
from refiner import ClusterRefiner, QualityReport
from segmenter import ChatSegmenter, ConcernSegment


@dataclass
class SystemState:
    """Persistent state of the clustering system."""
    clusters: list[TopicCluster] = field(default_factory=list)
    segments_map: dict[str, ConcernSegment] = field(default_factory=dict)
    service_group_map: dict[str, str] = field(default_factory=dict)  # seg_id → group
    quality_reports: list[QualityReport] = field(default_factory=list)
    last_refined: datetime | None = None
    total_chats_processed: int = 0
    total_segments_processed: int = 0


@dataclass
class ProcessingResult:
    chat_id: str
    segments: list[ConcernSegment]
    assignments: list[AssignmentResult]
    new_clusters_formed: int
    service_groups: dict[str, str]  # seg_id → group


class LifecycleAwareClusteringSystem:
    """
    End-to-end system for lifecycle-aware clustering of customer support
    conversations.

    Workflow for new chats (online / incremental):
      1. Segment chat into concerns
      2. Deduplicate via contrastive filtering
      3. Classify each concern to a service group
      4. Assign to existing clusters (or form new ones) incrementally

    Batch initialization workflow:
      1. Segment and classify a corpus of historical chats
      2. Run full UMAP+HDBSCAN per service group
      3. Label clusters with LLM

    Refinement (called periodically, e.g. daily):
      1. Audit all clusters with quality metrics
      2. LLM-split degraded clusters
    """

    def __init__(
        self,
        anthropic_api_key: str | None = None,
        llm_model: str = "claude-sonnet-4-6",
        embed_model: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.75,
        dbi_threshold: float = 1.5,
        sil_threshold: float = 0.2,
        coh_threshold: float = 0.5,
    ):
        self.client = anthropic.Anthropic(api_key=anthropic_api_key)
        self.encoder = SentenceTransformer(embed_model)

        self.segmenter = ChatSegmenter(self.client, model=llm_model)
        self.classifier = ServiceGroupClassifier(self.client, model=llm_model)
        self.topic_clusterer = TopicClusterer(
            self.client,
            embed_model=embed_model,
            llm_model=llm_model,
        )
        self.refiner = ClusterRefiner(
            self.client,
            llm_model=llm_model,
            dbi_threshold=dbi_threshold,
            sil_threshold=sil_threshold,
            coh_threshold=coh_threshold,
        )
        self.state = SystemState()
        self._incremental: IncrementalClusterer | None = None
        self._similarity_threshold = similarity_threshold

    # ------------------------------------------------------------------
    # Batch initialization
    # ------------------------------------------------------------------

    def initialize_from_corpus(
        self, chats: list[dict], show_progress: bool = True
    ) -> dict[str, ClusteringResult]:
        """
        Initialize clusters from a historical corpus of chats.

        Args:
            chats: list of {"id": str, "turns": [{"role": str, "content": str}]}

        Returns:
            Mapping of service_group → ClusteringResult
        """
        all_segments: list[ConcernSegment] = []

        for chat in chats:
            chat_id = chat["id"]
            turns = self.segmenter.parse_chat if False else None  # use module fn
            from segmenter import parse_chat
            chat_turns = parse_chat(chat["turns"], chat_id)
            segs = self.segmenter.segment(chat_turns, chat_id)
            segs = self.segmenter.contrastive_filter(segs)
            all_segments.extend(segs)
            for seg in segs:
                self.state.segments_map[seg.segment_id] = seg
            self.state.total_chats_processed += 1

        # Batch classify
        groups = self.classifier.classify_batch(all_segments)
        group_buckets: dict[str, list[ConcernSegment]] = {}
        for seg, (group, _conf) in zip(all_segments, groups):
            self.state.service_group_map[seg.segment_id] = group
            group_buckets.setdefault(group, []).append(seg)

        # Cluster per service group
        results: dict[str, ClusteringResult] = {}
        for group, segs in group_buckets.items():
            result = self.topic_clusterer.cluster(segs, group)
            results[group] = result
            self.state.clusters.extend(result.clusters)

        self.state.total_segments_processed += len(all_segments)
        self._init_incremental()
        return results

    # ------------------------------------------------------------------
    # Online / incremental processing
    # ------------------------------------------------------------------

    def process_chat(self, chat: dict) -> ProcessingResult:
        """
        Process a single new chat in real-time (incremental mode).

        Args:
            chat: {"id": str, "turns": [{"role": str, "content": str}]}
        """
        from segmenter import parse_chat

        chat_id = chat["id"]
        chat_turns = parse_chat(chat["turns"], chat_id)
        segments = self.segmenter.segment(chat_turns, chat_id)
        segments = self.segmenter.contrastive_filter(segments)

        groups = self.classifier.classify_batch(segments)
        service_groups: dict[str, str] = {}
        for seg, (group, _) in zip(segments, groups):
            service_groups[seg.segment_id] = group
            self.state.service_group_map[seg.segment_id] = group
            self.state.segments_map[seg.segment_id] = seg

        # Ensure embeddings exist
        for seg in segments:
            if seg.embedding is None:
                seg.embedding = self.encoder.encode([seg.concern_summary])[0].tolist()

        if self._incremental is None:
            self._init_incremental()

        assignments: list[AssignmentResult] = []
        new_clusters_formed = 0
        for seg in segments:
            result = self._incremental.assign(seg)
            assignments.append(result)
            if result.is_new_cluster:
                new_clusters_formed += 1

        # Sync updated cluster list back to state
        self.state.clusters = self._incremental.clusters
        self.state.total_chats_processed += 1
        self.state.total_segments_processed += len(segments)

        return ProcessingResult(
            chat_id=chat_id,
            segments=segments,
            assignments=assignments,
            new_clusters_formed=new_clusters_formed,
            service_groups=service_groups,
        )

    # ------------------------------------------------------------------
    # Adaptive refinement
    # ------------------------------------------------------------------

    def run_refinement(self) -> list[QualityReport]:
        """
        Audit all clusters and split degraded ones.
        Should be called periodically (e.g. after every 500 new chats or daily).
        """
        updated, reports = self.refiner.audit_and_refine_all(
            self.state.clusters, self.state.segments_map
        )
        self.state.clusters = updated
        self.state.quality_reports = reports
        self.state.last_refined = datetime.utcnow()
        # Re-init incremental with updated clusters
        self._init_incremental()
        return reports

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """Return a JSON-serializable summary of the system state."""
        cluster_info = []
        for c in self.state.clusters:
            cluster_info.append({
                "cluster_id": c.cluster_id,
                "label": c.label,
                "service_group": c.service_group,
                "size": len(c.segment_ids),
                "cohesion": round(c.cohesion, 3),
            })
        return {
            "total_chats_processed": self.state.total_chats_processed,
            "total_segments_processed": self.state.total_segments_processed,
            "total_clusters": len(self.state.clusters),
            "last_refined": (
                self.state.last_refined.isoformat()
                if self.state.last_refined else None
            ),
            "clusters": cluster_info,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _init_incremental(self) -> None:
        self._incremental = IncrementalClusterer(
            client=self.client,
            clusters=self.state.clusters,
            encoder=self.encoder,
            similarity_threshold=self._similarity_threshold,
        )
