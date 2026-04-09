"""
Service Group Classification Module

Assigns each concern segment to a predefined cloud service group using
a zero-shot LLM classifier. Groups mirror the taxonomy used in the paper
(compute, networking, storage, identity, billing, kubernetes, databases,
monitoring, security, other).
"""

import json
import re

import anthropic

from segmenter import ConcernSegment

# Cloud service group taxonomy
SERVICE_GROUPS = [
    "compute",
    "networking",
    "storage",
    "identity_and_access",
    "billing",
    "kubernetes",
    "databases",
    "monitoring_and_logging",
    "security",
    "other",
]


class ServiceGroupClassifier:
    """
    Zero-shot LLM classifier mapping concerns to cloud service groups.

    Target F1 ≥ 0.85 per the paper.
    """

    CLASSIFY_PROMPT = """\
You are a cloud support triage system. Classify the following customer concern
into exactly one cloud service group.

Available groups:
{groups}

Concern summary: {summary}
Keywords: {keywords}

Return ONLY valid JSON:
{{"service_group": "<group>", "confidence": <0.0-1.0>}}
"""

    BATCH_CLASSIFY_PROMPT = """\
You are a cloud support triage system. Classify each customer concern into
exactly one cloud service group.

Available groups:
{groups}

Concerns (JSON array):
{concerns}

Return ONLY a valid JSON array with one object per concern, preserving order:
[
  {{"id": "<id>", "service_group": "<group>", "confidence": <0.0-1.0>}},
  ...
]
"""

    def __init__(self, client: anthropic.Anthropic, model: str = "claude-sonnet-4-6"):
        self.client = client
        self.model = model
        self._groups_str = "\n".join(f"- {g}" for g in SERVICE_GROUPS)

    def classify(self, segment: ConcernSegment) -> tuple[str, float]:
        """Return (service_group, confidence) for a single segment."""
        prompt = self.CLASSIFY_PROMPT.format(
            groups=self._groups_str,
            summary=segment.concern_summary,
            keywords=", ".join(segment.service_keywords) if segment.service_keywords else "none",
        )
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=128,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        parsed = json.loads(raw)
        group = parsed.get("service_group", "other")
        if group not in SERVICE_GROUPS:
            group = "other"
        return group, float(parsed.get("confidence", 0.5))

    def classify_batch(
        self, segments: list[ConcernSegment]
    ) -> list[tuple[str, float]]:
        """Classify a list of segments in a single LLM call for efficiency."""
        if not segments:
            return []

        concerns_payload = [
            {
                "id": seg.segment_id,
                "summary": seg.concern_summary,
                "keywords": seg.service_keywords,
            }
            for seg in segments
        ]

        prompt = self.BATCH_CLASSIFY_PROMPT.format(
            groups=self._groups_str,
            concerns=json.dumps(concerns_payload, indent=2),
        )
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        results = json.loads(raw)

        # Build id → (group, confidence) map then return in original order
        result_map = {r["id"]: r for r in results}
        output = []
        for seg in segments:
            r = result_map.get(seg.segment_id, {})
            group = r.get("service_group", "other")
            if group not in SERVICE_GROUPS:
                group = "other"
            output.append((group, float(r.get("confidence", 0.5))))
        return output
