"""
Chat Segmentation Module

Breaks multi-turn customer support chats into coherent concern segments
using LLM-based analysis, then applies contrastive filtering to remove
duplicate concerns.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any

import anthropic


@dataclass
class ChatTurn:
    role: str  # "customer" or "agent"
    content: str
    turn_id: int


@dataclass
class ConcernSegment:
    segment_id: str
    turns: list[ChatTurn]
    concern_summary: str
    service_keywords: list[str] = field(default_factory=list)
    embedding: list[float] | None = None


def parse_chat(raw_chat: list[dict[str, Any]], chat_id: str) -> list[ChatTurn]:
    """Convert raw chat dicts into ChatTurn objects."""
    turns = []
    for i, turn in enumerate(raw_chat):
        turns.append(ChatTurn(
            role=turn.get("role", "unknown"),
            content=turn.get("content", ""),
            turn_id=i,
        ))
    return turns


def _format_chat_for_prompt(turns: list[ChatTurn]) -> str:
    lines = []
    for t in turns:
        prefix = "Customer" if t.role == "customer" else "Agent"
        lines.append(f"[{t.turn_id}] {prefix}: {t.content}")
    return "\n".join(lines)


class ChatSegmenter:
    """
    Segments multi-turn chats into concern segments using an LLM.

    Each chat may contain multiple service issues discussed sequentially
    or interleaved. The segmenter identifies topic boundaries and produces
    one ConcernSegment per distinct issue.
    """

    SEGMENT_PROMPT = """\
You are analyzing a multi-turn cloud service customer support conversation.
Your task is to split the conversation into coherent segments, where each
segment covers exactly one distinct customer concern or issue.

Rules:
- A new segment starts whenever the topic shifts to a different service issue.
- Keep all turns that belong to the same issue in one segment.
- Produce a concise one-sentence summary for each segment.
- Extract 2-5 relevant cloud service keywords (e.g. "compute", "billing",
  "networking", "storage", "identity", "kubernetes").

Return ONLY valid JSON with this structure:
{
  "segments": [
    {
      "turn_ids": [0, 1, 2],
      "summary": "Customer reports VM instance failing to start after region migration.",
      "keywords": ["compute", "vm", "migration"]
    }
  ]
}

Conversation:
{chat}
"""

    DEDUP_PROMPT = """\
You are given two customer support concern summaries. Decide if they describe
the same underlying issue (duplicate) or genuinely different issues.

Summary A: {a}
Summary B: {b}

Reply with exactly one word: DUPLICATE or DISTINCT
"""

    def __init__(self, client: anthropic.Anthropic, model: str = "claude-sonnet-4-6"):
        self.client = client
        self.model = model

    def segment(self, turns: list[ChatTurn], chat_id: str) -> list[ConcernSegment]:
        """Segment a chat into concern segments."""
        chat_text = _format_chat_for_prompt(turns)
        prompt = self.SEGMENT_PROMPT.format(chat=chat_text)

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()

        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        parsed = json.loads(raw)
        segments: list[ConcernSegment] = []
        turn_map = {t.turn_id: t for t in turns}

        for idx, seg in enumerate(parsed["segments"]):
            seg_turns = [turn_map[tid] for tid in seg["turn_ids"] if tid in turn_map]
            segments.append(ConcernSegment(
                segment_id=f"{chat_id}_{idx}",
                turns=seg_turns,
                concern_summary=seg["summary"],
                service_keywords=seg.get("keywords", []),
            ))

        return segments

    def contrastive_filter(
        self, segments: list[ConcernSegment]
    ) -> list[ConcernSegment]:
        """
        Remove duplicate concern segments using pairwise LLM comparison.

        Runs in O(n²) over segments within a single chat; chats are short
        so this is acceptable.
        """
        if len(segments) <= 1:
            return segments

        kept: list[ConcernSegment] = [segments[0]]
        for candidate in segments[1:]:
            is_dup = False
            for existing in kept:
                prompt = self.DEDUP_PROMPT.format(
                    a=existing.concern_summary,
                    b=candidate.concern_summary,
                )
                resp = self.client.messages.create(
                    model=self.model,
                    max_tokens=10,
                    messages=[{"role": "user", "content": prompt}],
                )
                verdict = resp.content[0].text.strip().upper()
                if "DUPLICATE" in verdict:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(candidate)

        return kept
