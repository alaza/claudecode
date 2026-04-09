"""
Demo script for the LLM-Guided Lifecycle-Aware Clustering System.

Runs a small end-to-end example with synthetic cloud support chats to
demonstrate batch initialization, incremental processing, and adaptive
refinement.

Usage:
    python demo.py

Requires ANTHROPIC_API_KEY environment variable.
"""

import json
import os

from system import LifecycleAwareClusteringSystem

# ---------------------------------------------------------------------------
# Synthetic training corpus (historical chats)
# ---------------------------------------------------------------------------

TRAINING_CHATS = [
    {
        "id": "chat_001",
        "turns": [
            {"role": "customer", "content": "My VM instance won't start after I changed the region."},
            {"role": "agent", "content": "Can you share the instance ID?"},
            {"role": "customer", "content": "It's i-0abc123. Getting 'InsufficientCapacityError'."},
            {"role": "agent", "content": "That region may have capacity constraints. Try us-east-1."},
        ],
    },
    {
        "id": "chat_002",
        "turns": [
            {"role": "customer", "content": "I'm being charged for a stopped instance."},
            {"role": "agent", "content": "Stopped instances still incur EBS storage charges."},
            {"role": "customer", "content": "Ah, I see. Can I get a billing breakdown?"},
            {"role": "agent", "content": "Yes, here's how to access the Cost Explorer..."},
        ],
    },
    {
        "id": "chat_003",
        "turns": [
            {"role": "customer", "content": "My S3 bucket objects are not accessible."},
            {"role": "agent", "content": "Is it a public or private bucket?"},
            {"role": "customer", "content": "Private. IAM policy should allow access but doesn't."},
            {"role": "agent", "content": "Check if there's a bucket policy that overrides the IAM policy."},
        ],
    },
    {
        "id": "chat_004",
        "turns": [
            {"role": "customer", "content": "Our RDS instance is hitting connection limits."},
            {"role": "agent", "content": "What's the current max_connections setting?"},
            {"role": "customer", "content": "Default. We have 500 concurrent users now."},
            {"role": "agent", "content": "Consider using RDS Proxy to pool connections."},
        ],
    },
    {
        "id": "chat_005",
        "turns": [
            {"role": "customer", "content": "CloudWatch alarms are not triggering even though CPU is at 95%."},
            {"role": "agent", "content": "What threshold did you set for the alarm?"},
            {"role": "customer", "content": "90%. It's been over 90% for an hour now."},
            {"role": "agent", "content": "Check the evaluation periods — needs N consecutive periods breached."},
            {"role": "customer", "content": "Also, our EKS pods keep restarting."},
            {"role": "agent", "content": "Are you seeing OOMKilled events in kubectl describe pod?"},
            {"role": "customer", "content": "Yes! Lots of them."},
            {"role": "agent", "content": "Increase memory limits in your pod spec or your nodes."},
        ],
    },
    {
        "id": "chat_006",
        "turns": [
            {"role": "customer", "content": "VPC peering request is stuck in 'pending-acceptance'."},
            {"role": "agent", "content": "The other account needs to accept the peering request."},
            {"role": "customer", "content": "I am the owner of both accounts. Done that already."},
            {"role": "agent", "content": "Then update route tables in both VPCs to point to the peering connection."},
        ],
    },
    {
        "id": "chat_007",
        "turns": [
            {"role": "customer", "content": "I accidentally deleted an S3 bucket with versioning disabled."},
            {"role": "agent", "content": "Without versioning or backups, recovery is not possible."},
            {"role": "customer", "content": "Is there any way at all?"},
            {"role": "agent", "content": "Unfortunately no. We recommend enabling versioning going forward."},
        ],
    },
    {
        "id": "chat_008",
        "turns": [
            {"role": "customer", "content": "Our Lambda functions are timing out at 3 seconds."},
            {"role": "agent", "content": "The default timeout is 3s. You can increase it up to 15 minutes."},
            {"role": "customer", "content": "How do I change it in the console?"},
            {"role": "agent", "content": "Go to Configuration → General configuration → Timeout."},
        ],
    },
]

# ---------------------------------------------------------------------------
# New incoming chats (incremental / online mode)
# ---------------------------------------------------------------------------

NEW_CHATS = [
    {
        "id": "chat_009",
        "turns": [
            {"role": "customer", "content": "My EC2 instance is terminated unexpectedly."},
            {"role": "agent", "content": "Was it a Spot instance?"},
            {"role": "customer", "content": "Yes, Spot. The price went above my bid."},
        ],
    },
    {
        "id": "chat_010",
        "turns": [
            {"role": "customer", "content": "Unexpected charges on my AWS bill this month."},
            {"role": "agent", "content": "I can help review your billing details."},
            {"role": "customer", "content": "There's a $200 charge for data transfer I didn't expect."},
        ],
    },
    {
        "id": "chat_011",
        "turns": [
            {"role": "customer", "content": "I need help with a brand new service — Amazon Bedrock quotas."},
            {"role": "agent", "content": "Bedrock quotas can be increased via Service Quotas console."},
            {"role": "customer", "content": "I submitted a request 3 days ago with no response."},
        ],
    },
]


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY environment variable not set.")

    print("=" * 60)
    print("LLM-Guided Lifecycle-Aware Clustering Demo")
    print("=" * 60)

    system = LifecycleAwareClusteringSystem(
        anthropic_api_key=api_key,
        llm_model="claude-haiku-4-5-20251001",  # fast model for demo
    )

    # ------------------------------------------------------------------
    # Phase 1: Batch initialization from historical corpus
    # ------------------------------------------------------------------
    print(f"\n[Phase 1] Initializing from {len(TRAINING_CHATS)} historical chats...")
    results = system.initialize_from_corpus(TRAINING_CHATS, show_progress=True)

    print(f"\nClusters formed per service group:")
    for group, result in results.items():
        print(f"  {group}: {len(result.clusters)} clusters "
              f"(DBI={result.dbi:.3f}, Silhouette={result.silhouette:.3f})")
        for c in result.clusters:
            print(f"    Cluster [{c.cluster_id}] '{c.label}' — {len(c.segment_ids)} segments")

    # ------------------------------------------------------------------
    # Phase 2: Incremental processing of new chats
    # ------------------------------------------------------------------
    print(f"\n[Phase 2] Processing {len(NEW_CHATS)} new incoming chats incrementally...")
    for chat in NEW_CHATS:
        result = system.process_chat(chat)
        print(f"\n  Chat {result.chat_id}: {len(result.segments)} concern(s) extracted")
        for seg, assign in zip(result.segments, result.assignments):
            status = "NEW CLUSTER" if assign.is_new_cluster else f"→ cluster {assign.cluster_id}"
            print(f"    [{seg.segment_id}] \"{seg.concern_summary[:60]}\"")
            print(f"      Group: {result.service_groups.get(seg.segment_id, '?')} | {status} (conf={assign.confidence:.2f})")

    # ------------------------------------------------------------------
    # Phase 3: Adaptive refinement
    # ------------------------------------------------------------------
    print("\n[Phase 3] Running adaptive cluster refinement...")
    reports = system.run_refinement()
    for r in reports:
        status = "NEEDS REFINEMENT" if r.needs_refinement else "healthy"
        print(f"  Cluster [{r.cluster_id}]: {status} — {r.reason}")

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    print("\n[Summary]")
    summary = system.summary()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
