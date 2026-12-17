#!/usr/bin/env python3
"""Seed agent conversation memories and retrieve them with hybrid search.

A "code memory" demo: each document is one turn from past agent sessions
(role, text, session, topic, timestamp). Hybrid search recalls the turns
that matter for the current question, and the v0.6 document helpers retire
old sessions in place — count, delete by id, get one back.

This is a demo of the library, not a memory product: the turns are fixed
fixtures, timestamps are flat integers, and the vectors are the demo-only
bag-of-words hash from ``embed.py``. There is no decay, summarization, or
quality claim here.

Usage (from the repo root, with the cluster up):

    python -m pip install -e .
    docker compose up -d
    python examples/codememory.py
    python examples/codememory.py --query "fusion weights" --keep-old
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embed import embed_documents, embed_text, wait_for_opensearch  # noqa: E402
from os_hybrid_kit import FusionMethod, HybridConfig, HybridKit  # noqa: E402

DEMO_INDEX = "hybrid-codememory"
DIMENSION = 32

# Conversation turns from three past sessions. ts is a flat integer so the
# demo stays deterministic; real memories would carry real timestamps.
MEMORIES = [
    {"_id": "m01", "role": "user", "session": "s1", "topic": "aliases", "ts": 1,
     "text": "We index into docs-v1. Can reads keep working while we rebuild the index?"},
    {"_id": "m02", "role": "assistant", "session": "s1", "topic": "aliases", "ts": 2,
     "text": "Yes. Create docs-v2, backfill it, then swap_alias docs-read from docs-v1 to docs-v2 in one _aliases request."},
    {"_id": "m03", "role": "note", "session": "s1", "topic": "aliases", "ts": 3,
     "text": "Decision: reads go through the docs-read alias; never call ensure_index on an alias name."},
    {"_id": "m04", "role": "user", "session": "s1", "topic": "fusion", "ts": 4,
     "text": "Dify filters out RRF hits because the scores are tiny. What do we set as the score threshold?"},
    {"_id": "m05", "role": "assistant", "session": "s1", "topic": "fusion", "ts": 5,
     "text": "Use threshold 0 with RRF, or switch to weighted fusion where scores land between 0 and 1."},
    {"_id": "m06", "role": "user", "session": "s2", "topic": "pipeline", "ts": 6,
     "text": "Does the search pipeline live in the index or in the cluster?"},
    {"_id": "m07", "role": "assistant", "session": "s2", "topic": "pipeline", "ts": 7,
     "text": "The pipeline is cluster-level; upsert_pipeline PUTs it by name and every search request references it."},
    {"_id": "m08", "role": "note", "session": "s2", "topic": "pipeline", "ts": 8,
     "text": "Decision: call upsert_pipeline on every deploy; it is an idempotent PUT."},
    {"_id": "m09", "role": "user", "session": "s2", "topic": "fusion", "ts": 9,
     "text": "Weighted fusion needs lexical_weight plus vector_weight to sum to 1. Which split do we use?"},
    {"_id": "m10", "role": "assistant", "session": "s2", "topic": "fusion", "ts": 10,
     "text": "Start from 0.3 lexical and 0.7 vector, then measure on your own corpus; the defaults are a starting point, not a claim."},
    {"_id": "m11", "role": "user", "session": "s3", "topic": "ops", "ts": 11,
     "text": "How do we delete stale memories without dropping the whole index?"},
    {"_id": "m12", "role": "assistant", "session": "s3", "topic": "ops", "ts": 12,
     "text": "delete_documents takes ids; missing ids come back as item errors, so rerunning a cleanup is safe. count_documents verifies the result."},
    {"_id": "m13", "role": "note", "session": "s3", "topic": "ops", "ts": 13,
     "text": "Decision: retire whole sessions by id list, then confirm with count_documents filtered by session."},
    {"_id": "m14", "role": "user", "session": "s3", "topic": "aliases", "ts": 14,
     "text": "Remind me why we read through an alias instead of the concrete index name."},
    {"_id": "m15", "role": "assistant", "session": "s3", "topic": "aliases", "ts": 15,
     "text": "with_index points the same kit at the alias, so rebuilding and cutting over never changes the query code."},
]

SESSION_ONE_IDS = [f"m{number:02d}" for number in range(1, 6)]


def print_hits(result) -> None:
    for rank, hit in enumerate(result.hits, start=1):
        role = hit.source.get("role", "?")
        session = hit.source.get("session", "?")
        print(f"{rank}. {hit.score:.4f}  [{role}/{session}]  {hit.source.get('text', '')}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Seed agent conversation memories and retrieve them.",
    )
    parser.add_argument(
        "--host",
        "--url",
        default=os.environ.get("OPENSEARCH_URL", "http://localhost:9200"),
        help="OpenSearch URL (or OPENSEARCH_URL).",
    )
    parser.add_argument(
        "--fusion",
        choices=["rrf", "weighted"],
        default="weighted",
        help="RRF needs OpenSearch 2.19+. Weighted min-max works on 2.11+.",
    )
    parser.add_argument(
        "--query",
        default="what did we decide about alias cutover",
        help="Hybrid query over the stored memories.",
    )
    parser.add_argument(
        "--keep-old",
        action="store_true",
        help="Skip the session-s1 retirement demo at the end.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Seconds to wait for OpenSearch to accept connections.",
    )
    args = parser.parse_args()

    config = HybridConfig(
        hosts=[args.host],
        index=DEMO_INDEX,
        dimension=DIMENSION,
        text_field="text",
        fusion=FusionMethod(args.fusion),
        pipeline_name=f"hybrid-{args.fusion}-pipeline",
        size=5,
        knn_k=10,
        use_ssl=args.host.startswith("https://"),
    )
    kit = HybridKit(config)
    wait_for_opensearch(kit, url=args.host, timeout=args.timeout)

    kit.delete_index()
    kit.ensure_index(
        extra_properties={
            "role": {"type": "keyword"},
            "session": {"type": "keyword"},
            "topic": {"type": "keyword"},
            "ts": {"type": "integer"},
        }
    )
    kit.upsert_pipeline()
    kit.index_documents(
        embed_documents(MEMORIES, DIMENSION, text_fields=("text", "topic"))
    )

    total = kit.count_documents()
    print(f"seeded {total} memory turns into {DEMO_INDEX!r}")
    print(f"count for session=s1: {kit.count_documents(filter_query={'term': {'session': 's1'}})}")

    query_vector = embed_text(args.query, DIMENSION)
    print(f"\nhybrid recall: {args.query!r} (fusion={config.fusion.value})")
    result = kit.hybrid_search(args.query, query_vector, size=5)
    print(f"total={result.total}")
    print_hits(result)

    print("\nfiltered recall, topic=fusion, newest first (sort on ts)")
    result = kit.hybrid_search(
        args.query,
        query_vector,
        size=5,
        filter_query={"term": {"topic": "fusion"}},
        sort=[{"ts": "desc"}, "_id"],
    )
    print(f"total={result.total}")
    for rank, hit in enumerate(result.hits, start=1):
        print(
            f"{rank}. ts={hit.source.get('ts', '?')}  "
            f"[{hit.source.get('role', '?')}]  {hit.source.get('text', '')}"
        )

    if not args.keep_old:
        print("\nretiring session s1 by id (delete_documents)")
        success, errors = kit.delete_documents(SESSION_ONE_IDS)
        print(f"deleted={success} item_errors={len(errors)}")
        remaining = kit.count_documents()
        print(f"count after retirement: {remaining}")
        kept = kit.get_document("m09", source_excludes=["embedding"])
        print(f"get_document('m09') -> {kept}")
        missing = kit.get_document("m01")
        print(f"get_document('m01') -> {missing}")

    print(
        "\nDemo-only hash vectors and fixture turns; swap in a real embedder "
        "and your own session logs for a real memory layer."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
