#!/usr/bin/env python3
"""Seed a small code wiki and run hybrid retrieval over it.

A "code wiki" demo: each document is a knowledge card about this kit's own
API (symbol name, category, one-line explanation). Hybrid search fuses BM25
on the explanation with kNN on the hashed text, so a query like "how does
rrf fusion work" surfaces both the symbol and the concept card.

This is a demo of the library, not a wiki generator: the cards are fixed
fixtures, and the vectors are the demo-only bag-of-words hash from
``embed.py``. Bring a real embedding model for real retrieval quality.

Usage (from the repo root, with the cluster up):

    python -m pip install -e .
    docker compose up -d
    python examples/codewiki.py
    python examples/codewiki.py --query "alias cutover" --category python
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embed import embed_documents, embed_text, wait_for_opensearch  # noqa: E402
from os_hybrid_kit import FusionMethod, HybridConfig, HybridKit  # noqa: E402

DEMO_INDEX = "hybrid-codewiki"
DIMENSION = 32

# Knowledge cards distilled from this repo's own facade. Categories make the
# filter demo meaningful: python (kit API), opensearch (engine details),
# concept (fusion and design ideas).
CARDS = [
    {"_id": "c01", "name": "HybridKit.hybrid_search", "category": "python",
     "content": "Sends a hybrid query, a BM25 match plus a kNN clause, through the search pipeline so OpenSearch fuses the two ranked lists."},
    {"_id": "c02", "name": "HybridKit.lexical_search", "category": "python",
     "content": "Runs a pure BM25 match query on the text field without any search pipeline."},
    {"_id": "c03", "name": "HybridKit.knn_search", "category": "python",
     "content": "Runs a raw knn query on the vector field without any search pipeline."},
    {"_id": "c04", "name": "HybridKit.ensure_index", "category": "python",
     "content": "Creates the index with a knn_vector mapping and index.knn enabled; returns True only when it actually created it."},
    {"_id": "c05", "name": "HybridKit.delete_index", "category": "python",
     "content": "Deletes the configured index and returns False when the index is missing, so setup scripts can start clean."},
    {"_id": "c06", "name": "HybridKit.upsert_pipeline", "category": "python",
     "content": "Idempotently PUTs the hybrid search pipeline from config, safe to call on every deploy."},
    {"_id": "c07", "name": "HybridKit.index_documents", "category": "python",
     "content": "Bulk-indexes documents, popping _id into the bulk action and validating vector length and finite components up front."},
    {"_id": "c08", "name": "HybridKit.delete_documents", "category": "python",
     "content": "Bulk-deletes documents by id; missing ids come back as item errors instead of raising, so cleanup is rerunnable."},
    {"_id": "c09", "name": "HybridKit.get_document", "category": "python",
     "content": "Fetches one stored document by id and returns None when the id is missing; it does not auto-exclude the vector field."},
    {"_id": "c10", "name": "HybridKit.count_documents", "category": "python",
     "content": "Counts documents in the configured index, optionally through the same filter_query shape the search methods accept."},
    {"_id": "c11", "name": "HybridKit.with_index", "category": "python",
     "content": "Clones the kit onto an alias or another index while sharing the same client, the zero-downtime read path."},
    {"_id": "c12", "name": "HybridKit.put_alias", "category": "python",
     "content": "Points an alias at the configured index without removing other targets; swap_alias handles cutover."},
    {"_id": "c13", "name": "HybridKit.swap_alias", "category": "python",
     "content": "Repoints an alias to a new index in one _aliases request, the blue-green cutover for rebuilt indexes."},
    {"_id": "c14", "name": "HybridConfig.from_env", "category": "python",
     "content": "Builds config from OPENSEARCH_HOSTS or OPENSEARCH_URL, plus OPENSEARCH_INDEX, OPENSEARCH_DIM, and basic-auth credentials."},
    {"_id": "c15", "name": "AliasNotFoundError", "category": "python",
     "content": "ValueError subclass naming the alias, raised by get_alias and delete_alias when the alias does not exist."},
    {"_id": "c16", "name": "build_hybrid_query", "category": "python",
     "content": "Assembles the hybrid query body; clause order is lexical then kNN so pipeline weights align with lexical_weight and vector_weight."},
    {"_id": "c17", "name": "EmbedFn", "category": "concept",
     "content": "Typing protocol for a query embedder, a callable from text to a float sequence; the kit never calls a model itself."},
    {"_id": "c18", "name": "Hit", "category": "python",
     "content": "One search hit with id, score, source, index, raw, and highlight fragments when highlight_fields was requested."},
    {"_id": "c19", "name": "SearchResult.texts", "category": "python",
     "content": "Returns the hits' values of one source field as a list of strings, handy for prompt building."},
    {"_id": "c20", "name": "FusionMethod.RRF", "category": "opensearch",
     "content": "Reciprocal rank fusion via the score-ranker-processor, needs OpenSearch 2.19 or newer and combines ranks not raw scores."},
    {"_id": "c21", "name": "FusionMethod.WEIGHTED", "category": "opensearch",
     "content": "Score normalization plus a weighted mean via the normalization-processor, works on OpenSearch 2.11 and newer."},
    {"_id": "c22", "name": "rank_constant", "category": "opensearch",
     "content": "RRF rank constant, 60 by default; each list contributes 1 divided by the constant plus its rank position."},
    {"_id": "c23", "name": "lexical_weight", "category": "concept",
     "content": "Weight of the BM25 clause in weighted fusion; lexical_weight plus vector_weight must sum to exactly 1.0."},
    {"_id": "c24", "name": "normalization", "category": "opensearch",
     "content": "How weighted fusion rescales subquery scores before combining: min_max, l2, or z_score, min_max by default."},
    {"_id": "c25", "name": "hybrid query", "category": "opensearch",
     "content": "An OpenSearch query wrapper that runs the BM25 match and kNN clauses and hands both ranked lists to the pipeline for fusion."},
    {"_id": "c26", "name": "search pipeline", "category": "opensearch",
     "content": "A cluster-level pipeline referenced by name on each search request; the hybrid pipeline owns the fusion processor."},
    {"_id": "c27", "name": "knn_vector mapping", "category": "opensearch",
     "content": "The field mapping for vectors with an hnsw method, space type l2 or cosinesimil, and dimension pinned to your model."},
    {"_id": "c28", "name": "highlight_fields", "category": "python",
     "content": "Search option that asks OpenSearch for highlighted fragments; they arrive on hit.highlight keyed by field name."},
    {"_id": "c29", "name": "sort and search_after", "category": "python",
     "content": "Cursor pagination pair; sort replaces score order, so use a deterministic tie-break like _id ascending when paging."},
    {"_id": "c30", "name": "dimension", "category": "concept",
     "content": "The vector size your embedding model emits; every query vector and stored document must match config.dimension."},
    {"_id": "c31", "name": "LangChain HybridKitRetriever", "category": "python",
     "content": "Optional retriever wrapper from the os-hybrid-kit langchain extra, thin around the same frozen facade."},
    {"_id": "c32", "name": "hybrid vs lexical vs knn", "category": "concept",
     "content": "Hybrid wins when keyword and semantic evidence disagree; pure lexical still beats it on exact identifiers and codes."},
]

QUERIES = [
    "how does rrf fusion work",
    "alias cutover without downtime",
    "validate vectors before indexing",
]


def print_hits(result, *, show_highlight: bool) -> None:
    for rank, hit in enumerate(result.hits, start=1):
        name = hit.source.get("name", hit.id)
        print(f"{rank}. {hit.score:.4f}  [{hit.source.get('category', '?')}]  {name}")
        if show_highlight:
            for field, fragments in hit.highlight.items():
                for fragment in fragments:
                    print(f"     > {field}: {fragment}")
        else:
            print(f"     {hit.source.get('content', '')}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Seed a small code wiki and run hybrid retrieval over it.",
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
        default="rrf",
        help="RRF needs OpenSearch 2.19+. Weighted min-max works on 2.11+.",
    )
    parser.add_argument(
        "--query",
        default=QUERIES[0],
        help=f"Hybrid query to run (some ideas: {', '.join(QUERIES[1:])}).",
    )
    parser.add_argument(
        "--category",
        choices=["python", "opensearch", "concept"],
        default=None,
        help="Restrict the filtered query to one card category.",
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
        text_field="content",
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
            # The raw sub-field keeps the symbol name sortable: OpenSearch
            # refuses sort/aggregation on plain text fields.
            "name": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
            "category": {"type": "keyword"},
        }
    )
    kit.upsert_pipeline()
    kit.index_documents(embed_documents(CARDS, DIMENSION))

    print(f"seeded {kit.count_documents()} knowledge cards into {DEMO_INDEX!r}")

    query_vector = embed_text(args.query, DIMENSION)
    print(f"\nhybrid search, highlight on content: {args.query!r}")
    result = kit.hybrid_search(
        args.query,
        query_vector,
        size=5,
        highlight_fields=["content"],
    )
    print(f"total={result.total}")
    print_hits(result, show_highlight=True)

    category = args.category or "opensearch"
    print(f"\nhybrid search filtered to category={category!r}")
    result = kit.hybrid_search(
        args.query,
        query_vector,
        size=5,
        filter_query={"term": {"category": category}},
        source_includes=["name", "category"],
    )
    print(f"total={result.total}")
    for rank, hit in enumerate(result.hits, start=1):
        print(f"{rank}. {hit.score:.4f}  [{hit.source.get('category', '?')}]  "
              f"{hit.source.get('name', hit.id)}")

    print("\ncursor paging over the 'python' cards (lexical, 3 per page)")
    page = kit.lexical_search(
        "search index documents alias",
        size=3,
        filter_query={"term": {"category": "python"}},
        sort=["name.raw", "_id"],
    )
    pages = [page]
    while len(page.hits) == 3:
        cursor = [page.hits[-1].source.get("name", ""), page.hits[-1].id]
        page = kit.lexical_search(
            "search index documents alias",
            size=3,
            filter_query={"term": {"category": "python"}},
            sort=["name.raw", "_id"],
            search_after=cursor,
        )
        if not page.hits:
            break
        pages.append(page)
    for number, page in enumerate(pages, start=1):
        names = [hit.source.get("name", hit.id) for hit in page.hits]
        print(f"page {number}: {', '.join(names)}")

    print(
        "\nDemo-only hash vectors; swap embed_text for your model's "
        "embeddings for real retrieval quality."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
