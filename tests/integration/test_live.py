from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from os_hybrid_kit import FusionMethod, HybridConfig, HybridKit

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1",
        reason="set RUN_INTEGRATION=1 against a live OpenSearch (see docker compose)",
    ),
]

OPENSEARCH_URL = os.environ.get("OPENSEARCH_URL", "http://localhost:9200")


@pytest.fixture
def live_kit() -> Iterator[HybridKit]:
    config = HybridConfig(
        hosts=[OPENSEARCH_URL],
        index="os-hybrid-kit-itest",
        dimension=2,
        fusion=FusionMethod.WEIGHTED,
        pipeline_name="os-hybrid-kit-itest-pipeline",
        lexical_weight=0.5,
        vector_weight=0.5,
        size=3,
        knn_k=3,
        use_ssl=OPENSEARCH_URL.startswith("https://"),
        verify_certs=False,
    )
    kit = HybridKit(config)
    kit.delete_index()
    try:
        kit.ensure_index(
            extra_properties={
                "title": {"type": "text"},
                "category": {"type": "keyword"},
            }
        )
        kit.upsert_pipeline()
        kit.index_documents(
            [
                {
                    "_id": "1",
                    "title": "red",
                    "content": "red running shoes",
                    "category": "footwear",
                    "embedding": [1.0, 0.0],
                },
                {
                    "_id": "2",
                    "title": "blue",
                    "content": "blue office chair",
                    "category": "furniture",
                    "embedding": [0.0, 1.0],
                },
            ]
        )
        yield kit
    finally:
        kit.delete_index()


def test_hybrid_search_against_live_opensearch(live_kit: HybridKit):
    result = live_kit.hybrid_search("running shoes", [1.0, 0.0], size=2)
    assert result.hits
    assert result.hits[0].id == "1"


def test_lexical_knn_and_hybrid_return_hits(live_kit: HybridKit):
    lexical = live_kit.lexical_search("running shoes", size=2)
    knn = live_kit.knn_search([0.0, 1.0], size=2)
    hybrid = live_kit.hybrid_search("running shoes", [0.0, 1.0], size=2)

    assert lexical.hits
    assert knn.hits
    assert hybrid.hits
    assert lexical.hits[0].id == "1"
    assert knn.hits[0].id == "2"
    assert {hit.id for hit in hybrid.hits} >= {"1", "2"}


def test_put_and_get_alias_then_search_via_alias(live_kit: HybridKit):
    alias = "os-hybrid-kit-itest-alias"
    live_kit.put_alias(alias)
    mapping = live_kit.get_alias(alias)
    assert live_kit.config.index in mapping
    aliased = live_kit.with_index(alias)
    result = aliased.lexical_search("running shoes", size=2)
    assert result.hits
    assert result.hits[0].id == "1"
    live_kit.delete_alias(alias)


def test_swap_alias_blue_green_cutover_and_search(live_kit: HybridKit):
    alias = "os-hybrid-kit-itest-read"
    green_name = "os-hybrid-kit-itest-green"
    blue_name = live_kit.config.index
    green = live_kit.with_index(green_name)
    green.delete_index()
    try:
        live_kit.put_alias(alias)
        green.ensure_index(
            extra_properties={
                "title": {"type": "text"},
                "category": {"type": "keyword"},
            }
        )
        green.index_documents(
            [
                {
                    "_id": "g1",
                    "title": "green",
                    "content": "waterproof trail boots",
                    "category": "footwear",
                    "embedding": [1.0, 0.0],
                }
            ]
        )
        live_kit.swap_alias(alias, green_name, old_index=blue_name)
        mapping = live_kit.get_alias(alias)
        assert list(mapping) == [green_name]
        aliased = live_kit.with_index(alias)
        result = aliased.lexical_search("waterproof trail boots", size=2)
        assert result.hits
        assert result.hits[0].id == "g1"
        chair = aliased.lexical_search("office chair", size=2)
        assert all(hit.id != "2" for hit in chair.hits)
    finally:
        green.delete_index()


def test_count_get_delete_documents_against_live_opensearch(live_kit: HybridKit):
    assert live_kit.count_documents() == 2
    assert live_kit.count_documents(filter_query={"term": {"category": "furniture"}}) == 1

    document = live_kit.get_document("1")
    assert document is not None
    assert document["content"] == "red running shoes"
    assert live_kit.get_document("no-such-id") is None

    success, errors = live_kit.delete_documents(["2", "no-such-id"])
    assert success >= 1
    assert errors  # the missing id is reported as an item error, not raised
    assert live_kit.count_documents() == 1
    assert live_kit.get_document("2") is None


def test_lexical_and_hybrid_highlight_against_live_opensearch(live_kit: HybridKit):
    # Live verification: highlight works through the fusion pipeline too.
    lexical = live_kit.lexical_search("running shoes", size=2, highlight_fields=["content"])
    assert lexical.hits
    assert lexical.hits[0].highlight.get("content")

    hybrid = live_kit.hybrid_search(
        "running shoes", [1.0, 0.0], size=2, highlight_fields=["content"]
    )
    assert hybrid.hits
    assert hybrid.hits[0].highlight.get("content")
    assert "<em>" in hybrid.hits[0].highlight["content"][0]


def test_hybrid_search_with_filter_against_live_opensearch(live_kit: HybridKit):
    # Regression: a top-level hybrid.filter is rejected by OpenSearch, so the
    # filter must ride inside each subquery. Both clauses see only furniture.
    result = live_kit.hybrid_search(
        "office chair",
        [0.0, 1.0],
        size=2,
        filter_query={"term": {"category": "furniture"}},
    )
    assert result.hits
    assert all(hit.source["category"] == "furniture" for hit in result.hits)


def test_sort_and_search_after_cursor_paging(live_kit: HybridKit):
    # Live verification: a sort replaces score order and search_after pages
    # over the fused list deterministically.
    first = live_kit.lexical_search("shoes chair", size=1, sort=["_id"])
    assert len(first.hits) == 1
    cursor_id = first.hits[0].id
    assert cursor_id == "1"

    second = live_kit.lexical_search("shoes chair", size=1, sort=["_id"], search_after=[cursor_id])
    assert len(second.hits) == 1
    assert second.hits[0].id == "2"

    hybrid_first = live_kit.hybrid_search(
        "running shoes", [1.0, 0.0], size=1, sort=["_id"]
    )
    assert len(hybrid_first.hits) == 1
    hybrid_second = live_kit.hybrid_search(
        "running shoes", [1.0, 0.0], size=1, sort=["_id"], search_after=["1"]
    )
    assert {hit.id for hit in hybrid_second.hits} <= {"2"}
    assert hybrid_second.hits[0].id > cursor_id
