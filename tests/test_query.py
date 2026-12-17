from __future__ import annotations

import pytest

from os_hybrid_kit import (
    Hit,
    SearchResult,
    build_hybrid_query,
    build_knn_query,
    build_lexical_query,
    parse_search_response,
)


def test_hybrid_query_clause_order_is_lexical_then_knn():
    body = build_hybrid_query(
        "running shoes",
        [0.1, 0.2, 0.3],
        text_field="content",
        vector_field="embedding",
        size=5,
        knn_k=12,
    )
    assert body["size"] == 5
    hybrid = body["query"]["hybrid"]
    assert hybrid["queries"][0] == {"match": {"content": {"query": "running shoes"}}}
    assert hybrid["queries"][1] == {
        "knn": {"embedding": {"vector": [0.1, 0.2, 0.3], "k": 12}}
    }
    assert "filter" not in hybrid


def test_hybrid_query_defaults_knn_k_to_size():
    body = build_hybrid_query(
        "q",
        [1.0],
        text_field="content",
        vector_field="embedding",
        size=7,
    )
    knn = body["query"]["hybrid"]["queries"][1]["knn"]["embedding"]
    assert knn["k"] == 7


def test_lexical_query_is_match_without_pipeline_fields():
    body = build_lexical_query("running shoes", text_field="content", size=3)
    assert body == {
        "size": 3,
        "query": {"match": {"content": {"query": "running shoes"}}},
    }


def test_lexical_query_wraps_filter_in_bool():
    body = build_lexical_query(
        "q",
        text_field="content",
        filter_query={"term": {"category": "shoes"}},
        source_includes=["title", "content"],
    )
    assert body["query"] == {
        "bool": {
            "must": [{"match": {"content": {"query": "q"}}}],
            "filter": [{"term": {"category": "shoes"}}],
        }
    }
    assert body["_source"]["includes"] == ["title", "content"]


def test_knn_query_is_raw_knn():
    body = build_knn_query(
        [0.1, 0.2],
        vector_field="embedding",
        size=4,
        knn_k=8,
        source_excludes=["embedding"],
    )
    assert body["size"] == 4
    assert body["query"] == {"knn": {"embedding": {"vector": [0.1, 0.2], "k": 8}}}
    assert body["_source"]["excludes"] == ["embedding"]


def test_knn_query_puts_filter_on_knn_clause():
    body = build_knn_query(
        [1.0],
        vector_field="embedding",
        filter_query={"term": {"category": "shoes"}},
    )
    knn = body["query"]["knn"]["embedding"]
    assert knn["filter"] == {"term": {"category": "shoes"}}
    assert knn["k"] == 10


def test_hybrid_query_optional_filter_and_source_excludes():
    body = build_hybrid_query(
        "q",
        [1.0, 0.0],
        text_field="content",
        vector_field="embedding",
        filter_query={"term": {"category": "shoes"}},
        source_excludes=["embedding"],
        extra_body={"timeout": "2s"},
    )
    hybrid = body["query"]["hybrid"]
    assert "filter" not in hybrid
    assert hybrid["queries"][0]["bool"]["filter"] == [{"term": {"category": "shoes"}}]
    assert hybrid["queries"][1]["knn"]["embedding"]["filter"] == {"term": {"category": "shoes"}}
    assert body["_source"]["excludes"] == ["embedding"]
    assert body["timeout"] == "2s"


def test_parse_search_response_accepts_total_object():
    result = parse_search_response(
        {
            "hits": {
                "total": {"value": 2, "relation": "eq"},
                "max_score": 1.2,
                "hits": [
                    {
                        "_id": "1",
                        "_index": "hybrid-test",
                        "_score": 1.2,
                        "_source": {"content": "hello"},
                    },
                    {
                        "_id": "2",
                        "_index": "hybrid-test",
                        "_score": 0.4,
                        "_source": {"content": "world"},
                    },
                ],
            }
        }
    )
    assert result.total == 2
    assert result.max_score == 1.2
    assert [hit.id for hit in result.hits] == ["1", "2"]
    assert result.texts("content") == ["hello", "world"]


def test_parse_search_response_accepts_integer_total():
    result = parse_search_response({"hits": {"total": 0, "hits": []}})
    assert result.total == 0
    assert result.hits == []


def test_hit_can_be_constructed_without_raw():
    hit = Hit(id="1", score=1.2, source={"content": "hello"}, index="docs")
    assert hit.raw == {}
    assert hit.id == "1"
    assert hit.source["content"] == "hello"


def test_search_result_texts_and_optional_raw():
    hits = [
        Hit(id="1", score=1.0, source={"content": "hello"}, index="docs"),
        Hit(id="2", score=0.5, source={}, index="docs"),
    ]
    result = SearchResult(hits=hits, total=2, max_score=1.0)
    assert result.raw == {}
    assert result.texts("content") == ["hello", ""]


# --- v0.6 builders: highlight_fields / sort / search_after ---


def test_lexical_query_builds_highlight_block():
    body = build_lexical_query(
        "running shoes",
        text_field="content",
        highlight_fields=["content", "title"],
    )
    assert body["highlight"] == {"fields": {"content": {}, "title": {}}}


def test_hybrid_query_builds_highlight_block():
    body = build_hybrid_query(
        "running shoes",
        [0.1, 0.2],
        text_field="content",
        vector_field="embedding",
        highlight_fields=["content"],
    )
    assert body["highlight"] == {"fields": {"content": {}}}


def test_knn_query_has_no_highlight_parameter():
    # highlight needs a text query; the knn builder deliberately omits it.
    body = build_knn_query([0.1, 0.2], vector_field="embedding")
    assert "highlight" not in body


def test_lexical_query_sends_sort_and_search_after():
    body = build_lexical_query(
        "q",
        text_field="content",
        sort=[{"created_at": "desc"}, "_id"],
        search_after=[99, "doc-3"],
    )
    assert body["sort"] == [{"created_at": "desc"}, "_id"]
    assert body["search_after"] == [99, "doc-3"]


def test_hybrid_query_sends_sort_and_search_after():
    body = build_hybrid_query(
        "q",
        [1.0],
        text_field="content",
        vector_field="embedding",
        sort=[{"_id": "asc"}],
        search_after=["doc-7"],
    )
    assert body["sort"] == [{"_id": "asc"}]
    assert body["search_after"] == ["doc-7"]


def test_query_omits_pagination_keys_when_unset():
    body = build_lexical_query("q", text_field="content")
    assert "highlight" not in body
    assert "sort" not in body
    assert "search_after" not in body


def test_query_ignores_empty_pagination_containers():
    body = build_lexical_query(
        "q",
        text_field="content",
        highlight_fields=[],
        sort=[],
        search_after=[],
    )
    assert "highlight" not in body
    assert "sort" not in body
    assert "search_after" not in body


def test_query_rejects_blank_highlight_field():
    with pytest.raises(ValueError, match=r"highlight_fields\[0\] must be a non-empty string"):
        build_lexical_query("q", text_field="content", highlight_fields=["  "])


def test_query_rejects_bad_sort_items():
    with pytest.raises(ValueError, match=r"sort\[0\] must be a non-empty string or a mapping"):
        build_lexical_query("q", text_field="content", sort=[3.5])
    with pytest.raises(ValueError, match=r"sort\[1\] must be a non-empty string or a mapping"):
        build_knn_query([1.0], vector_field="embedding", sort=["ok", 12])
    with pytest.raises(ValueError, match=r"sort\[0\] must be a non-empty string or a mapping"):
        build_hybrid_query(
            "q",
            [1.0],
            text_field="content",
            vector_field="embedding",
            sort=["\t"],
        )


def test_parse_search_response_fills_hit_highlight():
    result = parse_search_response(
        {
            "hits": {
                "total": {"value": 1, "relation": "eq"},
                "hits": [
                    {
                        "_id": "1",
                        "_index": "docs",
                        "_score": 0.5,
                        "_source": {"content": "trail running shoes"},
                        "highlight": {"content": ["trail <em>running</em> shoes"]},
                    }
                ],
            }
        }
    )
    hit = result.hits[0]
    assert hit.highlight == {"content": ["trail <em>running</em> shoes"]}
    assert hit.raw["highlight"] == {"content": ["trail <em>running</em> shoes"]}


def test_parse_search_response_leaves_highlight_empty_when_absent():
    result = parse_search_response(
        {"hits": {"hits": [{"_id": "1", "_source": {"content": "hello"}}]}}
    )
    assert result.hits[0].highlight == {}


def test_hit_can_be_constructed_without_raw_or_highlight():
    hit = Hit(id="1", score=1.2, source={"content": "hello"}, index="docs")
    assert hit.highlight == {}
    assert hit.raw == {}
