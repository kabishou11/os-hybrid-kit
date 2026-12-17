from __future__ import annotations

from typing import Any

import pytest
from opensearchpy.exceptions import NotFoundError

from os_hybrid_kit import AliasNotFoundError, FusionMethod, HybridConfig, HybridKit


class FakeIndices:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.deleted: list[str] = []
        self.exists_index = False
        self.aliases: dict[str, set[str]] = {}
        self.put_alias_calls: list[dict[str, str]] = []
        self.delete_alias_calls: list[dict[str, str]] = []
        self.get_alias_calls: list[str] = []
        self.update_aliases_calls: list[dict[str, Any]] = []

    def exists(self, index: str) -> bool:
        return self.exists_index

    def create(self, index: str, body: dict[str, Any]) -> dict[str, Any]:
        self.created.append({"index": index, "body": body})
        self.exists_index = True
        return {"acknowledged": True}

    def delete(self, index: str) -> dict[str, Any]:
        self.deleted.append(index)
        self.exists_index = False
        return {"acknowledged": True}

    def put_alias(self, *, index: str, name: str) -> dict[str, Any]:
        self.put_alias_calls.append({"index": index, "name": name})
        self.aliases.setdefault(name, set()).add(index)
        return {"acknowledged": True}

    def delete_alias(self, *, index: str, name: str) -> dict[str, Any]:
        self.delete_alias_calls.append({"index": index, "name": name})
        targets = self.aliases.get(name)
        if not targets or index not in targets:
            raise NotFoundError(404, "alias_not_found", {"error": "alias not found"})
        targets.discard(index)
        if not targets:
            del self.aliases[name]
        return {"acknowledged": True}

    def get_alias(self, *, name: str) -> dict[str, Any]:
        self.get_alias_calls.append(name)
        targets = self.aliases.get(name)
        if not targets:
            raise NotFoundError(404, "alias_not_found", {"error": "alias not found"})
        return {index: {"aliases": {name: {}}} for index in sorted(targets)}

    def update_aliases(self, *, body: dict[str, Any]) -> dict[str, Any]:
        self.update_aliases_calls.append(body)
        for action in body.get("actions", []):
            if "add" in action:
                alias = action["add"]["alias"]
                index = action["add"]["index"]
                self.aliases.setdefault(alias, set()).add(index)
            if "remove" in action:
                alias = action["remove"]["alias"]
                index = action["remove"]["index"]
                targets = self.aliases.get(alias)
                if targets is not None:
                    targets.discard(index)
                    if not targets:
                        del self.aliases[alias]
        return {"acknowledged": True}


class FakeTransport:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def perform_request(self, method: str, path: str, body: dict[str, Any] | None = None):
        self.calls.append({"method": method, "path": path, "body": body})
        return {"acknowledged": True}


class FakeClient:
    def __init__(self) -> None:
        self.indices = FakeIndices()
        self.transport = FakeTransport()
        self.searches: list[dict[str, Any]] = []
        self.gets: list[dict[str, Any]] = []
        self.counts: list[dict[str, Any]] = []
        self.stored: dict[str, dict[str, Any]] = {}
        self.count_value = 3

    def search(self, **kwargs: Any) -> dict[str, Any]:
        self.searches.append(kwargs)
        return {
            "hits": {
                "total": {"value": 1, "relation": "eq"},
                "max_score": 0.5,
                "hits": [
                    {
                        "_id": "1",
                        "_index": "hybrid-test",
                        "_score": 0.5,
                        "_source": {"content": "trail running shoes"},
                    }
                ],
            }
        }

    def get(self, **kwargs: Any) -> dict[str, Any]:
        self.gets.append(kwargs)
        document_id = str(kwargs["id"])
        if document_id not in self.stored:
            raise NotFoundError(404, "document_missing", {"error": "document not found"})
        return {"_id": document_id, "_index": kwargs["index"], "_source": self.stored[document_id]}

    def count(self, **kwargs: Any) -> dict[str, Any]:
        self.counts.append(kwargs)
        return {"count": self.count_value}


def test_ensure_index_creates_once():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="hybrid-test"), client=client)  # type: ignore[arg-type]
    assert kit.ensure_index(extra_properties={"title": {"type": "text"}}) is True
    assert kit.ensure_index() is False
    created = client.indices.created[0]
    assert created["index"] == "hybrid-test"
    assert created["body"]["settings"]["index.knn"] is True
    assert "title" in created["body"]["mappings"]["properties"]


def test_upsert_pipeline_puts_rrf_body():
    client = FakeClient()
    kit = HybridKit(
        HybridConfig(dimension=4, fusion=FusionMethod.RRF, pipeline_name="rrf-pipeline"),
        client=client,  # type: ignore[arg-type]
    )
    kit.upsert_pipeline()
    call = client.transport.calls[0]
    assert call["method"] == "PUT"
    assert call["path"] == "/_search/pipeline/rrf-pipeline"
    assert "score-ranker-processor" in call["body"]["phase_results_processors"][0]


def test_hybrid_search_sends_pipeline_and_hybrid_body():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3, size=5, knn_k=10), client=client)  # type: ignore[arg-type]
    result = kit.hybrid_search("running shoes", [0.1, 0.2, 0.3], size=4)
    request = client.searches[0]
    assert request["index"] == "hybrid-index"
    assert request["params"] == {"search_pipeline": "hybrid-search-pipeline"}
    body = request["body"]
    assert body["size"] == 4
    knn = body["query"]["hybrid"]["queries"][1]["knn"]["embedding"]
    assert knn["k"] == 10
    assert knn["vector"] == [0.1, 0.2, 0.3]
    assert body["_source"]["excludes"] == ["embedding"]
    assert result.hits[0].id == "1"
    assert result.hits[0].source["content"] == "trail running shoes"


def test_lexical_search_sends_match_query_without_pipeline():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3, size=5), client=client)  # type: ignore[arg-type]
    result = kit.lexical_search("running shoes", size=2)
    request = client.searches[0]
    assert request["index"] == "hybrid-index"
    assert "params" not in request
    assert request["body"]["size"] == 2
    assert request["body"]["query"] == {"match": {"content": {"query": "running shoes"}}}
    assert request["body"]["_source"]["excludes"] == ["embedding"]
    assert result.hits[0].id == "1"


def test_knn_search_sends_raw_knn_without_pipeline():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3, size=5, knn_k=10), client=client)  # type: ignore[arg-type]
    result = kit.knn_search([0.1, 0.2, 0.3], size=4)
    request = client.searches[0]
    assert "params" not in request
    knn = request["body"]["query"]["knn"]["embedding"]
    assert knn["vector"] == [0.1, 0.2, 0.3]
    assert knn["k"] == 10
    assert request["body"]["size"] == 4
    assert result.hits[0].id == "1"


def test_lexical_search_forwards_filter_query():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    kit.lexical_search("running shoes", filter_query={"term": {"category": "shoes"}})
    query = client.searches[0]["body"]["query"]
    assert query["bool"]["filter"] == [{"term": {"category": "shoes"}}]


def test_knn_search_forwards_filter_query():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    kit.knn_search([0.1, 0.2, 0.3], filter_query={"term": {"category": "shoes"}})
    knn = client.searches[0]["body"]["query"]["knn"]["embedding"]
    assert knn["filter"] == {"term": {"category": "shoes"}}


def test_hybrid_search_forwards_filter_query():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    kit.hybrid_search(
        "running shoes",
        [0.1, 0.2, 0.3],
        filter_query={"term": {"category": "shoes"}},
    )
    hybrid = client.searches[0]["body"]["query"]["hybrid"]
    # OpenSearch's hybrid query rejects a top-level filter; it is embedded
    # in each subquery instead.
    assert "filter" not in hybrid
    lexical = hybrid["queries"][0]
    assert lexical["bool"]["filter"] == [{"term": {"category": "shoes"}}]
    knn = hybrid["queries"][1]["knn"]["embedding"]
    assert knn["filter"] == {"term": {"category": "shoes"}}


def test_index_documents_pops_id_from_source(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_bulk(client: Any, actions: Any, refresh: bool = True) -> tuple[int, list[Any]]:
        captured["client"] = client
        captured["actions"] = list(actions)
        captured["refresh"] = refresh
        return (1, [])

    monkeypatch.setattr("os_hybrid_kit.client.bulk", fake_bulk)
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=client)  # type: ignore[arg-type]
    result = kit.index_documents(
        [{"_id": "doc-1", "content": "hello", "embedding": [0.1, 0.2]}]
    )
    assert result == (1, [])
    assert captured["client"] is client
    assert captured["refresh"] is True
    action = captured["actions"][0]
    assert action["_index"] == "docs"
    assert action["_id"] == "doc-1"
    assert action["_source"] == {"content": "hello", "embedding": [0.1, 0.2]}
    assert "_id" not in action["_source"]


def test_index_documents_empty_list(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_bulk(client: Any, actions: Any, refresh: bool = True) -> tuple[int, list[Any]]:
        captured["actions"] = list(actions)
        captured["refresh"] = refresh
        return (0, [])

    monkeypatch.setattr("os_hybrid_kit.client.bulk", fake_bulk)
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=FakeClient())  # type: ignore[arg-type]
    result = kit.index_documents([])
    assert result == (0, [])
    assert captured["actions"] == []
    assert captured["refresh"] is True


def test_index_documents_omits_id_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_bulk(client: Any, actions: Any, refresh: bool = True) -> tuple[int, list[Any]]:
        captured["actions"] = list(actions)
        return (1, [])

    monkeypatch.setattr("os_hybrid_kit.client.bulk", fake_bulk)
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=FakeClient())  # type: ignore[arg-type]
    kit.index_documents([{"content": "hello"}])
    action = captured["actions"][0]
    assert "_id" not in action
    assert action["_source"] == {"content": "hello"}


def test_knn_search_rejects_wrong_embedding_length():
    kit = HybridKit(HybridConfig(dimension=3), client=FakeClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="embedding length"):
        kit.knn_search([0.1, 0.2])


def test_hybrid_search_rejects_wrong_embedding_length():
    kit = HybridKit(HybridConfig(dimension=3), client=FakeClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="embedding length"):
        kit.hybrid_search("q", [0.1, 0.2])


def test_exists_and_delete_index():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="hybrid-test"), client=client)  # type: ignore[arg-type]
    assert kit.exists_index() is False
    assert kit.delete_index() is False
    assert kit.ensure_index() is True
    assert kit.exists_index() is True
    assert kit.delete_index() is True
    assert kit.exists_index() is False
    assert client.indices.deleted == ["hybrid-test"]


def test_put_and_get_alias_defaults_to_config_index():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    kit.put_alias("docs-read")
    assert client.indices.put_alias_calls == [{"index": "docs-v1", "name": "docs-read"}]
    mapping = kit.get_alias("docs-read")
    assert mapping == {"docs-v1": {"aliases": {"docs-read": {}}}}


def test_put_alias_accepts_explicit_index():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    kit.put_alias("docs-read", index="docs-v2")
    assert client.indices.put_alias_calls == [{"index": "docs-v2", "name": "docs-read"}]
    assert "docs-v2" in kit.get_alias("docs-read")


def test_delete_alias_defaults_to_config_index():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    kit.put_alias("docs-read")
    kit.delete_alias("docs-read")
    assert client.indices.delete_alias_calls == [{"index": "docs-v1", "name": "docs-read"}]
    with pytest.raises(AliasNotFoundError, match="alias 'docs-read' was not found"):
        kit.get_alias("docs-read")


def test_swap_alias_with_old_index_is_one_update_aliases_call():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    kit.swap_alias("docs-read", "docs-v2", old_index="docs-v1")
    assert client.indices.get_alias_calls == []
    assert client.indices.update_aliases_calls == [
        {
            "actions": [
                {"remove": {"index": "docs-v1", "alias": "docs-read"}},
                {"add": {"index": "docs-v2", "alias": "docs-read"}},
            ]
        }
    ]
    assert kit.get_alias("docs-read") == {"docs-v2": {"aliases": {"docs-read": {}}}}


def test_swap_alias_looks_up_current_targets_when_old_index_omitted():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    kit.put_alias("docs-read", index="docs-v1")
    kit.swap_alias("docs-read", "docs-v2")
    assert client.indices.get_alias_calls == ["docs-read"]
    assert client.indices.update_aliases_calls == [
        {
            "actions": [
                {"remove": {"index": "docs-v1", "alias": "docs-read"}},
                {"add": {"index": "docs-v2", "alias": "docs-read"}},
            ]
        }
    ]
    assert list(kit.get_alias("docs-read")) == ["docs-v2"]


def test_get_alias_missing_names_alias_in_error():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    with pytest.raises(AliasNotFoundError, match="alias 'no-such-alias' was not found") as exc_info:
        kit.get_alias("no-such-alias")
    assert isinstance(exc_info.value, ValueError)
    assert exc_info.value.alias == "no-such-alias"
    assert client.indices.get_alias_calls == ["no-such-alias"]


def test_delete_alias_missing_names_alias_in_error():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    with pytest.raises(AliasNotFoundError, match="alias 'no-such-alias' was not found") as exc_info:
        kit.delete_alias("no-such-alias")
    assert isinstance(exc_info.value, ValueError)
    assert exc_info.value.alias == "no-such-alias"
    assert client.indices.delete_alias_calls == [{"index": "docs-v1", "name": "no-such-alias"}]


def test_swap_alias_missing_alias_only_adds():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    kit.swap_alias("docs-read", "docs-v1")
    assert client.indices.update_aliases_calls == [
        {"actions": [{"add": {"index": "docs-v1", "alias": "docs-read"}}]}
    ]
    assert list(kit.get_alias("docs-read")) == ["docs-v1"]


def test_with_index_shares_client_and_retargets_search():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3, index="docs-v1"), client=client)  # type: ignore[arg-type]
    aliased = kit.with_index("docs-read")
    assert aliased.client is client
    assert aliased.config.index == "docs-read"
    assert kit.config.index == "docs-v1"
    aliased.lexical_search("running shoes")
    assert client.searches[0]["index"] == "docs-read"


@pytest.mark.parametrize("blank", ["", "  ", "\t"])
def test_put_alias_rejects_blank_name(blank: str):
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alias must be a non-empty string"):
        kit.put_alias(blank)
    assert client.indices.put_alias_calls == []


def test_put_alias_rejects_blank_index():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="index must be a non-empty string"):
        kit.put_alias("docs-read", index="  ")
    assert client.indices.put_alias_calls == []


@pytest.mark.parametrize("blank", ["", "  "])
def test_delete_alias_rejects_blank_name(blank: str):
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alias must be a non-empty string"):
        kit.delete_alias(blank)
    assert client.indices.delete_alias_calls == []


def test_get_alias_rejects_blank_name():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alias must be a non-empty string"):
        kit.get_alias("")
    assert client.indices.get_alias_calls == []


def test_swap_alias_rejects_blank_alias_and_indexes():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=4, index="docs-v1"), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alias must be a non-empty string"):
        kit.swap_alias("  ", "docs-v2")
    with pytest.raises(ValueError, match="index must be a non-empty string"):
        kit.swap_alias("docs-read", "")
    with pytest.raises(ValueError, match="index must be a non-empty string"):
        kit.swap_alias("docs-read", "docs-v2", old_index=" ")
    assert client.indices.update_aliases_calls == []
    assert client.indices.get_alias_calls == []


@pytest.mark.parametrize("blank", ["", "  "])
def test_with_index_rejects_blank_name(blank: str):
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3, index="docs-v1"), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="index must be a non-empty string"):
        kit.with_index(blank)
    assert kit.config.index == "docs-v1"


@pytest.mark.parametrize("blank", ["", "  ", "\n"])
def test_lexical_search_rejects_blank_query_before_opensearch(blank: str):
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="query must be a non-empty string"):
        kit.lexical_search(blank)
    assert client.searches == []


@pytest.mark.parametrize("blank", ["", "  "])
def test_hybrid_search_rejects_blank_query_before_opensearch(blank: str):
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="query must be a non-empty string"):
        kit.hybrid_search(blank, [0.1, 0.2, 0.3])
    assert client.searches == []


def test_knn_search_rejects_empty_embedding():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="embedding must be a non-empty sequence"):
        kit.knn_search([])
    assert client.searches == []


def test_hybrid_search_rejects_empty_embedding():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="embedding must be a non-empty sequence"):
        kit.hybrid_search("running shoes", [])
    assert client.searches == []


def test_kit_repr_omits_secrets():
    kit = HybridKit(
        HybridConfig(dimension=4, index="docs", username="admin", password="s3cret"),
        client=FakeClient(),  # type: ignore[arg-type]
    )
    text = repr(kit)
    assert "docs" in text
    assert "s3cret" not in text
    assert "admin" not in text
    assert "password" not in text


def _bulk_must_not_run(*_args: Any, **_kwargs: Any) -> tuple[int, list[Any]]:
    raise AssertionError("bulk should not be called for invalid documents")


@pytest.mark.parametrize(
    "embedding",
    [
        [0.1, float("nan"), 0.3],
        [0.1, float("inf"), 0.3],
        [0.1, float("-inf"), 0.3],
        [0.1, "0.2", 0.3],
        [0.1, None, 0.3],
        [0.1, [0.2], 0.3],
    ],
)
def test_knn_search_rejects_nonfinite_or_non_numeric_embedding(embedding: list[Any]):
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-finite or non-numeric"):
        kit.knn_search(embedding)
    assert client.searches == []


def test_hybrid_search_rejects_nan_embedding_before_opensearch():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-finite or non-numeric"):
        kit.hybrid_search("running shoes", [0.1, float("nan"), 0.3])
    assert client.searches == []


def test_knn_search_rejects_string_as_embedding_even_if_length_matches():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="embedding must be a non-empty sequence"):
        kit.knn_search("abc")  # type: ignore[arg-type]
    assert client.searches == []


def test_knn_search_accepts_integer_components():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    result = kit.knn_search([1, 0, -2])
    assert result.hits[0].id == "1"
    assert client.searches[0]["body"]["query"]["knn"]["embedding"]["vector"] == [1, 0, -2]


def test_index_documents_rejects_wrong_vector_length_before_bulk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("os_hybrid_kit.client.bulk", _bulk_must_not_run)
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=FakeClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"documents\[0\].*length 1 does not match"):
        kit.index_documents([{"_id": "doc-1", "content": "hello", "embedding": [0.1]}])


@pytest.mark.parametrize(
    "vector",
    [[0.1, float("nan")], [float("inf"), 0.2], [0.1, "0.2"], None, "ab"],
)
def test_index_documents_rejects_bad_vector_field_before_bulk(
    monkeypatch: pytest.MonkeyPatch, vector: Any
) -> None:
    monkeypatch.setattr("os_hybrid_kit.client.bulk", _bulk_must_not_run)
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=FakeClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"documents\[0\]"):
        kit.index_documents([{"content": "hello", "embedding": vector}])


def test_index_documents_rejects_mixed_batch_before_any_bulk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("os_hybrid_kit.client.bulk", _bulk_must_not_run)
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=FakeClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"documents\[1\].*length 3 does not match"):
        kit.index_documents(
            [
                {"_id": "ok", "content": "hello", "embedding": [0.1, 0.2]},
                {"_id": "bad", "content": "oops", "embedding": [0.1, 0.2, 0.3]},
            ]
        )


def test_index_documents_rejects_single_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("os_hybrid_kit.client.bulk", _bulk_must_not_run)
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=FakeClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sequence of mappings"):
        kit.index_documents({"_id": "1", "content": "hello", "embedding": [0.1, 0.2]})  # type: ignore[arg-type]


@pytest.mark.parametrize("size", [0, -1])
def test_lexical_search_rejects_non_positive_size(size: int):
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="size must be an integer >= 1"):
        kit.lexical_search("running shoes", size=size)
    assert client.searches == []


@pytest.mark.parametrize("knn_k", [0, -1])
def test_knn_search_rejects_non_positive_knn_k(knn_k: int):
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="knn_k must be an integer >= 1"):
        kit.knn_search([0.1, 0.2, 0.3], knn_k=knn_k)
    assert client.searches == []


# --- v0.6 document helpers: get_document / count_documents / delete_documents ---


def test_get_document_returns_source():
    client = FakeClient()
    client.stored["doc-1"] = {"content": "hello", "embedding": [0.1, 0.2]}
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=client)  # type: ignore[arg-type]
    assert kit.get_document("doc-1") == {"content": "hello", "embedding": [0.1, 0.2]}
    assert client.gets[0] == {"index": "docs", "id": "doc-1"}


def test_get_document_returns_none_when_missing():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=client)  # type: ignore[arg-type]
    assert kit.get_document("no-such-doc") is None
    assert len(client.gets) == 1


def test_get_document_forwards_source_controls():
    client = FakeClient()
    client.stored["doc-1"] = {"content": "hello", "embedding": [0.1, 0.2]}
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=client)  # type: ignore[arg-type]
    kit.get_document(
        "doc-1",
        source_includes=["content"],
        source_excludes=["embedding"],
    )
    assert client.gets[0]["_source_includes"] == ["content"]
    assert client.gets[0]["_source_excludes"] == ["embedding"]


@pytest.mark.parametrize("blank", ["", "  "])
def test_get_document_rejects_blank_id(blank: str):
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="document_id must be a non-empty string"):
        kit.get_document(blank)
    assert client.gets == []


def test_count_documents_sends_empty_body_without_filter():
    client = FakeClient()
    client.count_value = 7
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=client)  # type: ignore[arg-type]
    assert kit.count_documents() == 7
    assert client.counts[0] == {"index": "docs", "body": None}


def test_count_documents_forwards_filter_query():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=client)  # type: ignore[arg-type]
    kit.count_documents(filter_query={"term": {"topic": "ops"}})
    assert client.counts[0]["body"] == {"query": {"term": {"topic": "ops"}}}


def test_count_documents_returns_zero_when_index_missing():
    client = FakeClient()

    def raise_not_found(**_kwargs: Any) -> dict[str, Any]:
        raise NotFoundError(404, "index_not_found", {"error": "index missing"})

    client.count = raise_not_found  # type: ignore[method-assign]
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=client)  # type: ignore[arg-type]
    assert kit.count_documents() == 0


def test_delete_documents_sends_delete_actions_without_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_bulk(
        client: Any,
        actions: Any,
        refresh: bool = True,
        raise_on_error: bool = True,
    ) -> tuple[int, list[Any]]:
        captured["actions"] = list(actions)
        captured["refresh"] = refresh
        captured["raise_on_error"] = raise_on_error
        return (1, [])

    monkeypatch.setattr("os_hybrid_kit.client.bulk", fake_bulk)
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=FakeClient())  # type: ignore[arg-type]
    result = kit.delete_documents(["doc-1", "doc-2"], refresh=False)
    assert result == (1, [])
    assert captured["actions"] == [
        {"_op_type": "delete", "_index": "docs", "_id": "doc-1"},
        {"_op_type": "delete", "_index": "docs", "_id": "doc-2"},
    ]
    assert captured["refresh"] is False
    assert captured["raise_on_error"] is False


def test_delete_documents_rejects_empty_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("os_hybrid_kit.client.bulk", _bulk_must_not_run)
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=FakeClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one document id"):
        kit.delete_documents([])


@pytest.mark.parametrize("bad_ids", ["doc-1", {"_id": "doc-1"}, ("",), ("ok", "  ")])
def test_delete_documents_rejects_non_sequence_or_blank_ids(
    monkeypatch: pytest.MonkeyPatch, bad_ids: Any
) -> None:
    monkeypatch.setattr("os_hybrid_kit.client.bulk", _bulk_must_not_run)
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=FakeClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        kit.delete_documents(bad_ids)


def test_delete_documents_rejects_non_string_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("os_hybrid_kit.client.bulk", _bulk_must_not_run)
    kit = HybridKit(HybridConfig(dimension=2, index="docs"), client=FakeClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"ids\[1\] must be a non-empty string"):
        kit.delete_documents(["doc-1", 42])


# --- v0.6 search options: highlight_fields / sort / search_after ---


def test_lexical_search_sends_highlight_block():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    kit.lexical_search("running shoes", highlight_fields=["content", "title"])
    assert client.searches[0]["body"]["highlight"] == {
        "fields": {"content": {}, "title": {}}
    }


def test_hybrid_search_sends_highlight_block():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    kit.hybrid_search("running shoes", [0.1, 0.2, 0.3], highlight_fields=["content"])
    assert client.searches[0]["body"]["highlight"] == {"fields": {"content": {}}}


def test_searches_omit_highlight_when_unset():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    kit.lexical_search("running shoes")
    kit.knn_search([0.1, 0.2, 0.3])
    kit.hybrid_search("running shoes", [0.1, 0.2, 0.3])
    for request in client.searches:
        assert "highlight" not in request["body"]


def test_lexical_search_sends_sort_and_search_after():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    kit.lexical_search(
        "running shoes",
        sort=[{"_id": "asc"}],
        search_after=["doc-7"],
    )
    body = client.searches[0]["body"]
    assert body["sort"] == [{"_id": "asc"}]
    assert body["search_after"] == ["doc-7"]


def test_knn_search_sends_sort_and_search_after():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    kit.knn_search([0.1, 0.2, 0.3], sort=["created_at"], search_after=[12345])
    body = client.searches[0]["body"]
    assert body["sort"] == ["created_at"]
    assert body["search_after"] == [12345]


def test_hybrid_search_sends_sort_and_search_after():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    kit.hybrid_search(
        "running shoes",
        [0.1, 0.2, 0.3],
        sort=[{"created_at": "desc"}, {"_id": "asc"}],
        search_after=[99, "doc-3"],
    )
    body = client.searches[0]["body"]
    assert body["sort"] == [{"created_at": "desc"}, {"_id": "asc"}]
    assert body["search_after"] == [99, "doc-3"]


def test_searches_omit_sort_and_search_after_when_unset():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    kit.lexical_search("running shoes")
    kit.knn_search([0.1, 0.2, 0.3])
    kit.hybrid_search("running shoes", [0.1, 0.2, 0.3])
    for request in client.searches:
        assert "sort" not in request["body"]
        assert "search_after" not in request["body"]


def test_lexical_search_rejects_blank_highlight_field():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"highlight_fields\[1\] must be a non-empty string"):
        kit.lexical_search("running shoes", highlight_fields=["content", "  "])
    assert client.searches == []


def test_lexical_search_rejects_bad_sort_items():
    client = FakeClient()
    kit = HybridKit(HybridConfig(dimension=3), client=client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"sort\[0\] must be a non-empty string or a mapping"):
        kit.lexical_search("running shoes", sort=[42])
    with pytest.raises(ValueError, match=r"sort\[0\] must be a non-empty string or a mapping"):
        kit.lexical_search("running shoes", sort=["   "])
    assert client.searches == []
