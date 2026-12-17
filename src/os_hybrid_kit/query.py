from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def build_lexical_clause(query: str, text_field: str) -> dict[str, Any]:
    return {"match": {text_field: {"query": query}}}


def build_knn_clause(
    embedding: Sequence[float],
    vector_field: str,
    *,
    k: int,
) -> dict[str, Any]:
    return {"knn": {vector_field: {"vector": list(embedding), "k": k}}}


def _require_nonempty_fields(
    fields: Sequence[str] | None, label: str
) -> list[str] | None:
    if not fields:
        return None
    items = list(fields)
    for index, name in enumerate(items):
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label}[{index}] must be a non-empty string")
    return items


def _require_sort(sort: Sequence[str | Mapping[str, Any]] | None) -> list[Any] | None:
    if sort is None:
        return None
    items = list(sort)
    for index, item in enumerate(items):
        if isinstance(item, str):
            if not item.strip():
                raise ValueError(f"sort[{index}] must be a non-empty string or a mapping")
        elif not isinstance(item, Mapping):
            raise ValueError(f"sort[{index}] must be a non-empty string or a mapping")
    if not items:
        return None
    return items


def _with_source_and_extra(
    body: dict[str, Any],
    *,
    source_excludes: Sequence[str] | None = None,
    source_includes: Sequence[str] | None = None,
    extra_body: Mapping[str, Any] | None = None,
    highlight_fields: Sequence[str] | None = None,
    sort: Sequence[str | Mapping[str, Any]] | None = None,
    search_after: Sequence[Any] | None = None,
) -> dict[str, Any]:
    if source_excludes or source_includes:
        source: dict[str, Any] = {}
        if source_excludes:
            source["excludes"] = list(source_excludes)
        if source_includes:
            source["includes"] = list(source_includes)
        body["_source"] = source
    fields = _require_nonempty_fields(highlight_fields, "highlight_fields")
    if fields:
        body["highlight"] = {"fields": {name: {} for name in fields}}
    sort_items = _require_sort(sort)
    if sort_items is not None:
        body["sort"] = sort_items
    if search_after is not None:
        cursor = list(search_after)
        if cursor:
            body["search_after"] = cursor
    if extra_body:
        body.update(dict(extra_body))
    return body


def build_lexical_query(
    query: str,
    *,
    text_field: str,
    size: int = 10,
    filter_query: Mapping[str, Any] | None = None,
    source_excludes: Sequence[str] | None = None,
    source_includes: Sequence[str] | None = None,
    extra_body: Mapping[str, Any] | None = None,
    highlight_fields: Sequence[str] | None = None,
    sort: Sequence[str | Mapping[str, Any]] | None = None,
    search_after: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Build a BM25 ``match`` query body. No search pipeline is required.

    ``highlight_fields`` adds a top-level ``highlight`` block on those fields.
    ``sort`` / ``search_after`` compose deep pagination: OpenSearch replaces
    score order with ``sort``, so use a deterministic tie-break (for example
    ``[{"_id": "asc"}]``) when paging.
    """
    clause: dict[str, Any] = build_lexical_clause(query, text_field)
    if filter_query is not None:
        clause = {"bool": {"must": [clause], "filter": [dict(filter_query)]}}
    body: dict[str, Any] = {"size": size, "query": clause}
    return _with_source_and_extra(
        body,
        source_excludes=source_excludes,
        source_includes=source_includes,
        extra_body=extra_body,
        highlight_fields=highlight_fields,
        sort=sort,
        search_after=search_after,
    )


def build_knn_query(
    embedding: Sequence[float],
    *,
    vector_field: str,
    size: int = 10,
    knn_k: int | None = None,
    filter_query: Mapping[str, Any] | None = None,
    source_excludes: Sequence[str] | None = None,
    source_includes: Sequence[str] | None = None,
    extra_body: Mapping[str, Any] | None = None,
    sort: Sequence[str | Mapping[str, Any]] | None = None,
    search_after: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Build a raw ``knn`` query body. No search pipeline is required.

    ``sort`` / ``search_after`` compose deep pagination; a sort replaces the
    similarity order, so use them for cursor paging, not relevance.
    """
    k = knn_k if knn_k is not None else size
    clause = build_knn_clause(embedding, vector_field, k=k)
    if filter_query is not None:
        clause["knn"][vector_field]["filter"] = dict(filter_query)
    body: dict[str, Any] = {"size": size, "query": clause}
    return _with_source_and_extra(
        body,
        source_excludes=source_excludes,
        source_includes=source_includes,
        extra_body=extra_body,
        sort=sort,
        search_after=search_after,
    )


def build_hybrid_query(
    query: str,
    embedding: Sequence[float],
    *,
    text_field: str,
    vector_field: str,
    size: int = 10,
    knn_k: int | None = None,
    filter_query: Mapping[str, Any] | None = None,
    source_excludes: Sequence[str] | None = None,
    source_includes: Sequence[str] | None = None,
    extra_body: Mapping[str, Any] | None = None,
    highlight_fields: Sequence[str] | None = None,
    sort: Sequence[str | Mapping[str, Any]] | None = None,
    search_after: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Build an OpenSearch ``hybrid`` query body (BM25 match + kNN).

    Clause order is lexical then vector so pipeline ``weights`` align with
    ``[lexical_weight, vector_weight]``.

    ``filter_query`` is embedded in each subquery (``bool.filter`` on the
    match clause, clause-level ``filter`` on knn): OpenSearch's ``hybrid``
    query rejects a top-level ``filter`` field, so each clause filters
    itself before fusion.

    ``highlight_fields`` / ``sort`` / ``search_after`` behave as on the
    lexical builder. With a fusion pipeline, ``sort`` pages over the fused
    result list and replaces the fused-score order.
    """
    k = knn_k if knn_k is not None else size
    lexical_clause: dict[str, Any] = build_lexical_clause(query, text_field)
    knn_clause = build_knn_clause(embedding, vector_field, k=k)
    if filter_query is not None:
        lexical_clause = {"bool": {"must": [lexical_clause], "filter": [dict(filter_query)]}}
        knn_clause["knn"][vector_field]["filter"] = dict(filter_query)

    body: dict[str, Any] = {
        "size": size,
        "query": {"hybrid": {"queries": [lexical_clause, knn_clause]}},
    }
    return _with_source_and_extra(
        body,
        source_excludes=source_excludes,
        source_includes=source_includes,
        extra_body=extra_body,
        highlight_fields=highlight_fields,
        sort=sort,
        search_after=search_after,
    )
