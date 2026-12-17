# Examples

## Docker demo

From the repository root:

```bash
docker compose up -d
python examples/seed_and_search.py
python examples/compare_retrievers.py
python examples/benchmark_retrievers.py
python examples/codewiki.py
python examples/codememory.py
```

`seed_and_search.py` waits for OpenSearch, deletes and recreates index `hybrid-demo` via `HybridKit.delete_index` / `ensure_index`, upserts an RRF (default) or weighted search pipeline, indexes six short documents with hashed embeddings, and prints a hybrid ranking. Pass `--host` / `--url` or set `OPENSEARCH_URL` to point at another cluster.

`compare_retrievers.py` seeds a smaller corpus where BM25-top and kNN-top differ, then prints side-by-side top-k for `lexical_search` (BM25), `knn_search` (raw kNN), and `hybrid_search` (RRF or `--fusion weighted`). It also runs a `term` filter on `category` and limits `_source` to `title`, `content`, and `category`.

`benchmark_retrievers.py` seeds a fixed corpus and prints a table of mode, query, hit ids with scores, and wall-clock milliseconds for lexical / kNN / hybrid. Flags: `--host` / `--url`, `--n-queries`, `--fusion`. It is a local stopwatch, not an evaluation harness.

All three share `embed_documents` / `wait_for_opensearch` from `embed.py`. If OpenSearch is down they exit with a short `docker compose up -d` hint instead of a stack trace. `--host` and `--url` are aliases.

```bash
python examples/benchmark_retrievers.py --url http://localhost:9200 --n-queries 10 --fusion weighted
```

OpenSearch 2.19.6 is pinned so RRF (`score-ranker-processor`) is available. Weighted fusion (`--fusion weighted`) also runs on 2.11+.

## Filters and `_source`

Both search helpers and `hybrid_search` take `filter_query` (an OpenSearch query clause) and `source_includes` / `source_excludes`. Example:

```python
kit.hybrid_search(
    query,
    query_vector,
    filter_query={"term": {"category": "footwear"}},
    source_includes=["title", "content", "category"],
)
```

`HybridConfig.exclude_vector` defaults to `True`, so the vector field is dropped from `_source` unless you pass `source_excludes=[]`.

## Embeddings

`embed.py` is a hashing trick for the demo only. In production, pass vectors from the same model you used at index time.

## Showcases

Two scenario demos built on the same skeleton (`embed.py`, `--host` / `--url`, short exit hint when the cluster is down):

`codewiki.py` seeds 32 knowledge cards distilled from this kit's own API (symbol name, category `python` / `opensearch` / `concept`, one-line explanation) into index `hybrid-codewiki`, then:

- runs a hybrid query with `highlight_fields=["content"]` and prints the `<em>` fragments from `hit.highlight`,
- repeats it through `filter_query={"term": {"category": "opensearch"}}`,
- cursor-pages the `python` cards with `sort=["name.raw", "_id"]` + `search_after`. The cards map `name` with a `raw` keyword sub-field because OpenSearch refuses sort on plain `text` fields.

`codememory.py` seeds 15 conversation turns from three past agent sessions (role, text, session, topic, integer `ts`) into index `hybrid-codememory`, then:

- recalls turns with weighted-fusion `hybrid_search`,
- shows the `fusion` topic timeline with `filter_query` + `sort=[{"ts": "desc"}, "_id"]`,
- retires session `s1` with `delete_documents` (missing ids come back as item errors), confirms with `count_documents`, and fetches one memory back with `get_document`. Pass `--keep-old` to skip the retirement.

Both are demos of the library, not products: fixture data, demo-only hash vectors, no quality claim. See [docs/SHOWCASES.md](../docs/SHOWCASES.md).
