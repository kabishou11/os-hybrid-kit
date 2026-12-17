# Showcases

Two scenario demos: a searchable **code wiki** and an **agent memory** layer. They are demos of the library, not products — fixed fixtures, demo-only hash vectors, no summarization, no decay, no quality claim. Bring your own embedder and your own corpus for real retrieval.

```bash
docker compose up -d
python examples/codewiki.py
python examples/codememory.py
```

Both reuse `examples/embed.py` (bag-of-words hash vectors, demo only), `--host` / `--url` aliases, and the short `docker compose up -d` exit hint when the cluster is down.

## Code wiki (`examples/codewiki.py`)

A "code wiki" is a searchable knowledge base over a codebase's symbols and docs — the retrieval layer under tools like DeepWiki-style wiki generators. The demo seeds 32 knowledge cards distilled from this kit's own API into index `hybrid-codewiki`:

```python
{"_id": "c20", "name": "FusionMethod.RRF", "category": "opensearch",
 "content": "Reciprocal rank fusion via the score-ranker-processor, needs OpenSearch 2.19 or newer ..."}
```

Mapping note: `name` gets a `raw` keyword sub-field, because OpenSearch refuses sort/aggregation on plain `text` fields.

The script then shows three retrieval modes:

| Step | Calls | What you see |
| --- | --- | --- |
| Hybrid + highlight | `hybrid_search(query, vector, highlight_fields=["content"])` | ranked cards with `<em>` fragments on `hit.highlight` |
| Hybrid + filter | `hybrid_search(..., filter_query={"term": {"category": "opensearch"}})` | the filter rides inside each subquery (no top-level `hybrid.filter`) |
| Cursor paging | `lexical_search(..., sort=["name.raw", "_id"], search_after=cursor)` | deterministic pages over the `python` cards |

## Agent memory (`examples/codememory.py`)

An "agent memory" stores conversation turns as documents and recalls the ones relevant to the current question. The demo seeds 15 turns from three past sessions into index `hybrid-codememory`:

```python
{"_id": "m03", "role": "note", "session": "s1", "topic": "aliases", "ts": 3,
 "text": "Decision: reads go through the docs-read alias; never call ensure_index on an alias name."}
```

The lifecycle it walks through:

| Step | Calls | What you see |
| --- | --- | --- |
| Seed + count | `index_documents`, `count_documents(filter_query=...)` | 15 turns; 5 in session `s1` |
| Hybrid recall | `hybrid_search` (weighted fusion by default) | turns that match the question |
| Topic timeline | `hybrid_search(..., filter_query={"term": {"topic": "fusion"}}, sort=[{"ts": "desc"}, "_id"])` | newest-first memory slice |
| Retirement | `delete_documents(ids)` → `count_documents` → `get_document` | session `s1` removed in place; a missing id is an item error, not an exception |

A real memory layer would add real timestamps, per-session retention policy, and a real embedder. The kit stays out of that: it gives you the index, the hybrid recall, and the document-level helpers.

## Related

- [examples/README.md](../examples/README.md)
- [Relevance and latency notes](NOTES.md)
- [Production checklist](PRODUCTION.md)
