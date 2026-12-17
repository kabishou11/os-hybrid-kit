# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-17

Additive document helpers and search options on the frozen facade, plus two scenario showcases. No breaking renames.

### Added

- `HybridKit.delete_documents(ids)` — bulk delete by id; missing ids are reported as item errors instead of raising, so cleanup is rerunnable
- `HybridKit.get_document(id, *, source_includes=None, source_excludes=None)` — one document by id, `None` when missing; does not auto-exclude the vector field
- `HybridKit.count_documents(*, filter_query=None)` — count with the same filter shape as the search methods; `0` when the index is missing
- `highlight_fields` on `lexical_search` / `hybrid_search`; fragments land on `Hit.highlight` (verified live through the fusion pipeline on OpenSearch 2.19.6)
- `sort` + `search_after` on all three search methods for cursor pagination; a sort replaces score order, so use a deterministic tie-break
- `HybridConfig.from_env()` reads `OPENSEARCH_USERNAME` / `OPENSEARCH_PASSWORD` (verbatim, kwargs override)
- Showcases: `examples/codewiki.py` (searchable code wiki: highlight, category filter, cursor paging over a keyword sub-field) and `examples/codememory.py` (agent memory: weighted recall, topic timeline sort, in-place session retirement via delete/count/get) — see [docs/SHOWCASES.md](docs/SHOWCASES.md)
- Live integration tests for the filter regression below, document helpers, highlight, and cursor paging (`RUN_INTEGRATION=1`)

### Fixed

- `hybrid_search` with `filter_query` now embeds the filter inside each subquery (`bool.filter` on the match clause, clause-level `filter` on knn). A top-level `hybrid.filter` was rejected by OpenSearch with `parsing_exception`: Field is not supported by [hybrid] query. Verified live on 2.19.6
- `knn_search` / `hybrid_search` reject non-finite or non-numeric query vectors (`NaN`, `Inf`, strings) with `ValueError` before calling OpenSearch
- `index_documents` pre-checks a document's vector field when present (length and finite numeric components) and rejects a single mapping passed instead of a sequence, before bulk
- Search methods reject `size` / `knn_k` values below 1 before calling OpenSearch

## [0.5.4] - 2026-10-17

First PyPI-ready packaging. The public facade is unchanged.

### Changed

- Package version `0.5.4`
- Dify adapter moved to `os_hybrid_kit.adapters.dify`. Source checkouts keep a deprecated `adapters.dify` shim; it is not included in the wheel
- SPDX license metadata (`MIT`, `license-files`); the OSI license classifier is removed
- Extra classifiers and project URLs (Documentation, Source)
- README links are absolute; install is `python -m pip install os-hybrid-kit`

## [0.5.3] - 2026-09-17

Harden and DX polish on the frozen v0.5 facade. No breaking renames.

### Fixed

- `get_alias` / `delete_alias` raise `AliasNotFoundError` (a `ValueError` that names the alias) instead of a raw OpenSearch `NotFoundError`. `swap_alias` still add-only when the alias is missing.

### Changed

- Package version `0.5.3`
- `HybridConfig` rejects empty or whitespace-only `index` and `pipeline_name` at model validation
- LangChain `HybridKitRetriever.kit` / `embed_fn` typed as `HybridKit` / `EmbedFn`

### Added

- Live test for `swap_alias` blue/green cutover and search via alias (`RUN_INTEGRATION=1`)
- `make test-extras` installs `.[dev,langchain,llama-index]` and runs unit tests

## [0.5.2] - 2026-09-17

Close remaining audit follow-ups on the frozen v0.5 facade. No breaking renames.

### Fixed

- Retriever `search_kwargs` raises `ValueError` when both `filter` and `filter_query` are set (`filter` is the LangChain-style alias)
- Dify VDB `search_by_vector` / `search_by_full_text` call `knn_search` / `lexical_search`, so query-vector dimension checks apply
- `docs/PRODUCTION.md` cites `adapters.dify.retrieval` / `adapters/dify/retrieval.py`

### Changed

- Package version `0.5.2`
- README Stable API heading: frozen since 0.3 / current 0.5.x
- Python 3.13 classifier

### Added

- Unit tests for the dual-filter raise, VDB dimension, `index_documents` bulk actions, and `filter_query` on kit search methods

## [0.5.1] - 2026-09-17

Validation, docs, and DX polish on the frozen v0.5 facade. No breaking renames.

There is no `v0.5.1` git tag (published tags skip from `v0.5.0` to `v0.5.2`); this version is commit `e6d750b` on `main`.

### Fixed

- `put_alias` / `delete_alias` / `get_alias` / `swap_alias` / `with_index` reject empty or whitespace-only alias and index names with `ValueError` (they used to reach OpenSearch)
- `lexical_search` / `hybrid_search` reject empty or whitespace-only `query` before calling OpenSearch
- Empty embedding sequences raise `ValueError` (`knn_search` / `hybrid_search`); wrong-length vectors still raise as in 0.1.1

### Changed

- Package version `0.5.1`
- `Hit.raw` / `SearchResult.raw` default to `{}` so you can construct them without the OpenSearch payload; `parse_search_response` still fills `raw`
- `HybridConfig` / `HybridKit` `__repr__` omit credentials
- Example scripts share `embed_documents` / `wait_for_opensearch` and exit with a `docker compose up -d` hint if the cluster is down
- README, CONTRIBUTING, and ROADMAP aligned to the real facade (`0.5.x` is polish/harden)

### Added

- Thin `Makefile`: `make test`, `make lint`, `make demo-up`, `make demo-down`
- Optional `pytest-cov` on the `dev` extra

## [0.5.0] - 2026-09-17

Ops helpers and a light local timing script around the frozen v0.3 facade. No breaking renames.

### Added

- `HybridKit.put_alias` / `delete_alias` / `get_alias` / `swap_alias` — thin OpenSearch alias helpers (cutover, not a full index-management product)
- `HybridKit.with_index(name)` — clone a kit onto another index or alias, sharing the client
- `examples/benchmark_retrievers.py` — BM25 vs kNN vs hybrid hit ids, scores, and wall time (ms) on a fixed demo corpus
- README aliases / cutover and benchmark notes

### Changed

- Package version `0.5.0`
- `ROADMAP.md` marks alias helpers and the light benchmark as shipped; Neural Search and Dify marketplace stay unshipped

## [0.4.0] - 2026-09-17

Optional retriever extras around the frozen v0.3 facade. No breaking renames.

### Added

- Optional extra `langchain` (`langchain-core>=0.2`) and `llama-index` (`llama-index-core>=0.10`)
- `os_hybrid_kit.integrations.langchain.HybridKitRetriever` — LangChain `BaseRetriever` over `hybrid_search` / `lexical_search` / `knn_search`
- `os_hybrid_kit.integrations.llama_index.HybridKitRetriever` — LlamaIndex retriever returning `NodeWithScore`
- `InstallError` when an extra is missing at import
- [docs/INTEGRATIONS.md](docs/INTEGRATIONS.md)

### Changed

- Package version `0.4.0`
- `ROADMAP.md` marks LangChain / LlamaIndex extras as shipped

## [0.3.0] - 2026-09-17

Resume-ready freeze of the v0.1 facade. No breaking renames.

### Added

- `CHANGELOG.md`
- `docs/PRODUCTION.md` — production checklist (dimension, OpenSearch version vs fusion processors, RRF vs score thresholds, `index.knn` / engine, pipeline names, HTTPS auth, bulk refresh)
- `docs/NOTES.md` — when hybrid beats BM25-only / kNN-only, how to read latency, filter / `_source` tips
- `EmbedFn` (`typing.Protocol`) for query embedders; used by the Dify adapter; exported from `os_hybrid_kit`
- README Stable API (0.3) note and links to changelog, production checklist, notes, and roadmap

### Changed

- Package version `0.3.0`
- `ROADMAP.md` marks v0.3 shipped

## [0.2.0] - 2026-09-17

Prove the kit against a live OpenSearch without expanding product scope.

### Added

- CI `integration` job: `docker compose` OpenSearch 2.19.6, then `pytest -m integration`
- `HybridKit.lexical_search` (BM25 `match`, no search pipeline)
- `HybridKit.knn_search` (raw `knn`, no search pipeline)
- `examples/compare_retrievers.py` — BM25 vs kNN vs hybrid top-k, plus a `term` filter and `_source` includes
- Git install note (`pip install git+https://github.com/kabishou11/os-hybrid-kit.git`)

### Changed

- Live tests cover lexical / kNN / hybrid on the same index
- README "Prove it" section and CI badge

## [0.1.1] - 2026-09-17

Public API and README aligned to one facade.

### Added

- `HybridConfig.from_env()` — `OPENSEARCH_HOSTS` / `OPENSEARCH_URL`, `OPENSEARCH_INDEX`, `OPENSEARCH_DIM`
- `HybridKit.exists_index` and `HybridKit.delete_index`
- `ROADMAP.md`

### Changed

- Clearer `ValueError` when a query vector length does not match `config.dimension`
- README rewritten around `HybridKit` / `HybridConfig` / `FusionMethod` / `Hit` / `SearchResult`

## [0.1.0] - 2026-09-17

Initial library.

### Added

- `HybridKit` facade: index mapping (`knn_vector` + BM25 text), search-pipeline upsert, bulk index, `hybrid_search`
- Fusion: RRF (`score-ranker-processor`, OpenSearch 2.19+) and weighted normalization (`normalization-processor`, 2.11+)
- Builders: `build_index_body`, `build_pipeline_body`, `build_hybrid_query`, and related helpers
- Thin Dify adapter (`adapters/dify/`): external-knowledge `/retrieval` plus a VDB stub
- Docker Compose demo (OpenSearch 2.19.6, security plugin off) and `examples/seed_and_search.py`
- Unit tests and GitHub Actions lint/unit CI
