# GMAI GEO Simulation

GMAI GEO Simulation helps the Manulife team test content visibility through retrieval, reranking, and cited answer generation. See [README.md](../README.md) for Azure setup, the frozen Hong Kong study, and experiment examples.

## Setup and commands

Run module commands from the repository root. Use Python 3.11+ and Java 21 for Pyserini/Lucene. Configure Azure or OpenAI in `.env.local`; the template is [.env.example](../.env.example). Only the local Qwen/vLLM backend needs CUDA; the Azure reranker skips GPU setup. Keep the compatible OpenAI SDK bounds in `requirement.txt` for keyless Pyserini imports.

```bash
pip install -r requirement.txt
python -m playwright install chromium
python -m src.crawling.crawler
python -m src.scripts.run_baseline --check
python -m src.scripts.run_baseline
python -m src.scripts.main --scope body --methods fluency
```

Download the released queries to `data/queries/` and Google results to `data/google_search_results/google_search_responses.jsonl` before crawling. The crawler writes `data/corpus/documents_filtered.jsonl`.

For a small baseline smoke run or a single experiment phase:

```bash
python -m src.scripts.run_baseline --test --datasets debate --num_per_dataset 5
python -m src.scripts.main --scope body --methods fluency --phase optimization --num_per_dataset 1
```

These are pipeline smoke runs, not unit tests: they still require corpus data, and generation/optimization make paid API calls. Paths are relative to the configured experiment root (`experiments/` by default, `experiments/azure/` for Azure, overridable with `SAGEO_EXPERIMENTS_DIR`). Baseline test mode writes `baseline_test/` and still indexes the full corpus. Experiments read `baseline/`; sampled experiments write `test_1/body/fluency/` and require a complete normal baseline.

Baseline `--phase` accepts one of `index`, `retrieval`, `rerank`, `generation`, `targets`, or `all`. Experiment `--phase` accepts comma-separated phases: `optimization`, `index`, `retrieval`, `rerank`, `generation`, `evaluation`, or `all`. Running an individual phase requires its earlier artifacts. Both runners accept `--gpu_ids 0,1`; GPU detection is bypassed when `SAGEO_RERANKER_PROVIDER=azure`.

For the included frozen corpus, use `python -m src.scripts.run_first5_baseline`; it runs only index/retrieval/rerank/generation for the first five prompts. Set `SAGEO_TRIAL_OUTPUT_DIR` to a fresh root; committed reference results omit runtime/model settings and rebuildable indices. This runner does not optimize or select targets. The Manulife inventory is not active enforcement in the general experiment runner; wire eligibility guards before using it for this study.

Git includes corpus manifests and mappings, not captured page bodies. Restore the complete approved snapshot separately and verify its hashes before using it. Preserve the recorded hashes; missing inputs are not a reason to weaken verification.

## MCP

[.mcp.json](../.mcp.json) configures Playwright MCP for inspecting crawl targets through Copilot in VS Code. It uses `npx` with Node.js 20+ and an isolated browser profile. `NODE_USE_SYSTEM_CA=1` lets supported Node releases use the system certificate store while retaining TLS verification. Start/approve the server through **Chat: Open Customizations > MCP Servers**.

## Architecture

- [Crawler](../src/crawling/crawler.py): reconstructs the corpus from URLs using HTTP fetching with Playwright fallback, structured-field extraction, and quality/bot filters. Resume identity is `(query_id, link)`, including previously failed URLs.
- [Baseline runner](../src/scripts/run_baseline.py): builds field indices, retrieves 100 chunks, reranks them, generates from the top 10, then selects one target from each successful generation context using seed 42. Targets are shared across methods and need not have been cited.
- [Experiment runner](../src/scripts/main.py): reads the baseline, optimizes unique target documents, substitutes them into a full-corpus experiment index, then repeats retrieval/reranking/generation and compares results. Baseline data remains read-only.
- [Retriever](../src/modules/retriever_bm25.py): separate Lucene indices for title, meta description, headings, JSON-LD text, and body. Weighted reciprocal-rank fusion adds parent-document structural scores to body-chunk scores; output remains passage-level.
- [Reranker](../src/modules/reranker.py): Qwen3-Reranker-4B via vLLM scores passages with yes/no log probabilities. [Generator](../src/modules/generator.py): LangChain/OpenAI structured answers over ordered, HTML-like passages. [Optimizer](../src/modules/optimizer.py): asynchronous OpenAI Responses API with scope-specific Pydantic output schemas.
- [Evaluation](../src/evaluation/evaluate.py): compares document visibility at each stage and writes aggregate metrics plus per-query results. Retrieval uses Hit@20; reranking uses Hit@10; generation uses citation rate and first-citation rank.

## Extension conventions

- Add optimization methods as `GEOMethod` subclasses in [sageo_methods.py](../src/modules/utils/sageo_methods.py) and register them in `GEO_METHODS`; CLI validation and `--methods all` use that registry. Templates use Python `str.format`, so literal JSON braces must be doubled.
- CLI scopes are `body`, `structured`, and `both`; `SCOPE_TO_TARGET_FIELDS` maps `both` to the internal value `all`. Implement templates for supported scopes. Combo and `stage_aware` methods currently provide only all-fields templates; use `--scope both` for them.
- Optimization is query-independent: `optimize_document` receives only the document, method, and scope. Structured-only optimization reads body text as context but changes only structural fields.
- Preserve document `_id` across replacement. Body passage IDs are `<doc_id>_chunk_<index>` with zero-based chunk indices, linked through `metadata.json`'s `chunk_to_doc`. Reuse `chunk_text` (256-token chunks, 64-token overlap, sentence-aware) when reconstructing passages; changing chunking requires rebuilding indices and downstream artifacts.
- Structured optimization returns `jsonld_text` in `key: value` form and converts it back to `jsonld`. Reuse [jsonld_extractor.py](../src/modules/utils/jsonld_extractor.py) for extraction/conversion/filtering: retrieval and reranking consume text, while generation consumes filtered JSON-LD.
- Ranked results are `query_id -> [(chunk_id, score), ...]`; JSON serialization turns pairs into arrays. Document rank is the one-based position of its best chunk, not a deduplicated document ranking.
- Keep generation `context_passages` aligned with prompt order. Citations `[1][2]` refer to one-based context positions; generation rank is the target's first position in the unique inline citation order, not its context rank.
- Positive rank delta means improvement (`baseline - optimized`). Per-query deltas are `None` when either rank is absent; aggregate deltas substitute/clamp to 101 for retrieval and 11 for reranking/generation. Preserve this distinction when extending [metrics.py](../src/evaluation/metrics.py) or evaluation.
- Phase outputs are reusable checkpoints. Optimization failures persist in `failed_docs.json`, are skipped on resume, and exclude those documents from the experiment index and their target queries from later phases/evaluation. `--force` regenerates selected phases; rerun dependent phases to avoid stale results.
- Preserve artifact numbering: baseline uses `1_retrieval_results.json` through `4_targets.json`; experiments use `1_optimized_documents.json` through `5_evaluation_results.json` under `experiments/<scope>/<method>/`. Shared path constants come from [src.modules](../src/modules/__init__.py).
