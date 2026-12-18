# GMAI GEO Simulation

GMAI GEO Simulation evaluates Generative Engine Optimization (GEO) by
measuring retrieval, reranking, and cited answer generation. It includes a
Hong Kong insurance study, Azure Foundry backends, a read-only analyst web
interface, and tools for freezing and inspecting the corpus.

The current baseline uses 30 English-language Hong Kong prompts and 380 frozen
documents. Retrieved results, reranked passages, and 30 generated answers are
saved under `experiments/azure_hk_all30_generation/baseline/`. The earlier
five-prompt reference run remains unchanged.

No optimization or target selection is included in the current study. The
Manulife editing inventory is for analysis only and is not enforced by the
experiment runner.

## Study Files

- `assets/prompt_bank_hk_en.csv`: 30 Hong Kong prompt IDs and text.
- `data/corpus/hk_en_tavily_v1_frozen/`: frozen snapshot manifests and mappings.
- `data/editing/hk_en_tavily_v1_manulife/`: Manulife editing candidates.
- `experiments/azure_hk_first5_generation/`: original five-prompt reference.
- `experiments/azure_hk_all30_generation/`: completed 30-prompt baseline.
- `assets/retrieval_pipeline.html`: retrieval and generation flow diagram.

Captured webpage bodies are not stored in Git. Restore the approved local
snapshot and verify it against `data/corpus/hk_en_tavily_v1_frozen/manifest.json`
before rebuilding indices or making model calls.

## Requirements

- Python 3.11+
- Java 21 for Pyserini/Lucene
- Node.js 22.12+ for the web interface
- OpenAI API credentials or an Azure OpenAI deployment

Install Python dependencies:

```bash
pip install -r requirement.txt
python -m playwright install chromium
```

Copy the environment template and configure the providers you use:

```bash
cp .env.example .env.local
```

See `.env.example` for Azure endpoints, deployments, OpenAI settings, Tavily,
and reranker options.

## Run the Analyst Interface

The interface is read-only. It loads saved documents, retrieval and reranking
results, answer contexts, citations, and optional relevance reviews without
crawling or making model calls.

Install the web dependencies:

```bash
uv pip install --python .venv/bin/python -r web/requirements.txt
npm --prefix web ci
```

Start the API and UI in separate terminals:

```bash
.venv/bin/python -m uvicorn src.web.app:app --host 127.0.0.1 --port 8000
npm --prefix web run dev
```

Open `http://127.0.0.1:5173`. The default snapshot is
`data/corpus/hk_en_tavily_v1_frozen`; saved runs are discovered under
`experiments/`. Override local paths with `SAGEO_UI_SNAPSHOT_DIR` and
`SAGEO_UI_EXPERIMENTS_DIR`.

This tool is intended for loopback use only.

## Azure Setup

To use Azure Foundry for generation, optimization, and reranking:

```dotenv
SAGEO_LLM_PROVIDER=azure
SAGEO_RERANKER_PROVIDER=azure
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=your-deployment-name
AZURE_OPENAI_AUTH=entra
SAGEO_AZURE_MAX_CONCURRENT=4
```

`AZURE_OPENAI_DEPLOYMENT` is the deployment name. Azure reranking does not
require a local Qwen/vLLM GPU.

## Run a Baseline

Check the original five-prompt runner first:

```bash
python -m src.scripts.run_first5_baseline --phase inputs
python -m src.scripts.run_first5_baseline --phase all
```

Run all 30 frozen prompts in a fresh output directory:

```bash
SAGEO_TRIAL_OUTPUT_DIR=experiments/azure_hk_all30_generation \
  python -m src.scripts.run_first5_baseline --all-prompts
```

The runner builds the Lucene index, retrieves 100 passages per prompt,
reranks those passages, and generates answers from the top 10. Completed phases
reuse checkpoints. Generation and reranking make paid API calls.

## Run Experiments

Generate a normal baseline, then run an experiment:

```bash
python -m src.scripts.run_baseline
python -m src.scripts.main --scope body --methods fluency
```

Useful phase and scope options:

```bash
python -m src.scripts.run_baseline --phase index|retrieval|rerank|generation|targets
python -m src.scripts.main --scope body|structured|both --methods fluency
python -m src.scripts.main --scope both --methods all
python -m src.scripts.main --scope body --methods fluency --phase optimization
```

Experiment phases are `optimization`, `index`, `retrieval`, `rerank`,
`generation`, `evaluation`, and `all`. Individual phases require their earlier
artifacts.

Optimization methods are registered in
`src/modules/utils/sageo_methods.py`. Structured fields and body text can be
optimized independently or together.

## Build or Inspect the Corpus

Search Tavily and crawl results:

```bash
python -m src.scripts.search_tavily --limit 1
python -m src.crawling.crawler \
  --input google_search_results/hk_en_tavily_v1/tavily_search_results.jsonl \
  --suffix hk_en_tavily_v1
```

Freeze and verify the Hong Kong corpus:

```bash
python -m src.scripts.freeze_corpus
python -m src.scripts.freeze_corpus --verify
```

Build the Manulife candidate inventory:

```bash
python -m src.scripts.build_editing_inventory
```

The frozen corpus is not a relevance-verified or market-verified list. Candidate
hostnames are domain matches, not evidence of language, market relevance, or
product accuracy.

## Evaluate Generated Answers

Run the standalone Azure dimension judge:

```bash
python -m src.scripts.judge_dimensions \
  --generations experiments/azure_hk_all30_generation/baseline/3_generation_results.json \
  --check

python -m src.scripts.judge_dimensions \
  --generations experiments/azure_hk_all30_generation/baseline/3_generation_results.json \
  --output-dir experiments/azure_hk_all30_generation/dimension_judge
```

The judge assesses D2 provider comparison and D3 reputation/sentiment only.
It uses generated answers and does not verify external facts or retrieved
support.

## Tests

Run focused offline tests:

```bash
python -m unittest discover -s tests -p 'test_web_api.py' -v
python -m unittest discover -s tests -p 'test_freeze_corpus.py' -v
python -m unittest discover -s tests -p 'test_search_tavily.py' -v
python -m unittest discover -s tests -p 'test_editing_policy.py' -v
python -m unittest discover -s tests -p 'test_dimension_judge.py' -v
npm --prefix web run build
```

## Output Layout

```text
experiments/
├── baseline/
│   ├── 1_retrieval_results.json
│   ├── 2_rerank_results.json
│   ├── 3_generation_results.json
│   └── 4_targets.json
└── <scope>/<method>/
    ├── 1_optimized_documents.json
    ├── 2_retrieval_results.json
    ├── 3_rerank_results.json
    ├── 4_generation_results.json
    └── 5_evaluation_results.json
```

## Research Attribution

This project builds on
[SAGEO Arena](https://github.com/happysnail06/SAGEO_Arena), including the
original [paper](https://arxiv.org/abs/2602.12187),
[dataset](https://huggingface.co/datasets/yonsei-dli/SAGEO-Arena), and
upstream pipeline. The frozen Hong Kong study and its recorded results are
separate from the original benchmark.
