# GraphRAG Project

A dependency-light Python implementation of the GraphRAG pipeline described in the paper
`From Local to Global: A GraphRAG Approach to Query-Focused Summarization`.

This project builds:

- document ingestion
- token-aware chunking
- entity / relationship / claim extraction
- self-reflection extraction loop
- knowledge graph construction
- hierarchical community detection
- bottom-up community summarization
- query-time map-reduce answering

The code runs with only the Python standard library. It includes:

- a heuristic offline mode for local development
- an optional OpenAI-compatible HTTP client driven by environment variables
- fallback to heuristic extraction when remote LLM calls fail, unless `--strict-llm` is used

## Project layout

```text
graphrag_project/
  cli.py
  chunking.py
  community.py
  config.py
  extraction.py
  graph_builder.py
  ingest.py
  llm.py
  models.py
  pipeline.py
  prompts.py
  query_engine.py
  storage.py
  summarization.py
  utils.py
```

## Quick start

Index a folder of `.txt` or `.md` files:

```powershell
python -m graphrag_project.cli index --input .\corpus --output .\artifacts\index.json
```

Ask a question:

```powershell
python -m graphrag_project.cli answer --index .\artifacts\index.json --query "What are the main themes?"
```

Use the built-in sample corpus helper:

```powershell
python -m graphrag_project.cli init-sample --output .\sample_corpus
python -m graphrag_project.cli index --input .\sample_corpus --output .\artifacts\sample_index.json
python -m graphrag_project.cli answer --index .\artifacts\sample_index.json --query "What trends connect the documents?"
```

Run the tests:

```powershell
python -m unittest discover -s tests -v
```

## GitHub-ready setup

This repo includes:

- `.gitignore` for caches, artifacts, and env files
- `.env.example` for local configuration
- `pyproject.toml` for packaging metadata
- `LICENSE` using MIT
- a small `unittest` suite

Recommended first publish flow:

```powershell
git init
git add .
git commit -m "Initial GraphRAG MVP"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

## Optional LLM mode

Set:

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL` (optional, defaults to `https://api.openai.com/v1`)
- `OPENAI_MODEL` (optional, defaults to `gpt-4.1-mini`)

Then pass:

```powershell
python -m graphrag_project.cli index --input .\corpus --output .\artifacts\index.json --llm openai
```

If no API key is present, the project falls back to heuristic extraction and summarization.

### Windows PowerShell setup

Set the variables for your current terminal session:

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
$env:OPENAI_MODEL="gpt-4.1-mini"
$env:OPENAI_BASE_URL="https://api.openai.com/v1"
```

Check that the project can see them:

```powershell
python -m graphrag_project.cli check-openai
```

Run indexing with the OpenAI backend:

```powershell
python -m graphrag_project.cli index --input .\sample_corpus --output .\artifacts\sample_index_openai.json --llm openai
```

Then ask a question:

```powershell
python -m graphrag_project.cli answer --index .\artifacts\sample_index_openai.json --query "What trends connect the documents?" --llm openai
```

If you want the variables to persist for future PowerShell sessions, run:

```powershell
setx OPENAI_API_KEY "your_api_key_here"
setx OPENAI_MODEL "gpt-4.1-mini"
setx OPENAI_BASE_URL "https://api.openai.com/v1"
```

Then open a new terminal before running the CLI.

If the remote API is blocked, over quota, or otherwise unavailable, the project now falls back to local heuristic extraction by default. To force a hard error instead, add `--strict-llm`.

## Notes

- The original paper uses Leiden community detection. This implementation provides a pure-Python hierarchical splitter so the system works without third-party graph libraries.
- The interfaces are intentionally modular, so swapping in a stronger extractor, embeddings, or a Leiden implementation is straightforward.

## Roadmap

- replace heuristic extraction with stronger local or hosted model integrations
- add better entity resolution and graph deduplication
- support richer corpus formats such as PDF extraction and JSON records
- add optional graph backends for more paper-faithful community detection
- add benchmarking against vector-RAG baselines
