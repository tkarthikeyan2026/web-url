# WebMind AI

WebMind AI crawls public websites, extracts their content, creates normalized CPU embeddings, and indexes those embeddings per crawl job for semantic retrieval. It generates answers with a locally hosted open-source LLM, preserves website-specific conversations, and does not use paid APIs.

## Project structure

```text
.
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   └── api.py
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── crawler.py
│   │   │   ├── embeddings.py
│   │   │   ├── extractor.py
│   │   │   ├── content_processing.py
│   │   │   ├── context_builder.py
│   │   │   ├── processing_storage.py
│   │   │   ├── query_processing.py
│   │   │   ├── retrieval.py
│   │   │   ├── retrieval_evaluation.py
│   │   │   ├── answer_generation.py
│   │   │   ├── answer_grounding.py
│   │   │   ├── conversation_storage.py
│   │   │   ├── llm/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── base.py
│   │   │   │   ├── llm_factory.py
│   │   │   │   ├── huggingface_local_provider.py
│   │   │   │   └── ollama_provider.py
│   │   │   ├── storage.py
│   │   │   ├── text_processing.py
│   │   │   ├── vector_index.py
│   │   │   └── url_utils.py
│   │   ├── main.py
│   ├── tests/
│   │   ├── test_api.py
│   │   ├── test_answer_generation.py
│   │   ├── test_answer_grounding.py
│   │   ├── test_conversations.py
│   │   ├── test_llm.py
│   │   ├── test_content_processing.py
│   │   ├── test_embeddings.py
│   │   ├── test_retrieval.py
│   │   ├── test_text_processing.py
│   │   └── test_vector_index.py
│   ├── pytest.ini
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── AnalyzedPages.jsx
│   │   │   ├── ChatPreview.jsx
│   │   │   ├── ChatWorkspace.jsx
│   │   │   ├── ConversationHistory.jsx
│   │   │   ├── FeatureCard.jsx
│   │   │   ├── ProcessingPanel.jsx
│   │   │   └── StatusPanel.jsx
│   │   ├── services/
│   │   │   └── api.js
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── index.html
│   ├── package-lock.json
│   ├── package.json
│   └── vite.config.js
├── .gitignore
└── README.md
```

## Requirements and installation

- Python 3.10+
- Node.js 20.19+ or 22.12+
- npm

From the repository root, create the backend environment and install dependencies:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Installing the CPU-only PyTorch wheel first avoids downloading CUDA packages. Sentence Transformers then reuses that installation for CPU inference. On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` and run the same installation commands.

In another terminal:

```bash
cd frontend
npm install
```

The first content-processing job downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face if it is not already cached. No paid API or key is used.

## Run locally or in GitHub Codespaces

Start the backend from `backend/`:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Start the frontend from `frontend/`:

```bash
npm run dev -- --host 0.0.0.0
```

In Codespaces, preview forwarded port **5173** from the **Ports** tab. Vite proxies `/api/*` and `/health` to backend port **8000**. Forward port 8000 as well to visit the API directly; FastAPI docs are at `/docs`.

## API

- `GET /health` — health check.
- `GET /api/status` — application status.
- `POST /api/analyze` — starts a website crawl; accepts `{"url":"https://example.com"}`.
- `GET /api/status/{job_id}` — crawl status and progress.
- `GET /api/pages/{job_id}` — extracted page list.
- `GET /api/pages/{job_id}/{page_id}` — extracted source text and metadata.
- `POST /api/process/{job_id}` — queues text cleaning, chunking, and embedding for a completed crawl.
- `GET /api/process/status/{job_id}` — processing status, page/chunk counts, model, dimension, and processing errors.
- `GET /api/process/chunks/{job_id}` — chunk metadata and text in embedding order.
- `POST /api/index/{job_id}` — creates a per-job FAISS cosine-similarity index from saved embeddings.
- `GET /api/index/status/{job_id}` — index status, vector count, dimension, model, and creation timestamp.
- `POST /api/search/{job_id}` — searches the index; accepts `{"question":"What does this website provide?","top_k":5}`.
- `POST /api/retrieve/{job_id}` — applies relevance filtering, deduplication, and context limits; accepts `{"question":"What does this website provide?","top_k":5}`.
- `GET /api/retrieve/status/{job_id}` — reports index availability, model/dimension, and active retrieval configuration.
- `POST /api/answer/{job_id}` — retrieves website passages and asks the configured local LLM for a grounded answer; accepts `{"question":"What does this website provide?"}`.
- `GET /api/llm/status` — reports configured provider/model, connection and model availability, and any error.
- `POST /api/conversations` — starts a conversation for a completed, indexed crawl job.
- `GET /api/conversations` — lists saved conversation summaries.
- `GET /api/conversations/{conversation_id}` — loads a conversation and its ordered messages.
- `POST /api/conversations/{conversation_id}/messages` — saves a visitor question and generates a website-grounded answer.
- `DELETE /api/conversations/{conversation_id}` — deletes only the selected conversation.

Processing is idempotent for jobs already completed. Status values include `not_started`, `queued`, `processing`, `completed`, `completed_with_errors`, and `failed`.

## Processing and storage

The default model is `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), loaded once per backend process and used on CPU. Chunking targets 500 model-tokenizer tokens with 75-token overlap, preserving sentence boundaries and heading context where possible. Oversized individual sentences are split only when necessary. Each chunk has a unique ID plus its job, source page, title, index, text, and exact token count.

Set these optional environment variables before starting the backend:

- `WEBMIND_CHUNK_SIZE` — target chunk tokens, 1–510 (default `500`).
- `WEBMIND_CHUNK_OVERLAP` — overlap tokens, less than chunk size (default `75`).
- `WEBMIND_EMBEDDING_BATCH_SIZE` — inference batch size, 1–256 (default `32`).
- `WEBMIND_PROCESSED_DATA_DIR` — processed output root (default `backend/data/processed`).
- `WEBMIND_DATA_DIR` — crawl JSON root (default `backend/data/websites`).

For each job, `chunks.json`, `embeddings.npy`, and `metadata.json` are stored in `backend/data/processed/{job_id}/`. Chunk order matches NumPy embedding row order; `embedding_chunk_ids` in metadata records that alignment. Original extracted page text remains in the crawl JSON, while cleaned chunk text and source metadata are saved alongside the vectors.

## FAISS indexing and semantic search

After processing succeeds, **Create Search Index** builds a `faiss-cpu` `IndexFlatIP` for that job. Stored embeddings are validated and normalized before indexing; inner product over normalized vectors provides cosine similarity. Existing valid indexes are reused, and corrupted indexes are reported and can be rebuilt from the Phase 3 artifacts without regenerating embeddings.

Each crawl job has an isolated directory under `backend/data/vector_indexes/{job_id}/` containing `index.faiss`, `vector_metadata.json`, and `index_info.json`. The ordered metadata mapping includes each vector position, chunk ID, page URL/title, chunk index, and source text. Search returns the closest passages with similarity scores and clickable source URLs; missing or corrupted indexes return explicit errors rather than fabricated results.

Set `WEBMIND_VECTOR_INDEX_DIR` to use a different vector-index root. Search defaults to `top_k=5` and accepts values from 1 through 50. It embeds each question with the existing singleton Sentence Transformer runtime.

Example response (placeholder text only):

```json
{
  "question": "What does this website provide?",
  "num_results": 1,
  "results": [
    {
      "chunk_id": "<chunk-id>",
      "page_title": "<extracted page title>",
      "page_url": "<source page URL>",
      "chunk_text": "<retrieved extracted passage>",
      "similarity_score": 0.82,
      "chunk_index": 0
    }
  ]
}
```

The retrieval endpoint prepares grounded passages and structured context. The Phase 6 answer endpoint passes that retrieved context to the configured local LLM provider (Ollama or Hugging Face); it does not regenerate website embeddings or bypass FAISS retrieval.

## Website conversations (Phase 7)

Conversations are stored as individual JSON files in `backend/data/conversations` by default. Set `WEBMIND_CONVERSATIONS_DIR` to use another local directory. Each record contains the associated crawl job, website URL and title, a conversation title, timestamps, and ordered user/assistant messages including answer status and source references. Atomic file replacement is used for updates; no database or new runtime dependency is required.

Starting a conversation requires a completed crawl, completed content processing, and a valid ready FAISS index. Messages use the existing retrieval and `answer_question` service. Earlier turns are persisted for display only and are not added to the LLM prompt as factual context. Unsupported questions keep the existing insufficient-context behavior, and LLM failures are returned as explicit service errors. Deleting a conversation does not remove its crawl, processed content, embeddings, or index.

Example create and send flow:

```bash
curl -X POST http://localhost:8000/api/conversations \
  -H 'Content-Type: application/json' \
  -d '{"job_id":"<completed-indexed-job-id>"}'

curl -X POST http://localhost:8000/api/conversations/<conversation-id>/messages \
  -H 'Content-Type: application/json' \
  -d '{"message":"What services does this website provide?"}'
```

The message response returns the updated conversation, including the user message, assistant answer, `answer_status`, and sources containing the original page titles and URLs. The dashboard lists saved conversations so they can be reopened after a refresh, displays source links, and supports deleting one conversation without affecting website data.

Example retrieval response (passage and source values are placeholders):

```json
{
  "question": "What does this website provide?",
  "job_id": "<crawl-job-id>",
  "retrieval_status": "sufficient_context",
  "retrieved_passage_count": 1,
  "retrieved_passages": [
    {
      "chunk_id": "<chunk-id>",
      "page_title": "<extracted page title>",
      "page_url": "<source page URL>",
      "chunk_index": 0,
      "chunk_text": "<retrieved website passage>",
      "similarity_score": 0.82
    }
  ],
  "similarity_scores": [0.82],
  "source_page_titles": ["<extracted page title>"],
  "source_urls": ["<source page URL>"],
  "context": {
    "job_id": "<crawl-job-id>",
    "question": "What does this website provide?",
    "context": [
      {
        "chunk_id": "<chunk-id>",
        "page_title": "<extracted page title>",
        "page_url": "<source page URL>",
        "chunk_index": 0,
        "chunk_text": "<retrieved website passage>",
        "similarity_score": 0.82
      }
    ],
    "sources": [{"title": "<extracted page title>", "url": "<source page URL>"}],
    "context_text": "<source and passage text for a future LLM>",
    "context_token_count": 24
  },
  "insufficient_context": false,
  "similarity_threshold": 0.3
}
```

Retrieval defaults to `top_k=5`, at most 10 passages, a 0.30 minimum cosine similarity, and a 3000-token context limit. The threshold was checked with controlled model-embedded passages (a relevant technology-services passage scored 0.548, while the unrelated Jupiter question's best score was 0.161). Tune it for the target sites using labeled examples rather than treating it as a universal relevance guarantee. Configure retrieval with:

- `WEBMIND_RETRIEVAL_MIN_SIMILARITY` — cosine score threshold, -1 to 1 (default `0.30`).
- `WEBMIND_RETRIEVAL_MAX_PASSAGES` — maximum retrieved passages, 1–10 (default `10`).
- `WEBMIND_RETRIEVAL_CONTEXT_MAX_TOKENS` — complete serialized context limit (default `3000`).

Passages are included whole or omitted; they are never cut mid-chunk. The retrieval evaluation helper reports Recall@K, Precision@K, MRR, source attribution correctness, and false-positive rate for explicitly labeled unrelated questions. Metrics without relevance labels are returned as `null`, not estimated.

## LLM answer generation (Phase 6)

The answer service calls the existing retrieval pipeline first. If retrieval reports insufficient context, it returns an explicit fallback without contacting the LLM. Otherwise it sends the question and retrieved passages to a provider through a small provider interface. The Ollama adapter sends a non-streaming chat request and uses only source URLs already present in retrieved context. Website passages are marked as untrusted reference data in the system prompt. Provider connection failures, missing models, timeouts, and empty responses are reported explicitly; no synthetic answer is returned.

The default configuration uses the local Ollama provider and `qwen2.5:1.5b`. Set these environment variables in the backend process as needed:

- `LLM_PROVIDER` — provider name (default `ollama`).
- `OLLAMA_BASE_URL` — Ollama server URL (default `http://localhost:11434`).
- `OLLAMA_MODEL` — installed Ollama model tag (default `qwen2.5:1.5b`).
- `LLM_TIMEOUT` — generation timeout in seconds (default `120`, max `600`).
- `LLM_MAX_TOKENS` — generation limit (default `512`, range `1`–`8192`).
- `LLM_TEMPERATURE` — generation temperature (default `0.1`, range `0`–`2`).

Install Ollama on the machine that will host inference using the official installer for Linux, macOS, or Windows from [ollama.com/download](https://ollama.com/download). On Linux, the documented install command is:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Start the Ollama server if it is not already running, then download the default model:

```bash
ollama serve
# In another terminal:
ollama pull qwen2.5:1.5b
ollama list
```

The first model download requires an internet connection and several gigabytes of free disk space. Ollama and its model are not installed or downloaded automatically by WebMind AI. CPU inference is supported but can be slower than GPU inference.

The default backend URL assumes Ollama is running on the same host as FastAPI. In Codespaces or container deployments, install/run Ollama where the backend can reach it and set `OLLAMA_BASE_URL` to that reachable address. Do not expose the Ollama port publicly without appropriate network controls.

### Local Hugging Face provider

WebMind AI can also keep an open-weight Hugging Face model entirely in local process memory. This provider does not call Hugging Face Inference Providers or a hosted inference API; model weights may be downloaded from the public Hugging Face repository with the standard Transformers cache.

Configure it with:

- `LLM_PROVIDER=huggingface_local`
- `HF_MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct` — default, or use `Qwen/Qwen2.5-0.5B-Instruct` for lower memory use.
- `HF_DEVICE=cpu` or `HF_DEVICE=cuda`; `HF_DEVICE=auto` selects CUDA when available and otherwise CPU.
- `HF_MAX_NEW_TOKENS=300`
- `LLM_TIMEOUT=120`
- `LLM_TEMPERATURE=0.1`

Example backend startup:

```bash
cd backend
LLM_PROVIDER=huggingface_local \
HF_MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct \
HF_DEVICE=auto \
HF_MAX_NEW_TOKENS=300 \
.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The provider loads the tokenizer and model once, reuses the in-process model, uses the existing chat template where supported, and reports loading/inference/empty-response failures explicitly. The 1.5B model may require roughly 3 GB or more in a bfloat16 CPU setup and more RAM when float32 is required. The 0.5B model is a lower-memory alternative. No Hugging Face token or paid account is required for these public model repositories.

After starting the backend, check availability:

```bash
curl http://localhost:8000/api/llm/status
```

The response reports whether Ollama is reachable and whether the configured model is installed. A connected server with a missing model includes the `ollama pull ...` command in its error detail.

Once a website has completed crawling, content processing, and index creation, test an answer:

```bash
curl -X POST http://localhost:8000/api/answer/<job-id> \
  -H 'Content-Type: application/json' \
  -d '{"question":"What services does this website describe?"}'
```

Example response shape (answer and website source values are illustrative placeholders):

```json
{
  "job_id": "<crawl-job-id>",
  "question": "What services does this website describe?",
  "answer": "<concise answer grounded in retrieved website passages>",
  "answer_status": "answered",
  "sources": [
    {
      "page_title": "<retrieved page title>",
      "page_url": "<retrieved source page URL>"
    }
  ],
  "retrieved_passages": 2,
  "model": "qwen2.5:1.5b"
}
```

If there is no sufficient context, the response has `answer_status: "insufficient_context"` with no sources and the LLM is not called. If the LLM is down or unavailable, the endpoint responds with an explicit HTTP 503 error. The dashboard displays model availability, generated answers, and clickable source links; it does not create conversational memory.

Common troubleshooting:

- **Connection refused:** start `ollama serve`, verify `OLLAMA_BASE_URL`, and confirm the backend host can reach that URL.
- **Model unavailable:** run `ollama pull qwen2.5:1.5b` or set `OLLAMA_MODEL` to an installed tag.
- **Generation timeout:** increase `LLM_TIMEOUT` or use a smaller model; first inference may take longer while the model loads.
- **Insufficient context:** confirm crawling, processing, and index creation completed; ask a question supported by the extracted pages or tune the Phase 5 similarity threshold.
- **Codespaces networking:** `localhost` refers to the backend container itself. Ollama must run in that environment or `OLLAMA_BASE_URL` must point to a network address accessible from it.

## Claim-level answer grounding (Phase 6.1)

Before an answer is returned or saved to a conversation, `answer_grounding.py` checks each model sentence against the actual retrieved passage text and the cited passage's source. A claim is retained only when all of its meaningful terms, an ordered multiword phrase, and any numeric details appear in that same passage. Numeric checks preserve details such as currency, percentages, and `+` qualifiers. A citation to another retrieved page cannot make a claim pass.

If generated claims do not pass these conservative checks, WebMind AI selects short, question-relevant exact excerpts from the retrieved passages and adds citations from those passages. Navigation prompts such as “Learn more” are excluded from this fallback. If no suitable excerpt is available, the answer is marked `insufficient_context`; the model is not used to invent a replacement. Sources are retained only for accepted claims/excerpts, and each title/URL pair is checked against pages belonging to the current crawl job. Citation IDs are compacted to match the returned source-list order, which the chat UI displays beside each safe external source link. Conversation records therefore save the verified final answer and its validated sources.

This deterministic verifier is intentionally conservative, not a proof of truth: exact phrase and detail checks can reject valid paraphrases, while matching text cannot determine whether a website itself is inaccurate. Similarity scores are only retrieval signals, not factual verification. The existing retrieval threshold remains unchanged.

Focused mocked verifier and answer-pipeline tests:

```bash
cd backend
.venv/bin/pytest -q tests/test_answer_grounding.py tests/test_answer_generation.py
```

Real CPU inference uses the configured local Hugging Face model; it does not call a hosted inference endpoint. In the Phase 6.1 verification, the existing NYB Infotech crawl job `07b1a13ca9354a20ab58c55cef8a173a` was reused (20 crawled pages, 31 processed chunks and 31 ready FAISS vectors). With `Qwen/Qwen2.5-0.5B-Instruct`, the model's unsupported service-list phrase (“About NYB Infotech”) did not appear in the final answer; the response instead used cited retrieved excerpts. The contact-details question returned the exact crawled email excerpt from `https://nybinfotech.com/contact`. Tokyo population, CEO personal phone, and last-year revenue were all insufficient-context responses, with no sources and no LLM generation. Final answer/source payloads were persisted and reopened through the conversation API during that test.

## Example chunk and embedding output

Chunk content is taken from each site's extracted text; this schema example uses placeholders rather than fabricated website content:

```json
{
  "chunk_id": "<generated-id>",
  "job_id": "<crawl-job-id>",
  "page_id": "<source-page-id>",
  "page_url": "<source-page-url>",
  "page_title": "<extracted-page-title>",
  "chunk_index": 0,
  "chunk_text": "<heading context and extracted sentences>",
  "token_count": 487
}
```

For `N` chunks, `embeddings.npy` has shape `(N, 384)` and each row is unit-normalized for cosine similarity. No embedding values are included in API responses.

## Tests and build

Run backend tests from `backend/`:

```bash
pytest
```

Run the optional real-model CPU embedding and FAISS search integration tests (downloads the model if needed):

```bash
WEBMIND_RUN_REAL_MODEL_TESTS=1 pytest -q tests/test_embeddings.py tests/test_vector_index.py tests/test_retrieval.py
```

Build the frontend from `frontend/`:

```bash
npm run build
```
