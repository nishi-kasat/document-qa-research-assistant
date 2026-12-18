# Document Q&A Research Assistant

A Retrieval-Augmented Generation (RAG) application for asking natural-language questions against uploaded PDF, TXT, and Markdown documents, with page-level citations, configurable retrieval strategies, and a built-in heuristic evaluation dashboard. Built with Streamlit, LangChain, and FAISS/Chroma.

## Technical Overview

The app lets a user upload one or more documents, chunks and embeds them, indexes the chunks in a vector store, and answers questions by retrieving the most relevant chunks and passing them to an LLM (or an offline extractive fallback) inside a grounded prompt. Every answer is returned with citations (source file, page number, similarity score) and a set of automatically computed quality metrics (faithfulness, answer relevance, context precision).

## Problem Statement

Reading and cross-referencing long documents (reports, papers, manuals) to answer specific questions is slow and error-prone, and generic chatbots tend to hallucinate when they lack access to the source material. There is a need for a tool that answers questions strictly from a user's own documents, shows exactly which passages back up each answer, and flags when a question cannot be answered from the uploaded material at all.

## Proposed Solution

The repository implements a classic RAG pipeline, inspected directly from the source:

1. **Ingestion & chunking** — `src/document_processor.py` extracts text page-by-page from PDFs (via `pypdf`) or reads plain text/Markdown files, then splits the text into overlapping chunks with LangChain's `RecursiveCharacterTextSplitter`, attaching source, page number, chunk id, character count, and word count to each chunk's metadata.
2. **Embedding & indexing** — `src/vector_store.py`'s `VectorStoreManager` builds embeddings using one of several selectable backends and indexes the resulting vectors in FAISS or Chroma via LangChain's vector store wrappers.
3. **Retrieval** — queries are embedded and matched against the index using either plain cosine/L2 similarity search or Maximal Marginal Relevance (MMR); FAISS distance scores are converted to a normalized `[0, 1]` similarity score.
4. **Generation** — `src/rag_chain.py`'s `RAGChainManager` assembles the retrieved chunks into a prompt (a "strict" grounded-only template or a "hybrid" template that allows supplementing with general knowledge) and calls Google Gemini or OpenAI; if no API key is supplied it falls back to a deterministic, keyword-overlap-based offline sentence extractor (`_mock_generation`) so the app still produces an answer without any paid API.
5. **Out-of-document detection** — if the best retrieved similarity score is below a configurable threshold, the system either refuses to answer (strict mode) or still responds while flagging the answer as outside document bounds.
6. **Conversational memory** — follow-up questions are rewritten into standalone questions using the last three turns of chat history before retrieval (`condense_question`).
7. **Evaluation** — every turn is scored by `src/evaluation.py`'s `RAGMetricsEvaluator` using simple, local keyword-overlap heuristics (no external judge model), and results are aggregated in a Streamlit dashboard.

## Key Features

- Multi-document upload of PDF, TXT, and Markdown files with page-tracked chunking and per-chunk metadata (chunk id, char/word counts).
- Five selectable embedding backends: local HuggingFace `sentence-transformers/all-MiniLM-L6-v2`, local HuggingFace `BAAI/bge-small-en-v1.5`, a dependency-light scikit-learn TF-IDF vectorizer, Google Gemini `text-embedding-004`, and OpenAI `text-embedding-3-small`.
- Choice of FAISS or Chroma as the vector store, with similarity or MMR search.
- Adjustable chunk size/overlap, top-K retrieval count, and relevance score threshold via the sidebar.
- Strict vs. hybrid answer modes (grounded-only vs. grounded-with-fallback-to-general-knowledge).
- Source citations with document name, page number, and similarity score shown alongside each answer.
- Offline/mock generation engine so the app works end to end with no API keys configured.
- Conversational follow-up question condensation using chat history.
- A built-in RAG evaluation dashboard (Faithfulness, Answer Relevance, Context Precision, Overall Score) with per-turn history, aggregate metric charts, and CSV export.
- A vector-index inspector tab showing chunk-length distribution, chunks-per-source breakdown, a dry-run similarity search tool, and a raw chunk table.

## Technology Stack

Verified from `requirements.txt` and the source files:

- **UI**: Streamlit
- **Orchestration**: LangChain (`langchain`, `langchain-community`, `langchain-text-splitters`)
- **Embeddings**: `sentence-transformers` (HuggingFace local models), `google-generativeai` (Gemini embeddings), `openai` (OpenAI embeddings), scikit-learn `TfidfVectorizer` (offline fallback, imported directly in `src/vector_store.py`)
- **Vector stores**: FAISS (`faiss-cpu`), Chroma (via `langchain_community.vectorstores`)
- **Document parsing**: `pypdf`
- **LLMs**: Google Gemini (`gemini-2.5-flash`, `gemini-1.5-flash`, `gemini-1.5-pro`) and OpenAI (`gpt-4o-mini`, `gpt-4o`, `gpt-3.5-turbo`), or an offline mock generator
- **Data & visualization**: `pandas`, `numpy`, `plotly`
- **Config**: `python-dotenv`
- **AI Agent extension**: `torch`, `transformers`, `tokenizers` (intent classifier, trained from scratch), `mlflow` + `wandb` (experiment tracking), native OpenAI function calling (`tools=` parameter) as an alternate routing path

## System Architecture

```mermaid
flowchart LR
    A[Document Upload\nPDF / TXT / MD] --> B[DocumentProcessor\nPage extraction + Recursive chunking]
    B --> C[VectorStoreManager\nEmbeddings: HF / TF-IDF / Gemini / OpenAI]
    C --> D[Vector Index\nFAISS or Chroma]
    E[User Question] --> F[Query Condensation\nusing chat history]
    F --> G[Similarity / MMR Retrieval]
    D --> G
    G --> H{Max score >=\nthreshold?}
    H -- No / strict mode --> I[Out-of-document refusal]
    H -- Yes --> J[Prompt Assembly\nStrict or Hybrid template]
    J --> K[LLM: Gemini / OpenAI /\nOffline mock extractor]
    K --> L[Answer + Citations]
    L --> M[RAGMetricsEvaluator\nFaithfulness / Relevance / Precision]
```

## Methodology

**Documents**: The repository ships a `sample_document.txt` for local testing; at runtime, any PDF/TXT/MD files the user uploads through the Streamlit UI are processed — there is no fixed benchmark dataset bundled with the project.

**Preprocessing**: PDFs are parsed page-by-page with `pypdf`, keeping page numbers in metadata; text/Markdown files are decoded as UTF-8. All documents are then split with LangChain's `RecursiveCharacterTextSplitter` (default chunk size 1000 characters, overlap 150, configurable 200–2000 / 0–500 in the UI), using a separator hierarchy of paragraph, newline, sentence, word, and character splits.

**Embedding/retrieval approach**: The chosen embedding model encodes each chunk; vectors are indexed in FAISS or Chroma. Retrieval supports plain similarity search (FAISS L2 distance converted to a normalized cosine-like similarity score) or MMR for diversity-aware retrieval. A relevance score threshold (default 0.35, cosine similarity) determines whether a query is considered "answerable" from the indexed documents.

**Generation**: Two prompt templates are defined in `config.py` — a strict template that refuses to go beyond the retrieved context, and a hybrid template that allows supplementing with general knowledge while explicitly flagging when it does so. Generation uses Gemini, OpenAI, or (if no key is set) a local extractive fallback that keyword-matches sentences from the retrieved context.

**Evaluation approach**: `RAGMetricsEvaluator` computes three heuristic, fully local metrics, each derived from keyword/token overlap rather than an external LLM judge:
- *Faithfulness*: fraction of keyword tokens in the answer that also appear in the retrieved context (automatically 1.0 if the system correctly refused due to insufficient context).
- *Answer relevance*: keyword overlap between the question and the answer, adjusted by an answer-length penalty.
- *Context precision*: average similarity score of the retrieved chunks actually used.

These three scores are combined into a weighted overall score (`0.4 * faithfulness + 0.3 * relevance + 0.3 * precision`), with a PASS/WARN status at a 0.5 cutoff.

## Installation

```bash
git clone https://github.com/nishi-kasat/document-qa-research-assistant.git
cd document-qa-research-assistant
pip install -r requirements.txt
cp .env.example .env   # optional: add GEMINI_API_KEY and/or OPENAI_API_KEY
```

Local HuggingFace embeddings and the offline generation engine work without any API keys. Gemini/OpenAI embeddings or generation require the corresponding key to be set in `.env` or entered directly in the sidebar.

## Usage

```bash
streamlit run app.py
```

1. In the sidebar, choose an LLM provider/model (or "Offline / Mock Engine"), an embedding model, a vector store (FAISS or Chroma), and retrieval parameters (chunk size/overlap, top-K, score threshold, strict/hybrid mode, similarity vs. MMR).
2. In the **Research & Chat Workspace** tab, upload PDF/TXT/MD files and click "Process & Index Documents".
3. Ask questions in the chat box; each answer shows an in-bounds/out-of-bounds badge and an expandable list of cited source snippets with page numbers and match scores.
4. Use the **Vector Index & Chunk Inspector** tab to view chunk-length and per-source distributions, run ad-hoc similarity searches, and inspect the raw chunk table.
5. Use the **RAG Quality Evaluation** tab to see aggregate and per-turn Faithfulness / Answer Relevance / Context Precision / Overall Score, and export the evaluation history as CSV.
6. The **Architecture & System Info** tab documents the pipeline directly inside the app.

## Evaluation and Results

The app computes faithfulness, answer relevance, and context precision scores live for every question, and aggregates them in-app. These are heuristic, keyword-overlap-based proxy metrics computed at runtime from whatever documents a user uploads — they are not metrics from a fixed benchmark or published evaluation run. No pre-computed benchmark results, leaderboard numbers, or published evaluation artifacts exist in this repository. **Evaluation results pending** a benchmark dataset and a systematic evaluation run (e.g., against a labeled QA set).

## Explainability Techniques

- **Source citations**: every answer is accompanied by the exact chunks used to generate it, each labeled with its source file, page number, and similarity score.
- **Out-of-document flagging**: the UI explicitly marks whether an answer is "Grounded in Document Context" or "Question Outside Document Context" based on the retrieval score threshold.
- **Transparent fallback notices**: when no API key is configured, the offline engine prepends a note to the answer stating that it is synthesizing from retrieved context rather than calling a live LLM.
- **Per-turn quality scores**: faithfulness, relevance, and context-precision scores are surfaced for every answer, not just in aggregate.

## Limitations

- The evaluation metrics (faithfulness, relevance, context precision) are simple local keyword-overlap heuristics, not an LLM-as-judge or human-validated evaluation — they should be read as rough proxies, not ground-truth quality scores.
- The offline/mock generation engine (used when no API key is set) is an extractive sentence selector, not a true generative model, and its answers can read as a bulleted excerpt rather than a synthesized response.
- No persistent storage: uploaded documents and the vector index exist only in the Streamlit session and are rebuilt from scratch on each run.
- No automated test suite or CI configuration is present in the repository.
- PDF text extraction relies on `pypdf`'s text layer; scanned/image-only PDFs without OCR will not yield usable text.
- MMR retrieval assigns descending dummy scores rather than true similarity scores, so its displayed match percentages are not directly comparable to similarity-mode scores.
- The intent classifier is trained on a synthetic, template-generated dataset (`data/intent_training_data.json`), not real user queries — its 100% validation accuracy reflects how lexically separable that synthetic set is, not real-world generalization. It has not been evaluated on adversarial or ambiguous phrasing.
- The calculator tool only handles basic arithmetic (`+ - * / **`) parsed from the message text; it cannot do word problems requiring multi-step reasoning.
- OpenAI native function calling (the alternate routing path) requires a live OpenAI API key and network access; it is not exercised by the committed smoke test.

## AI Agent Extension

On top of the RAG pipeline above, the repository also includes a small **tool-calling agent**
(`src/agent/`, Streamlit page `pages/2_AI_Agent.py`) that routes each user message to one of
several tools instead of always running the same fixed chain:

| Tool | What it does |
|---|---|
| `document_qa` | Wraps the existing `RAGChainManager` — answers from the indexed document(s) with citations. |
| `summarize` | Reuses the same RAG chain with a fixed meta-question and a wider `top_k`, non-strict mode. |
| `calculator` | Parses and safely evaluates a basic arithmetic expression (`ast`-based, no `eval`). |
| `out_of_scope` | Chit-chat / anything unrelated — returns a fixed message instead of forcing a bad answer. |

**Routing** is done one of two ways:
- **Native LLM function calling** (`src/agent/agent.py:_route_with_openai`) — when an OpenAI key is
  supplied in the agent page's sidebar, the tool schemas are passed to the Chat Completions API via
  its native `tools=` parameter and the model itself decides which function to call and with what
  arguments (real tool calling, not a simulation of it).
- **A fine-tuned intent classifier** (`src/agent/intent_router.py`) — the default, no API key
  required. This is a small DistilBERT-architecture model (`transformers.DistilBertForSequenceClassification`)
  trained **from scratch** (random initialization, no pretrained checkpoint download) by
  `scripts/train_intent_classifier.py`, together with a WordPiece tokenizer also trained from scratch
  (`tokenizers` library) on the synthetic dataset in `data/intent_training_data.json`. Training from
  scratch instead of fine-tuning a downloaded checkpoint was a deliberate choice so the whole pipeline
  — tokenizer, model, training loop — runs with zero network access or HuggingFace Hub download,
  consistent with the rest of this project's "no API key required" design. If the model hasn't been
  trained yet, `IntentRouter` falls back to a keyword heuristic so the agent still runs out of the box.

**Experiment tracking**: every training run is logged to both **MLflow** (local SQLite-backed tracking
store, `mlflow.db` — no server needed; `mlflow ui --backend-store-uri sqlite:///mlflow.db` to view) and
**Weights & Biases** (offline mode by default, logging to `./wandb/`, unless a `WANDB_API_KEY` is set
in the environment, in which case it syncs to your account).

**Actual results from the committed run** (12 epochs, 265 train / 67 validation examples, trained
with plain PyTorch — manual forward/backward/optimizer-step loop, not just `Trainer.train()` — on
CPU in 5.54 seconds, 526K parameters): **100% validation accuracy and macro-F1** across all four
intents. This is expected and not a meaningful benchmark claim — the synthetic dataset is
template-generated and the four intents are lexically quite distinct (e.g. arithmetic always contains
digits), so a tiny model separates them easily. Full per-class precision/recall/F1 and run
configuration are in `models/intent_classifier_metrics.json`. Treat this as a demonstration of a real,
working PyTorch/Transformers training + tracking pipeline, not as evidence the router will generalize
to adversarial or ambiguous real-world phrasing — the keyword-heuristic fallback exists for exactly
that reason.

### Running the agent

```bash
# optional: retrain the intent classifier (already-trained weights are committed in models/intent_classifier/)
python scripts/train_intent_classifier.py

# sanity-check the agent end to end without Streamlit
python scripts/smoke_test_agent.py

# run the full app — the agent is the "AI Agent" page in the sidebar nav
streamlit run app.py
```

## Future Scope

- Replace the heuristic evaluation metrics with an LLM-as-judge or a standard RAG evaluation framework (e.g., RAGAS) against a labeled QA benchmark.
- Add persistent storage (e.g., disk-backed Chroma or a database) so indexed documents survive across sessions.
- Add OCR support for scanned PDFs.
- Add automated tests and CI for the ingestion, retrieval, and evaluation modules.
- Support additional document formats (DOCX, HTML, CSV) and larger-scale multi-document corpora.
