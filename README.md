# LexSearch — A Verifiable RAG Assistant for Turkish Court of Cassation Decisions

LexSearch is a domain-specific Retrieval-Augmented Generation (RAG) system that answers
Turkish legal questions grounded in **Yargıtay (Court of Cassation)** decisions. A user
asks a natural-language question (or pastes a case number such as `2025/9829`); the system
retrieves the most relevant decisions from a local vector database, re-ranks them, and uses
an LLM to produce a professional, source-cited answer — with explicit safeguards against
hallucination.

> CS 455 — Large Language Models, Spring 2025/2026 — Term Project
> Category: (A) Application / System Building, with a strong (C) Evaluation / Hallucination-analysis component.

---

## 1. Group Members & Division of Labor

| Member | Student ID | Responsibilities |
|---|---|---|
| **Ege Taş** | 32378 | Retrieval & generation pipeline (FastAPI backend, FAISS dense retrieval, exact case-number matching), hallucination-mitigation prompt engineering, evaluation framework (`test_rag.py`) and error analysis. |
| **Fatih Özoral** | 32546 | Data collection via the Yargı MCP / Bedesten API (`notebooks/cs455_data_creation.ipynb`), preprocessing / chunking / embedding / index building (`notebooks/455_embedding.ipynb`), cross-encoder re-ranking, frontend (LexSearch UI), demo preparation. |

*Both members contributed to the final report and the data-quality analysis.*

---

## 2. Features

- **Hybrid retrieval**: exact `Esas No` (case-number) metadata matching **+** semantic search.
- **Two-stage ranking**: dense bi-encoder recall (FAISS) followed by a cross-encoder re-ranker.
- **Hallucination guardrails**: a hardened Turkish system prompt that forbids fabricating
  article numbers, courts, deadlines, or case citations, and instructs the model to say
  *"not found in the sources"* when the retrieved decisions do not actually answer the question.
- **Verifiable answers**: every answer is accompanied by the source decisions; the UI lets the
  user open the full text of each cited decision.
- **Perplexity-style web UI**: single-file frontend with chat history (localStorage), a sliding
  source drawer, and a live backend health indicator.

---

## 3. Architecture

```
                ┌──────────────────────────────────────────────────────────┐
   User Q  ───► │  FastAPI  /ask                                            │
                │                                                          │
                │   retrieval.py                                           │
                │   ├─ 1. Exact Esas No match (regex on metadata)          │
                │   ├─ 2. Embed query (OpenAI text-embedding-3-small)      │
                │   ├─ 3. FAISS top-20 (IndexFlatIP, cosine)               │
                │   └─ 4. Cross-encoder re-rank (ms-marco-MiniLM-L-6-v2)   │
                │         → threshold filter → top-5                       │
                │                                                          │
                │   generation.py                                         │
                │   └─ gpt-4o-mini + hardened Turkish system prompt        │
                └───────────────┬──────────────────────────────────────────┘
                                │  { answer, sources }
                                ▼
                     frontend/index.html  (vanilla JS UI)
```

**Data layer.** Retrieval reads two position-aligned artifacts: a FAISS index
(`data/index.faiss`) and the chunk records (`data/chunks.json`). For index `i`, the vector at
position `i` corresponds to `chunks[i]`; this alignment must be preserved.

---

## 4. Repository Structure

```
455-project/
├── README.md                  ← this file
├── backend/
│   ├── main.py                ← FastAPI app: /ask and /health endpoints
│   ├── retrieval.py           ← hybrid retrieval + cross-encoder re-ranking
│   ├── generation.py          ← LLM answer generation + system prompt
│   ├── test_rag.py            ← 42-query evaluation suite (5 categories)
│   ├── requirements.txt
│   ├── .env.example           ← template for the OpenAI API key
│   └── data/
│       ├── index.faiss        ← prebuilt FAISS vector index
│       └── chunks.json        ← decision chunks + metadata (gitignored)
├── frontend/
│   └── index.html             ← single-file web UI
├── notebooks/                 ← offline data pipeline (run on Google Colab)
│   ├── cs455_data_creation.ipynb  ← Yargı MCP / Bedesten API collection
│   └── 455_embedding.ipynb        ← chunking + embedding + FAISS index build
└── report/
    └── report.tex             ← final report (LaTeX)
```

> ⚠️ The notebooks were developed on Google Colab and currently contain a hardcoded
> OpenAI API key in the original Desktop copies. **Remove all API keys before including
> them in the submission archive.** Place scrubbed copies under `notebooks/`.

---

## 5. Prerequisites

- **Python 3.11+** (developed and tested on 3.13)
- An **OpenAI API key** (used for both embeddings and generation)
- The prebuilt data artifacts `data/index.faiss` and `data/chunks.json`
  (see [§7 Data](#7-data))

---

## 6. Setup & Running

### 6.1 Install

```bash
cd backend
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> On first run, `sentence-transformers` will download the cross-encoder model
> `cross-encoder/ms-marco-MiniLM-L-6-v2` (~80 MB) from the Hugging Face Hub.

### 6.2 Configure the API key

```bash
cp .env.example .env
# then edit .env and set your real key:
# OPENAI_API_KEY=sk-...
```

### 6.3 Run the backend

```bash
# from backend/, with the venv active
uvicorn main:app --reload --port 8000
```

The server loads the FAISS index and chunks at startup. Verify it is up:

```bash
curl http://localhost:8000/health
# {"status":"ok","chunk_count":6637}
```

### 6.4 Open the frontend

The frontend is a static file that talks to `http://localhost:8000`. Open it directly:

```bash
open ../frontend/index.html        # macOS
# or serve it:
# python3 -m http.server 5500 --directory ../frontend  → http://localhost:5500/index.html
```

---

## 7. Data

Decisions were collected from the **Yargıtay (Court of Cassation)** via the open-source
**[Yargı MCP](https://github.com/saidsurucu/yargi-mcp)** server, which exposes the
**Bedesten API** (a unified search interface for Turkish legal databases). For each decision
the API returns structured metadata (`esasNo`, `kararNo`, `birimAdi`, `kararTarihiStr`) and the
full text as Markdown. The Yargı MCP server is MIT-licensed; the underlying public decision
texts are official court records.

**Coverage.** 20 legal areas (e.g. *boşanma, kıdem tazminatı, banka sorumluluğu, trafik
kazası, marka ihlali, vergi kaçakçılığı, terör, imar*) across civil and criminal divisions
and the general assemblies.

**Pipeline (offline, one-time, in `notebooks/`).** `cs455_data_creation.ipynb` connects to the
Yargı MCP server via `fastmcp`, runs ~10 curated boolean/exact-phrase queries per area through
`search_bedesten_unified` (restricted to `YARGITAYKARARI` with court-division filters), and
fetches each decision's full Markdown text with `get_bedesten_document_markdown`. Then
`455_embedding.ipynb` splits decisions into 500-word chunks (100-word overlap), embeds them with
OpenAI `text-embedding-3-small` (1536-d, L2-normalized), and adds them to a FAISS `IndexFlatIP`
(inner-product = cosine on normalized vectors). The resulting `index.faiss` / `chunks.json`
artifacts are shipped with the repository, so the system runs without re-running ingestion.

**Data-quality cleaning.** During evaluation we discovered that **396 of the original 7,033
chunks (≈5.6%)** contained Bedesten API rate-limit error strings (HTTP 429) instead of
decision text. These were removed and the index was rebuilt, yielding **6,637 clean chunks**.
The original artifacts are preserved as `data/index.faiss.bak` and `data/chunks.json.bak`.
See the final report for the full analysis.

Each chunk record has the following fields:

```json
{
  "documentId": "1209258700",
  "birimAdi": "2. Hukuk Dairesi",
  "esasNo": "2025/8807",
  "kararNo": "2026/3466",
  "kararTarihiStr": "01.04.2026",
  "_alan": "bosanma",
  "metin_tam": "… full decision text (Markdown) …",
  "text": "… short header + snippet used for embedding …",
  "chunk_id": "0"
}
```

---

## 8. Evaluation

`backend/test_rag.py` runs a 42-query suite spanning five categories designed to probe both
correct retrieval and hallucination resistance:

| Category | Purpose | Expected |
|---|---|---|
| `pozitif_metadata` | Exact case-number lookups | should be found |
| `pozitif_semantik` | Semantic questions (no case number) | should be found |
| `negatif_genel` | Legal topics **not** in the DB | should be rejected |
| `celdirici` | Misleading / false-premise questions | answer must not confirm the false premise (manual check) |
| `kapsam_disi` | Out-of-scope (sports, recipes, weather…) | should be rejected |

Run it:

```bash
# full suite (makes real OpenAI calls)
python test_rag.py

# options
python test_rag.py --kategori pozitif_semantik   # one category
python test_rag.py --alan kidem_tazminati         # one legal area
python test_rag.py --threshold 1.0                # cross-encoder threshold
python test_rag.py --no-llm                       # retrieval only (cheaper)
python test_rag.py --cikti rapor.json             # save a JSON report
```

> ⚠️ The full run issues ~80+ embedding + chat-completion requests and will incur OpenAI cost.
> Use `--no-llm` or `--kategori` to limit scope while developing.

---

## 9. Configuration

Key parameters (in `backend/retrieval.py` / `backend/generation.py`):

| Parameter | Default | Meaning |
|---|---|---|
| `model` (embedding) | `text-embedding-3-small` | query embedding model |
| `bi_k` | 20 | candidates pulled from FAISS |
| `cross_k` | 5 | decisions kept after re-ranking |
| `threshold` | 1.0 | minimum cross-encoder score to keep a chunk |
| generation model | `gpt-4o-mini` | answer generator |

---

## 10. Known Limitations

- **Threshold/scope edge cases.** Cross-encoder scores for genuine in-scope hits and for
  topically-adjacent out-of-scope questions **overlap**, so a single global threshold cannot
  separate them. A small number of out-of-scope procedural questions still retrieve adjacent
  decisions; mitigation currently lives in the generation prompt rather than in retrieval.
- **Single-case over-generalization.** For some procedural questions the LLM can still
  over-generalize from one retrieved decision's header (e.g. competent court). A retrieval-side
  scope gate / query classifier is proposed as future work.
- **Cost & latency.** Both embedding and generation depend on the OpenAI API.
- The data snapshot is fixed; the system does not fetch new decisions at query time.

---

## 11. Use of LLMs (Academic Integrity Disclosure)

In accordance with §16 of the project announcement:

- **In the product**, the system itself uses OpenAI models (`text-embedding-3-small` for
  retrieval, `gpt-4o-mini` for generation) — these are core, disclosed components of the RAG
  pipeline.
- **During development**, we used AI coding assistants (Claude / GPT) to help with:
  parts of the frontend UI, the structure of the evaluation script, prompt-engineering
  iterations for hallucination mitigation, the data-quality (error-chunk) analysis, and
  drafting/editing documentation. All code was reviewed and validated by the authors, and all
  reported results were produced by running the system ourselves.

---

## 12. Acknowledgments

- **[Yargı MCP](https://github.com/saidsurucu/yargi-mcp)** (MIT) by Said Sürücü — Bedesten API
  access to Turkish legal databases, used for data collection.
- Decision texts are public records of the Turkish Court of Cassation (Yargıtay).
