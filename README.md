# RAG Chunking Evaluation and Generative BI over Hospital EHR Data

**Coursework from the UChicago MS in Applied Data Science Research Capstone (ADSP 34002): an end-to-end RAG pipeline over 75 arXiv papers, evaluated with Hit Rate@k and RAGAS, and a synthetic hospital EHR database built for Generative BI (natural-language-to-SQL) experiments.**

---

## Table of Contents
1. [Overview](#overview)
2. [Repository Structure](#repository-structure)
3. [Project 1: RAG over arXiv Papers](#project-1-rag-over-arxiv-papers)
4. [Project 2: GenBI Hospital EHR Database](#project-2-genbi-hospital-ehr-database)
5. [Setup](#setup)
6. [Tech Stack](#tech-stack)
7. [Limitations and Future Work](#limitations-and-future-work)
8. [Acknowledgements](#acknowledgements)

---

## Overview

| # | Project | What it does | Main artefact |
|---|---|---|---|
| 1 | **RAG Retrieval and Evaluation** | Parses 75 arXiv PDFs, compares recursive vs. sentence-window chunking, indexes both in ChromaDB, measures Hit Rate@3 on 496 labelled queries, and sets up RAGAS, cross-encoder re-ranking and BM25 + dense hybrid retrieval | [`01_rag_retrieval_evaluation/notebooks/rag_pipeline_evaluation.ipynb`](01_rag_retrieval_evaluation/notebooks/rag_pipeline_evaluation.ipynb) |
| 2 | **GenBI Hospital EHR** | Generates a fully synthetic 6-table hospital SQLite database (no PHI) plus a 15-dataset metadata catalog, as the data layer for natural-language-to-SQL and catalog-discovery exercises | [`02_genbi_hospital_ehr/hospital_ehr.py`](02_genbi_hospital_ehr/hospital_ehr.py) |

Both projects share one theme: **grounding LLM answers in retrievable data**, first unstructured documents (RAG), then structured clinical tables (GenBI).

## Repository Structure

```
rag-chunking-evaluation-and-genbi/
├── 01_rag_retrieval_evaluation/
│   ├── notebooks/
│   │   └── rag_pipeline_evaluation.ipynb   # Parsing -> chunking -> ChromaDB -> Hit Rate@k -> RAGAS -> re-ranking / hybrid
│   └── data/
│       ├── queries.json                    # 496 evaluation questions (type + modality labels)
│       ├── qrels.json                      # query -> relevant arXiv doc + section
│       ├── answers.json                    # reference answers
│       └── pdf_manifest.txt                # the 75 arXiv PDFs and their download URLs
├── 02_genbi_hospital_ehr/
│   ├── hospital_ehr.py                     # Synthetic EHR generator (SQLite + CSV export)
│   └── data/
│       ├── hospital.db                     # Generated SQLite database (200 KB)
│       ├── hospital_catalog.json           # Metadata catalog of 15 hospital datasets
│       └── csv/                            # One CSV per table
│           ├── admissions.csv  diagnoses.csv  lab_results.csv
│           └── medications.csv patients.csv   physicians.csv
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Project 1: RAG over arXiv Papers

### Goal
Build and evaluate the retrieval half of a RAG system over a corpus of recent ML research papers, and quantify how the chunking strategy affects retrieval quality.

### Pipeline

```mermaid
flowchart LR
    A[75 arXiv PDFs] --> B[Parsing<br/>pdfplumber, PyMuPDF fallback]
    B --> C[Enrichment<br/>title / authors / abstract<br/>tables to Markdown<br/>figure captions]
    C --> D1[Recursive chunking<br/>512 tokens, 64 overlap]
    C --> D2[Sentence-window chunking<br/>1 sentence either side]
    D1 --> E[(ChromaDB<br/>all-MiniLM-L6-v2, cosine)]
    D2 --> E
    Q[496 queries + qrels] --> F[Retrieval evaluation<br/>Hit Rate@k]
    E --> F
    E --> G[Answer generation<br/>gpt-4o-mini]
    G --> H[RAGAS<br/>faithfulness, answer relevancy,<br/>context precision / recall]
    E --> I[Bonus: cross-encoder re-ranking<br/>and BM25 + dense RRF hybrid]
```

### Steps in the notebook
1. **PDF parsing and preprocessing**: `pdfplumber` text extraction with automatic PyMuPDF fallback when a page yields too little text; `tiktoken` (`cl100k_base`) token counts.
2. **Metadata, tables and figures**: titles/authors from PDF metadata with a first-line heuristic, regex abstract extraction, tables converted to Markdown, and figure captions extracted by regex (justified in the notebook as a cheap, hallucination-free alternative to multimodal captioning).
3. **Chunking**: `RecursiveCharacterTextSplitter` with a token-based length function vs. NLTK sentence-window chunks.
4. **Embedding and indexing**: `sentence-transformers/all-MiniLM-L6-v2` (normalised) into two persistent ChromaDB collections (`chunks_recursive`, `chunks_sentence_window`) with cosine HNSW, batched idempotent upserts.
5. **Retrieval evaluation**: Hit Rate@3 against `qrels.json` for both collections.
6. **Generation evaluation (RAGAS)**: answers generated with `gpt-4o-mini` from top-k contexts, scored on Faithfulness, Answer Relevancy, Context Precision and Context Recall across four configurations (recursive / sentence-window x k = 3 / 5), plus a text-only vs. multimodal-query breakdown and error analysis.
7. **Bonus retrieval upgrades**: cross-encoder re-ranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`, retrieve 20 -> keep 3) and BM25 + dense hybrid retrieval fused with Reciprocal Rank Fusion.

### Data

| File | Size | Contents |
|---|---|---|
| `data/queries.json` | 96 KB | 496 questions keyed by UUID: `query`, `type` (abstractive 258 / extractive 238), `source` modality (text 329, text-image 115, text-table 28, text-table-image 24) |
| `data/qrels.json` | 49 KB | UUID -> `{doc_id, section_id}` relevance judgement (50 distinct papers referenced) |
| `data/answers.json` | 91 KB | UUID -> reference answer |
| `data/pdf_manifest.txt` | 4 KB | File names and arXiv URLs of the 75 corpus papers |

**Not committed (heavy or third-party):** the 75 arXiv PDFs (~330 MB), the persisted ChromaDB store (~270 MB, 4,437 + 43,389 vectors) and intermediate chunk JSON files. To reproduce, download the PDFs listed in `pdf_manifest.txt` into `01_rag_retrieval_evaluation/data/pdfs/` and run the notebook; it rebuilds the ChromaDB store in `01_rag_retrieval_evaluation/chroma_db/`.

### Results (from the executed notebook)

**Corpus statistics**

| Metric | Value |
|---|---|
| Documents parsed | 75 |
| Total tokens | 1,686,128 |
| Mean / median document length | 22,482 / 19,794 tokens |
| Tables extracted | 1,103 |
| Figure captions extracted | 1,019 |

**Chunking strategies**

| Strategy | Chunks | Mean tokens | Median tokens | Mean chunks/doc |
|---|---|---|---|---|
| Recursive (512 / 64) | 4,437 | 410.1 | 482.0 | 59.2 |
| Sentence window (3 sentences) | 43,389 | 114.8 | 84.0 | 578.5 |

**Retrieval quality (496 queries)**

| Collection | Hit Rate@3 |
|---|---|
| Recursive chunking | **0.9335** (463 / 496) |
| Sentence-window chunking | **0.9516** (472 / 496) |

Sentence-window chunking retrieved a relevant paper in the top 3 for nine more queries, at the cost of roughly 10x more vectors to store and search.

> The RAGAS evaluation, re-ranking and hybrid-retrieval cells are fully implemented, but their results are not saved in the committed notebook (the RAGAS run was interrupted by an embeddings API incompatibility in the installed `ragas` version). No RAGAS scores are reported here for that reason.

### How to run
```bash
cd 01_rag_retrieval_evaluation/notebooks
jupyter notebook rag_pipeline_evaluation.ipynb
```
The notebook was developed on Google Colab; all paths are now relative (`../data`, `../chroma_db`). Indexing the sentence-window collection on CPU took about an hour in the original run.

---

## Project 2: GenBI Hospital EHR Database

### Goal
Provide a realistic but fully synthetic clinical database and metadata catalog for **Generative BI** exercises: translating clinician questions (for example *"which patients on metformin had an HbA1c above 8 in the last 6 months?"*) into SQL, and discovering the right dataset from a catalog before querying it.

### GenBI workflow (this repository implements the data layer; the NL-to-SQL step is the exercise it supports)

```mermaid
flowchart LR
    G[hospital_ehr.py<br/>seeded random generator] --> DB[(hospital.db<br/>SQLite, 6 tables)]
    DB --> CSV[data/csv/*.csv]
    CAT[hospital_catalog.json<br/>15 dataset descriptions] --> R[Catalog discovery:<br/>which dataset answers the question?]
    U[Clinical question<br/>in natural language] --> R
    R --> S[LLM generates SQL<br/>from schema + catalog context]
    DB --> S
    S --> A[Executed result<br/>+ natural-language answer]
```

### Database schema (`data/hospital.db`)

| Table | Rows | Key columns |
|---|---|---|
| `physicians` | 30 | physician_id, name, specialty, department, npi |
| `patients` | 200 | patient_id, age, gender, insurance_type, primary_care_physician_id, zip_code, created_at |
| `admissions` | 500 | admission_id, patient_id, admission_date, discharge_date (NULL = still admitted), ward, admission_type, attending_physician_id, drg_code |
| `diagnoses` | 600 | diagnosis_id, patient_id, admission_id (NULL = outpatient), icd10_code, description, primary_flag, diagnosed_date |
| `medications` | 700 | medication_id, patient_id, drug_name, dosage, frequency, start_date, end_date (NULL = active), prescribing_physician_id |
| `lab_results` | 900 | lab_id, patient_id, test_name, result_value, unit, reference_range, abnormal_flag, test_date |

Foreign keys link every clinical table to `patients` and `physicians`. Reference data covers 18 ICD-10 codes, 20 drugs with dosing schedules, 12 lab tests with realistic value and reference ranges (abnormal flags computed from them), 5 wards and 10 DRG codes.

### Metadata catalog (`data/hospital_catalog.json`)
15 dataset entries (`DS001`-`DS015`): the 6 tables above plus 9 catalog-only datasets (radiology reports, ER triage, pharmacy dispensing, billing claims, surgical procedures, infection control, clinical trials, SDOH screening, staff scheduling). Each entry has a description, field-level schema summary, update frequency, data owner, primary use cases, known limitations, related datasets, sensitivity level and date range, which makes it suitable for testing whether a model can pick the right source before writing SQL.

### Regenerating the data
```bash
cd 02_genbi_hospital_ehr
python hospital_ehr.py
```
This rebuilds `data/hospital.db` and re-exports `data/csv/*.csv`. The generator is seeded (`random.seed(42)`), but date ranges are anchored to `date.today()`, so dates shift depending on when it is run. All data is synthetic; there is no PHI.

### Changes made for this repository
- Output paths are now relative to the script (`data/hospital.db`, `data/csv/`) instead of a hard-coded local Windows path.
- The post-build sanity check now reports real row counts with `SELECT COUNT(*)`.

---

## Setup

```bash
git clone https://github.com/DhanushRamachandran/rag-chunking-evaluation-and-genbi.git
cd rag-chunking-evaluation-and-genbi

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env    # add OPENAI_API_KEY (needed only for the RAGAS / generation cells of Project 1)
```

## Tech Stack

| Area | Tools |
|---|---|
| Document parsing | pdfplumber, PyMuPDF, pypdf, regex |
| Chunking and tokens | LangChain text splitters, NLTK, tiktoken |
| Embeddings and vector store | sentence-transformers (all-MiniLM-L6-v2), ChromaDB |
| Retrieval upgrades | Cross-encoder (ms-marco-MiniLM-L-6-v2), rank-bm25, Reciprocal Rank Fusion |
| Evaluation | Hit Rate@k, RAGAS, OpenAI gpt-4o-mini |
| Structured data | SQLite, pandas |
| Environment | Python, Jupyter, Google Colab |

## Limitations and Future Work

- **Hit Rate is document-level**: a hit means the right paper was retrieved, not necessarily the right section; `qrels.json` includes `section_id`, so section-level metrics are a natural next step.
- **RAGAS results pending**: the evaluation code needs the embeddings wrapper updated for the current `ragas` API before scores can be reported.
- **Sentence-window cost**: about 10x more vectors than recursive chunking; a parent-document or small-to-big retriever could keep the precision gain with a smaller index.
- **GenBI pipeline**: this repository holds the data layer; the next step is a schema-aware NL-to-SQL agent evaluated on execution accuracy and safe abstention for unanswerable questions.

## Acknowledgements

Completed for the **Research Capstone (ADSP 34002)** in the University of Chicago **MS in Applied Data Science** program. The query set, relevance judgements and the hospital EHR generator and catalog were provided as course materials; the arXiv papers belong to their authors.

**Author:** Dhanush Ramachandran ([@DhanushRamachandran](https://github.com/DhanushRamachandran))
