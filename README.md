# Domain-Specific Q&A Using RAG (Retrieval-Augmented Generation)

## Description

This project implements a complete **Retrieval-Augmented Generation (RAG)** pipeline for answering technical questions in the **AI/Machine Learning** domain. Instead of relying solely on a language model's parametric memory (which can hallucinate or return outdated information), the system first retrieves relevant passages from a curated knowledge base of academic PDFs, then feeds them as context to a generative model — producing accurate, source-grounded answers. The pipeline is evaluated against a baseline (no-retrieval) approach using both lexical (ROUGE-L) and semantic (Cosine Similarity) metrics across 10 benchmark questions.

---

## Features

- **End-to-end RAG pipeline** — from raw PDF ingestion to context-grounded answer generation
- **Academic knowledge base** — 6 AI/ML reference PDFs covering Transformers, CNNs, backpropagation, and NLP
- **Token-aware text chunking** — overlapping chunks with noise filtering for high-quality retrieval
- **FAISS vector search** — fast, exact cosine similarity retrieval over 384-dimensional embeddings
- **Two RAG versions** — v1 (chunk-level context) and v2 (sentence-focused context for reduced noise)
- **Baseline comparison** — parametric-only generation to quantify RAG's added value
- **Dual evaluation metrics** — ROUGE-L (lexical overlap) and Cosine Similarity (semantic alignment)
- **Retrieval quality analysis** — keyword coverage, average similarity, and source diversity metrics
- **Visualization** — 2×2 evaluation charts comparing RAG vs. Baseline performance

---

## Tech Stack

| Component | Tool / Model |
|-----------|-------------|
| Language | Python 3 |
| Runtime | Google Colab (Free Tier, T4 GPU) |
| PDF Parsing | PyPDF2 |
| Embeddings | `all-MiniLM-L6-v2` (SentenceTransformers, 384-dim) |
| Vector Store | FAISS (`IndexFlatIP` — cosine similarity) |
| Generator | `google/flan-t5-large` (~780M params) |
| Evaluation | `rouge-score`, `scikit-learn` (cosine similarity) |
| Visualization | Matplotlib, Seaborn |
| Data Handling | NumPy, Pandas |

---

## Project Architecture

```
┌─────────────┐    ┌──────────────┐    ┌────────────┐    ┌────────────────┐
│  6 AI/ML    │───▶│ Text Extract │───▶│  Chunking  │───▶│  Embedding     │
│  PDFs       │    │ + Cleaning   │    │ (220 tok,  │    │ (MiniLM-L6-v2) │
└─────────────┘    └──────────────┘    │ 40 overlap)│    │  384-dim       │
                                       └────────────┘    └───────┬────────┘
                                                                 │
                                                                 ▼
┌─────────────┐    ┌──────────────┐    ┌────────────┐    ┌────────────────┐
│  Generated  │◀───│  FLAN-T5     │◀───│  Prompt    │◀───│  FAISS Index   │
│  Answer     │    │  -large      │    │  Building  │    │  (Cosine Sim)  │
└─────────────┘    └──────────────┘    └────────────┘    └────────────────┘
                                            ▲
                                            │
                                       ┌────────────┐
                                       │  User      │
                                       │  Query     │
                                       └────────────┘
```

**Pipeline stages:** PDFs → Extract Text → Clean → Chunk (with noise filter) → Embed → FAISS Index → Query Embedding → Retrieve top-k → Build prompt → FLAN-T5 generates answer

---

## Repository Structure

```
├── RAG.ipynb          # Main notebook — full pipeline (ingestion → generation → evaluation)
├── data/              # PDF knowledge base (6 AI/ML academic documents)
│   ├── attention_is_all_you_need.pdf
│   ├── cnn_transformers_intro.pdf
│   ├── cs224n_merged_notes.pdf
│   ├── cs224n_transformers_2024.pdf
│   ├── cs231n_full_notes.pdf
│   └── neural_networks_backprop.pdf
├── README.md
└── .gitignore
```

| File / Folder | Purpose |
|--------------|---------|
| `RAG.ipynb` | Complete project notebook: data ingestion, text processing, embedding generation, FAISS indexing, RAG v1 & v2 pipelines, baseline comparison, evaluation metrics, and visualization |
| `data/` | Source PDFs forming the retrieval knowledge base (Transformer papers, Stanford CS224N/CS231N notes, neural network references) |

---

## Installation & Setup

### Prerequisites
- Google account (for Colab) or local Python 3.8+ environment with GPU recommended

### Using Google Colab (Recommended)
1. Upload `RAG.ipynb` to Google Colab
2. Place the 6 PDF files in your Google Drive at `MyDrive/rag_project/data/`
3. Run all cells sequentially — dependencies are installed in Step 4

### Local Setup
```bash
git clone https://github.com/Vignan2659/RAG-QA-System.git
cd RAG-QA-System
pip install PyPDF2 sentence-transformers faiss-cpu transformers rouge-score torch pandas matplotlib seaborn scikit-learn
```
> **Note:** Update the `PROJECT_PATH` and `DATA_PATH` variables in the notebook to point to your local data directory.

---

## How to Run

1. **Mount Drive / Set paths** — Cells 1–3 configure data access
2. **Install dependencies** — Cell 4 installs all required packages
3. **Run the pipeline** — Execute cells sequentially through the notebook:
   - Cells 5–8: PDF ingestion and text cleaning
   - Cells 9–10: Chunking and embedding generation
   - Cells 11–12: FAISS index creation
   - Cells 13–15: RAG pipeline definition (v1 and v2)
   - Cell 16: Baseline model definition
   - Cell 17: Smoke test with 3 demo questions
   - Cells 18–27: Full evaluation on 10 benchmark questions with visualization

---

## Sample Output

The evaluation produces:
- A **comparison table** of ROUGE-L and Cosine Similarity scores per question for RAG vs. Baseline
- A **2×2 visualization grid**: per-question bar charts, average metrics comparison, and a win-rate pie chart
- A **final report** summarizing average scores, improvement percentages, win rates, retrieval statistics, and model configuration

> Actual metric values depend on the specific PDFs and runtime environment. The notebook is designed to print all results inline.

---

## Contributors

| Contributor | Role |
|------------|------|
| Contributor 1 | Project development and implementation |
| Contributor 2 | Project development and implementation |

---

## License

This project is developed for academic purposes as part of an Applied NLP course (February 2026).
