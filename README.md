# RAG From Scratch

A hands-on implementation of a Retrieval-Augmented Generation (RAG) system, built step by step in Python. The project covers document ingestion, text chunking, embeddings, vector databases, retrieval strategies, and LLM-based answer generation.

## Project Goals

- Understand the complete RAG architecture.
- Build document ingestion and preprocessing pipelines.
- Compare text chunking strategies on a shared test set.
- Generate embeddings and perform semantic search.
- Implement vector-based document retrieval.
- Build a complete RAG pipeline.
- Evaluate retrieval quality and answer generation.

## Current Progress

| Component | Status |
|---|---|
| PDF Document Ingestion | Completed |
| Text Extraction and Cleaning | Completed |
| Metadata Preservation | Completed |
| Table Extraction | Extracted, not yet used in chunking |
| Chunking Strategies | Completed (4 of 5 planned strategies) |
| Embeddings | In progress |
| Vector Database | In progress |
| Retrieval Pipeline | Upcoming |
| RAG Implementation | Upcoming |
| Evaluation | Upcoming |
| Deployment | Upcoming |

## Project Structure

```text
rag-from-scratch/
├── README.md
├── requirements.txt
├── data/
│   ├── ml_guide.pdf
│   └── test_questions.json
├── src/
│   └── ingestion.py
└── notebooks/
    └── 02_chunking_experiments.ipynb
```

*The structure will expand as new components are implemented.*

## Technologies Used

- Python
- pdfplumber
- tiktoken
- NLTK
- LangChain Text Splitters
- Sentence Transformers (`all-MiniLM-L6-v2`)
- ChromaDB

## Test Data

`data/ml_guide.pdf` is a synthetic 21-page, text-based guide to machine learning, with three tables, created for these experiments. `data/test_questions.json` holds 15 questions: 13 answerable (3 of them depend on table content) and 2 that the document cannot answer.

## Experiment 1: Chunking Strategies

Four strategies were compared on the same document, embedding model and questions.

| Strategy | Settings |
|---|---|
| Fixed-size (characters) | 800 characters, 120 overlap |
| Token-based | 200 tokens (`cl100k_base`), 30 overlap |
| Recursive character | 800 characters, 120 overlap, sentence-aware separators |
| Sentence-based | 5 sentences, 1 overlap |

**Results** (13 answerable questions, top 4 chunks retrieved):

| Strategy | Correct chunk at rank 1 | Correct chunk in top 4 |
|---|---|---|
| Fixed-size | 11/13 | 12/13 |
| Token-based | 10/13 | 13/13 |
| Recursive | 10/13 | 12/13 |
| Sentence-based | 9/13 | 12/13 |

**Findings**

- All four strategies perform within one question of each other on this document, so the choice of strategy mattered less than expected.
- Cleaning the extracted text mattered more. `pdfplumber` puts a newline at every line wrap, which stopped the recursive splitter from using paragraph boundaries until the line breaks were flattened.
- Splitting page by page leaves tiny end-of-page fragments (a few words) that can rank in the top results. Stopping each page's loop once the window reaches the end of the text removes them.
- The one consistently weak question was "What is data leakage?". Dense embeddings matched it to text about models that "leak" details, not to the definition. This is a vocabulary mismatch that chunking cannot fix, and it motivates hybrid search (BM25 + dense).
- Questions about table content worked, because `pdfplumber` flattens table rows into readable text. Whether an LLM reads the flattened columns correctly is not yet tested.

**Not done**

- Semantic chunking: splits where the embedding similarity between adjacent sentences drops. Not implemented, because recursive chunking was sufficient for this document.
- A full grid over chunk size and overlap.

**Limitations**

- Only 13 test questions, so a one-question difference is not significant.
- Images and scanned pages are not handled (planned for a later practical).

## Setup and Installation

Clone the repository:

```bash
git clone https://github.com/vartikaX-ai/rag_from_scratch.git
cd rag_from_scratch
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Learning Approach

This project is developed incrementally through practical implementations and experiments. Each component is built, tested and evaluated before moving to the next stage.

## Future Enhancements

- Multiple document formats and scanned-PDF handling (OCR).
- Hybrid search and reranking.
- Query transformation and conversational RAG.
- Retrieval and answer evaluation (hit rate, MRR, faithfulness).
- Rebuild in a framework (LangChain or LlamaIndex).
- API development (FastAPI) and Docker deployment.

---

**Status:** In Progress 🚧
