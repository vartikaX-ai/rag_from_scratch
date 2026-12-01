# RAG From Scratch

A hands-on implementation of a Retrieval-Augmented Generation (RAG) system, built step by step using Python. This project explores document ingestion, text chunking, embeddings, vector databases, retrieval strategies, and LLM-based answer generation.

## Project Goals

- Understand the complete RAG architecture.
- Build document ingestion and preprocessing pipelines.
- Experiment with different text chunking strategies.
- Generate embeddings and perform semantic search.
- Implement vector-based document retrieval.
- Build a complete RAG pipeline.
- Evaluate retrieval quality and answer generation.

## Current Progress

| Component | Status |
|---|---|
| PDF Document Ingestion | Completed |
| Text Extraction | Completed |
| Table Extraction | Completed |
| Metadata Preservation | Completed |
| Chunking Strategies | Upcoming |
| Embeddings | Upcoming |
| Vector Database | Upcoming |
| Retrieval Pipeline | Upcoming |
| RAG Implementation | Upcoming |
| Evaluation | Upcoming |
| Deployment | Upcoming |

## Project Structure

```text
rag-from-scratch/
│
├── README.md
├── requirements.txt
│
├── data/
│   └── ml_guide.pdf
│
└── src/
    └── ingestion.py
```

*The project structure will expand as new components are implemented.*

## Technologies Used

- Python
- pdfplumber

## Current Implementation

### 1. PDF Document Ingestion

Implemented a PDF ingestion module using `pdfplumber`.

Features:
- PDF file validation.
- Page-by-page text extraction.
- Table extraction.
- Metadata preservation, including source filename, page number, and total pages.
- Structured document output for downstream RAG processing.

## Setup and Installation

Clone the repository:

```bash
git clone https://github.com/vartikaX-ai/rag_from_scratch.git
cd rag-from-scratch
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Learning Approach

This project is developed incrementally through practical implementations and experiments. Each component is built, tested, and evaluated before moving to the next stage.

## Future Enhancements

- Multiple document formats.
- Advanced chunking techniques.
- Semantic embeddings.
- ChromaDB integration.
- Hybrid search and reranking.
- Query transformation.
- Conversational RAG.
- RAG evaluation.
- API development and Docker deployment.

---

**Status:** In Progress 🚧
