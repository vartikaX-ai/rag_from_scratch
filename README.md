# RAG From Scratch

A hands-on implementation of a Retrieval-Augmented Generation (RAG) system, built step by step in Python. The project covers document ingestion, text chunking, embeddings, vector databases, retrieval strategies, and LLM-based answer generation.

## Project Goals

- Understand the complete RAG architecture.
- Build document ingestion and preprocessing pipelines.
- Compare text chunking strategies on a shared test set.
- Extract content from messy PDFs (tables, scanned pages, images).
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
| Table Extraction | Completed (raw output, cleaning not yet done) |
| OCR for Scanned Pages | Completed (basic) |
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
│   ├── test_questions.json
│   └── messy_reports.pdf
├── src/
│   └── ingestion.py
└── notebooks/
    ├── 02_chunking_experiments.ipynb
    └── messy_pdf_processing.ipynb
```

*The structure will expand as new components are implemented.*

## Technologies Used

- Python
- pdfplumber
- pdf2image, Pillow
- pytesseract (Tesseract OCR)
- tiktoken
- NLTK
- LangChain Text Splitters
- Sentence Transformers (`all-MiniLM-L6-v2`)
- ChromaDB

## Test Data

- `data/ml_guide.pdf`: a synthetic 21-page, text-based guide to machine learning, with three tables, created for the chunking experiment.
- `data/test_questions.json`: 15 questions for the chunking experiment. 13 are answerable (3 of them depend on table content) and 2 cannot be answered from the document.
- `data/messy_reports.pdf`: a synthetic 6-page logistics report containing normal text, a table that spans two pages, scanned image-only pages, and a screenshot, created for the extraction experiment.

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
- Images and scanned pages were not handled in this experiment (see Experiment 2).

## Experiment 2: Messy PDF Extraction (text, tables, images)

Goal: extract content from a PDF that mixes normal text, a multi-page table, scanned pages and a screenshot, before any chunking or embedding.

**Methods**

| Content | Tool |
|---|---|
| Text | `pdfplumber` (`extract_text`) |
| Tables | `pdfplumber` (`extract_tables`) |
| Scanned pages and image text | `pdf2image` + `pytesseract` (OCR), with grayscale and contrast enhancement |

**Results**

| Page | Content | Outcome |
|---|---|---|
| 1 | Normal text | Extracted fully. |
| 2-3 | Table spanning two pages with a merged header | All rows extracted, with correct values (e.g. Pune Hub Q3 = 312, Rotterdam DC on-time rate = 97.8). |
| 4 | Scanned incident summary (image only) | `pdfplumber` returned only the heading. OCR recovered the full text. |
| 5 | Scanned audit form (image only) | OCR recovered the field values (supplier, score, condition), with some noise from the form boxes. |
| 5-6 | Screenshot of a monitoring panel | OCR recovered the values (e.g. alert threshold 85%), but the white-on-blue title was truncated. |

**What I learned**

- Text extraction only works on real text. Scanned pages return almost nothing, so OCR is a separate step.
- Merged table headers are split across several rows with `None` cells, and a header that repeats after a page break ends up in the middle of the data. Tables need cleaning before they are usable.
- OCR quality depends on preprocessing and image settings, and results vary between pages.

**Known limitations**

- OCR pages are hard-coded (pages 4 to 6) instead of detected automatically.
- OCR on a mixed page re-reads text that was already extracted, so content can be duplicated.
- Resizing to a fixed square distorts the page's aspect ratio.
- Form OCR reads the values but loses the pairing between each label and its value.
- Raw table output contains empty rows and is not converted to markdown.
- Charts are not handled. OCR reads only fragments, so a vision model would be needed.
- Extraction was checked against known facts from the document. Retrieval was not tested.

## Setup and Installation

Clone the repository:

```bash
git clone https://github.com/vartikaX-ai/rag_from_scratch.git
cd rag_from_scratch
```

Install system packages for OCR (Linux):

```bash
sudo apt-get install -y poppler-utils tesseract-ocr
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Learning Approach

This project is developed incrementally through practical implementations and experiments. Each component is built, tested and evaluated before moving to the next stage.

## Future Enhancements

- Automatic detection of scanned pages, table cleaning and markdown conversion.
- Chart and diagram handling with a vision model.
- Hybrid search and reranking.
- Query transformation and conversational RAG.
- Retrieval and answer evaluation (hit rate, MRR, faithfulness).
- Rebuild in a framework (LangChain or LlamaIndex).
- API development (FastAPI) and Docker deployment.

---

**Status:** In Progress 🚧
