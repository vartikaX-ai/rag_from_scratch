# RAG From Scratch

A hands-on implementation of a Retrieval-Augmented Generation (RAG) system, built step by step in Python. This project explores document ingestion, text extraction, chunking strategies, embeddings, vector databases, retrieval techniques, and LLM-based answer generation.

## Project Goals

- Understand the complete RAG architecture.
- Build document ingestion and preprocessing pipelines.
- Implement and compare different text chunking strategies.
- Extract content from complex PDFs containing text, tables, scanned pages, and images.
- Generate embeddings and perform semantic search.
- Implement vector-based document retrieval.
- Build a complete RAG pipeline.
- Explore retrieval quality and answer generation evaluation.

## Current Progress

| Component | Status |
|---|---|
| PDF Document Ingestion | Completed |
| Text Extraction and Cleaning | Completed |
| Metadata Preservation | Completed |
| Table Extraction | Completed (raw output; cleaning pending) |
| OCR for Scanned Pages | Completed (basic) |
| Chunking Strategies | Completed (4 strategies implemented) |
| Semantic Chunking | Not implemented |
| Embeddings | In Progress |
| Vector Database | In Progress |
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
│   └── messy_reports.pdf
├── src/
│   └── ingestion.py
└── notebooks/
    ├── chunking_strategies.ipynb
    └── messy_pdf_processing.ipynb
```

*The project structure will expand as new components and practical implementations are added.*

## Technologies Used

- **Python**
- **PDF Processing:** pdfplumber
- **Image Processing:** Pillow, pdf2image
- **OCR:** pytesseract (Tesseract OCR)
- **Tokenization:** tiktoken, NLTK
- **Text Splitting:** LangChain Text Splitters
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Database:** ChromaDB

## Test Data

Two synthetic PDF documents are used for practical experiments:

- `data/ml_guide.pdf`: A synthetic 21-page, text-based machine learning guide containing three tables, created for chunking experiments.
- `data/messy_reports.pdf`: A synthetic 6-page logistics report containing normal text, a table spanning two pages, scanned image-only pages, and a screenshot, created for document extraction experiments.

## Experiment 1: Chunking Strategies

**Objective:** Implement and inspect different chunking strategies using the same source document.

Four chunking strategies have been implemented:

| Strategy | Configuration |
|---|---|
| Fixed-size (character-based) | 800 characters, 120 overlap |
| Token-based | 200 tokens (`cl100k_base`), 30 overlap |
| Recursive character | 800 characters, 120 overlap, sentence-aware separators |
| Sentence-based | 5 sentences, 1 sentence overlap |

**Key Observations**

- Cleaning extracted text is important. `pdfplumber` introduces newlines at line wraps, which can prevent the recursive splitter from identifying paragraph boundaries correctly.
- Flattening unnecessary line breaks helps preserve meaningful paragraph boundaries during recursive chunking.
- Splitting documents page by page can create very small fragments at page boundaries. Handling the final chunk carefully helps avoid unnecessary fragments.
- Different chunking strategies produce different chunk boundaries and context sizes, depending on the document structure.

**Not Implemented**

- Semantic chunking: Splits text based on semantic similarity between adjacent sentences. Not implemented in this practical.
- A complete comparison grid for different chunk sizes and overlap values.

**Notebook:** `notebooks/chunking_strategies.ipynb`

## Experiment 2: Messy PDF Extraction (Text, Tables, and Images)

**Objective:** Extract content from a PDF containing different types of document elements before applying chunking or embedding.

### Extraction Methods

| Content | Tool |
|---|---|
| Text | `pdfplumber` (`extract_text`) |
| Tables | `pdfplumber` (`extract_tables`) |
| Embedded Images | PyMuPDF (`fitz`) |
| Scanned Pages and Image Text | `pdf2image` + `pytesseract` (OCR), with grayscale and contrast enhancement |

### Results

| Page | Content | Outcome |
|---|---|---|
| 1 | Normal text | Extracted fully. |
| 2–3 | Table spanning two pages with a merged header | All rows extracted, with correct values (e.g., Pune Hub Q3 = 312, Rotterdam DC on-time rate = 97.8). |
| 4 | Scanned incident summary (image only) | `pdfplumber` returned only the heading. OCR recovered the full text. |
| 5 | Scanned audit form (image only) | OCR recovered field values (supplier, score, condition), with some noise from form boxes. |
| 5–6 | Screenshot of a monitoring panel | OCR recovered values (e.g., alert threshold 85%), but the white-on-blue title was truncated. |

### What I Learned

- Text extraction works on machine-readable text. Scanned pages require OCR because they contain image-based content.
- Merged table headers can be split across several rows with `None` cells. Repeated headers after page breaks can also appear in the middle of extracted data.
- OCR quality depends on image preprocessing and settings, and results can vary between pages.
- Embedded image extraction and OCR are separate operations: extracting an image does not automatically extract its textual content.

### Known Limitations

- OCR pages are hard-coded (pages 4 to 6) instead of detected automatically.
- OCR on mixed-content pages can re-read text that was already extracted, potentially creating duplicate content.
- Resizing images to a fixed square distorts their original aspect ratio.
- Form OCR reads values but does not reliably preserve the relationship between each label and its value.
- Raw table output contains empty rows and is not yet converted into Markdown.
- Charts are not handled. OCR reads only fragments, so a vision model may be required.
- Extraction was checked against known facts from the document. Retrieval was not tested in this experiment.

**Notebook:** `notebooks/messy_pdf_processing.ipynb`

## Setup and Installation

### 1. Clone the Repository

```bash
git clone https://github.com/vartikaX-ai/rag_from_scratch.git
cd rag_from_scratch
```

### 2. Install System Dependencies for OCR (Linux)

```bash
sudo apt-get install -y poppler-utils tesseract-ocr
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

Open the notebooks in Jupyter Notebook or Google Colab to explore the practical implementations.

## Learning Approach

This project is developed incrementally through practical implementations and experiments. Each component is built, tested, and inspected before moving to the next stage.

The focus is on understanding the underlying concepts, implementing them independently, documenting observations, and identifying limitations.

## Future Enhancements

- Automatic detection of scanned pages.
- Table cleaning and Markdown conversion.
- Better handling of charts and diagrams using vision models.
- Hybrid search and reranking.
- Query transformation and conversational RAG.
- Retrieval and answer evaluation (Hit Rate, MRR, and faithfulness).
- Framework-based implementation using LangChain or LlamaIndex.
- API development using FastAPI.
- Docker-based deployment.

---

**Project Status:** In Progress 🚧
