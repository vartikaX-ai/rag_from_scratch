# RAG From Scratch

A hands-on implementation of a Retrieval-Augmented Generation (RAG) system, built step by step in Python. This project explores document ingestion, text extraction, chunking strategies, embeddings, vector databases, semantic retrieval, and LLM-based answer generation.

## Project Goals

- Understand the complete RAG architecture.
- Build document ingestion and preprocessing pipelines.
- Implement and compare different text chunking strategies.
- Extract content from complex PDFs containing text, tables, scanned pages, and images.
- Generate embeddings and perform semantic search.
- Implement vector-based document retrieval.
- Build an end-to-end RAG pipeline.
- Explore prompt engineering and grounded answer generation.
- Evaluate retrieval quality and LLM responses.
- Progress towards production-ready RAG systems.

## Current Progress

| Component                    | Status                                   |
| ---------------------------- | ---------------------------------------- |
| PDF Document Ingestion       | Completed                                |
| Text Extraction and Cleaning | Completed                                |
| Metadata Preservation        | Completed                                |
| Table Extraction             | Completed (raw output; cleaning pending) |
| OCR for Scanned Pages        | Completed (basic)                        |
| Chunking Strategies          | Completed (4 strategies implemented)     |
| Semantic Chunking            | Not implemented                          |
| Embeddings                   | Completed (basic implementation)         |
| Vector Database              | Completed (ChromaDB)                     |
| Semantic Retrieval           | Completed (basic implementation)         |
| Context Construction         | Completed                                |
| LLM Integration              | Completed (Groq)                         |
| Basic RAG Pipeline           | Completed                                |
| Prompt Engineering           | Completed (initial implementation)       |
| Grounded Answer Testing      | Completed (manual tests)                 |
| Formal RAG Evaluation        | Upcoming                                 |
| Advanced Retrieval           | Upcoming                                 |
| Deployment                   | Upcoming                                 |

## Project Structure

```text
rag-from-scratch/
├── README.md
├── requirements.txt
├── data/
│   ├── ml_guide.pdf
│   ├── messy_reports.pdf
│   └── GenAI_Engineer_Guide.pdf
├── src/
│   └── ingestion.py
└── notebooks/
    ├── chunking_strategies.ipynb
    ├── messy_pdf_processing.ipynb
    └── basic_rag_pipeline.ipynb
```

*The project structure will expand as new components and practical implementations are added.*

## Technologies Used

- **Programming Language:** Python
- **PDF Processing:** pdfplumber
- **Image Processing:** Pillow, pdf2image
- **OCR:** pytesseract (Tesseract OCR)
- **Embedded Image Extraction:** PyMuPDF (fitz)
- **Tokenization:** tiktoken, NLTK
- **Text Splitting:** LangChain Text Splitters
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Database:** ChromaDB
- **LLM Integration:** Groq API
- **LLM:** `openai/gpt-oss-20b`

## Test Data

Three synthetic PDF documents are used for practical experiments:

- `data/ml_guide.pdf`: A synthetic 21-page, text-based machine learning guide containing three tables, created for chunking experiments.
- `data/messy_reports.pdf`: A synthetic 6-page logistics report containing normal text, a table spanning two pages, scanned image-only pages, and a screenshot, created for document extraction experiments.
- `data/GenAI_Engineer_Guide.pdf`: A 12-page guide covering Generative AI and related concepts, used to implement and test the Basic RAG pipeline.

---

## Experiment 1: Chunking Strategies

**Objective:** Implement and inspect different chunking strategies using the same source document.

Four chunking strategies have been implemented:

| Strategy                     | Configuration                                          |
| ---------------------------- | ------------------------------------------------------ |
| Fixed-size (character-based) | 800 characters, 120 overlap                            |
| Token-based                  | 200 tokens (`cl100k_base`), 30 overlap                 |
| Recursive character          | 800 characters, 120 overlap, sentence-aware separators |
| Sentence-based               | 5 sentences, 1 sentence overlap                        |

### Key Observations

- Cleaning extracted text is important. `pdfplumber` introduces newlines at line wraps, which can prevent the recursive splitter from identifying paragraph boundaries correctly.
- Flattening unnecessary line breaks helps preserve meaningful paragraph boundaries during recursive chunking.
- Splitting documents page by page can create very small fragments at page boundaries. Handling the final chunk carefully helps avoid unnecessary fragments.
- Different chunking strategies produce different chunk boundaries and context sizes, depending on the document structure.

### Not Implemented

- Semantic chunking: Splits text based on semantic similarity between adjacent sentences. Not implemented in this practical.
- A complete comparison grid for different chunk sizes and overlap values.

**Notebook:** `notebooks/chunking_strategies.ipynb`

---

## Experiment 2: Messy PDF Extraction (Text, Tables, and Images)

**Objective:** Extract content from a PDF containing different types of document elements before applying chunking or embedding.

### Extraction Methods

| Content                      | Tool                                                                       |
| ---------------------------- | -------------------------------------------------------------------------- |
| Text                         | `pdfplumber` (`extract_text`)                                              |
| Tables                       | `pdfplumber` (`extract_tables`)                                            |
| Embedded Images              | PyMuPDF (`fitz`)                                                           |
| Scanned Pages and Image Text | `pdf2image` + `pytesseract` (OCR), with grayscale and contrast enhancement |

### Results

| Page | Content                                       | Outcome                                                                                              |
| ---- | --------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| 1    | Normal text                                   | Extracted fully.                                                                                     |
| 2–3  | Table spanning two pages with a merged header | All rows extracted, with correct values (e.g., Pune Hub Q3 = 312, Rotterdam DC on-time rate = 97.8). |
| 4    | Scanned incident summary (image only)         | `pdfplumber` returned only the heading. OCR recovered the full text.                                 |
| 5    | Scanned audit form (image only)               | OCR recovered field values (supplier, score, condition), with some noise from form boxes.            |
| 5–6  | Screenshot of a monitoring panel              | OCR recovered values (e.g., alert threshold 85%), but the white-on-blue title was truncated.         |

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

---

## Experiment 3: Basic RAG Pipeline

**Objective:** Build an end-to-end Retrieval-Augmented Generation pipeline that retrieves relevant information from a PDF and generates context-grounded answers using an LLM.

### Pipeline Architecture

```text
PDF Document
     |
     v
Document Ingestion
     |
     v
Text Extraction
     |
     v
Text Chunking
     |
     v
Embedding Generation
     |
     v
ChromaDB Storage
     |
     v
User Query
     |
     v
Query Embedding
     |
     v
Semantic Retrieval (Top-K)
     |
     v
Context Construction
     |
     v
Prompt Engineering
     |
     v
Groq LLM
     |
     v
Generated Answer
```

### Implementation Details

| Component            | Implementation                           |
| -------------------- | ---------------------------------------- |
| Document             | `GenAI_Engineer_Guide.pdf`               |
| PDF Extraction       | pdfplumber                               |
| Chunking             | RecursiveCharacterTextSplitter           |
| Chunk Size           | 800 characters                           |
| Chunk Overlap        | 150 characters                           |
| Total Chunks         | 37                                       |
| Embedding Model      | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding Dimensions | 384                                      |
| Vector Database      | ChromaDB                                 |
| Distance Metric      | Cosine                                   |
| Collection Name      | `genai_guide`                            |
| Retrieval Strategy   | Semantic similarity search               |
| Retrieval Count      | Top K chunks                             |
| LLM Provider         | Groq                                     |
| LLM Model            | `openai/gpt-oss-20b`                     |

### Implementation Stages

**1. Document Ingestion**

- Extracted text from all 12 pages using `pdfplumber`.
- Preserved source filename and page number as metadata.
- Extracted tables from pages containing tabular information.

**2. Text Chunking**

- Implemented recursive character-based chunking.
- Used 800-character chunks with 150-character overlap.
- Preserved page-level metadata across chunks.
- Generated 37 chunks from the document.

**3. Embedding Generation**

- Used Sentence Transformers with `all-MiniLM-L6-v2`.
- Converted each chunk into a 384-dimensional numerical vector.
- Generated query embeddings using the same model.

**4. Vector Database Storage**

- Stored chunk text, embeddings, IDs, and metadata in ChromaDB.
- Used cosine distance for similarity search.
- Created a persistent ChromaDB collection named `genai_guide`.

**5. Semantic Retrieval**

- Converted user queries into embeddings.
- Retrieved the top K semantically relevant chunks.
- Inspected retrieved text, metadata, and similarity distances.
- Verified retrieval using questions about Machine Learning and backpropagation.

**6. Context Construction**

- Combined retrieved chunks into a context string.
- Preserved source filenames and page numbers.
- Structured the retrieved information for LLM consumption.

**7. Groq LLM Integration**

- Integrated the Groq API using the Python SDK.
- Configured `openai/gpt-oss-20b` for answer generation.
- Passed the user query and retrieved context to the LLM.

**8. Prompt Engineering**

- Separated system instructions from user input.
- Used structured delimiters to distinguish the user query from retrieved context.
- Added instructions for context-grounded answers.
- Included fallback behaviour when sufficient information is unavailable.
- Added rules to prevent the model from following instructions embedded in retrieved documents.

### Testing and Observations

The pipeline was manually tested using different question types.

| Test Scenario           | Observation                                                                                         |
| ----------------------- | --------------------------------------------------------------------------------------------------- |
| Relevant question       | Generated answers using retrieved document information.                                             |
| Out-of-context question | Returned the configured fallback response.                                                          |
| Partial information     | Answered the supported portion and identified missing information.                                  |
| Conflicting context     | Identified contradictory statements and avoided choosing an unsupported answer.                     |
| Grounding test          | Detected additional information generated beyond the retrieved context in a CNN vs. RNN comparison. |

### Key Learnings

- A complete RAG pipeline combines semantic retrieval with LLM-based generation.
- Embeddings allow semantically related queries and document chunks to be matched.
- Metadata preservation helps maintain document traceability.
- Context construction determines what information is supplied to the LLM.
- Prompt engineering helps guide the model towards context-grounded responses.
- An LLM may still introduce information from its pretrained knowledge, even when instructed to use retrieved context.
- Testing missing, partial, and conflicting information is important when assessing RAG behaviour.

### Known Limitations

- Retrieval quality has not been formally evaluated.
- Prompt instructions alone cannot guarantee hallucination-free answers.
- Additional information from pretrained knowledge may appear in generated responses.
- No formal faithfulness or answer-relevance metrics have been implemented.
- Source attribution has been tested through prompt-based document references, but citation correctness has not been formally evaluated.

**Notebook:** `notebooks/basic_rag_pipeline.ipynb`

---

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

### 4. Configure Groq API

Create a Groq API key and configure it securely in your environment or Google Colab Secrets.

For Google Colab, the notebook retrieves the key using:

```python
from google.colab import userdata

groq_api_key = userdata.get("Groq_API")
```

Never commit API keys or other secrets to GitHub.

Open the notebooks in Jupyter Notebook or Google Colab to explore the practical implementations.

---

## Learning Approach

This project is developed incrementally through practical implementations and experiments. Each component is built, tested, and inspected before moving to the next stage.

The focus is on understanding the underlying concepts, implementing them independently, documenting observations, and identifying limitations.

---

## Future Enhancements

- Automatic detection of scanned pages.
- Table cleaning and Markdown conversion.
- Better handling of charts and diagrams using vision models.
- Semantic chunking.
- Hybrid search combining dense and sparse retrieval.
- Query transformation and conversational RAG.
- Reranking techniques.
- Retrieval evaluation using Hit Rate, MRR, and other relevant metrics.
- Answer evaluation using faithfulness and answer relevance.
- Improved source attribution and citation validation.
- Framework-based implementation using LangChain or LlamaIndex.
- API development using FastAPI.
- Docker-based deployment.

---

**Project Status:** In Progress 🚧

*The Basic RAG pipeline has been implemented. Further work will focus on improving retrieval quality, evaluation, advanced RAG techniques, and deployment.*
