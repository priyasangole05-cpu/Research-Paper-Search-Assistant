# Research Paper Search Assistant

A Python + Streamlit prototype that searches research-paper PDFs and returns relevant passages.

## Features
- Upload multiple PDF papers.
- Extract selectable PDF text and split it into passages.
- Rank passages against a query using TF-IDF and cosine similarity.
- Show the source filename and page number.

## Tech stack
Python, Streamlit, pypdf, scikit-learn.

## Important scope
This is a statistical text-retrieval prototype. It does **not** currently use an LLM, LangChain, embeddings, ChromaDB, or generate answers. Do not describe it as a complete RAG/Generative AI system. It can be extended with semantic embeddings, a vector database, and an LLM later.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Optional: create and activate a virtual environment.
4. Install dependencies: `pip install -r requirements.txt`
5. Run: `streamlit run app.py`
6. Open the local URL and upload text-based PDFs.

## Limitations
- Scanned/image-only PDFs need OCR.
- Relevance is based on word overlap, not deep semantic understanding.
- Always verify retrieved passages in the original paper.

## Author
Add your name after reviewing and testing the project.
