
import re
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Research Paper Search Assistant",
    page_icon="📚"
)

st.title("📚 Research Paper Search Assistant")
st.caption("Search text passages from your research-paper PDFs.")


# Extract text from every PDF page
def extract_pages(pdf):
    reader = PdfReader(pdf)
    pages = []

    for i, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ""
        pages.append((i, text))

    return pages


# Divide extracted text into smaller passages
def make_chunks(pages, size=180, overlap=35):
    chunks = []

    for page_no, text in pages:
        words = re.findall(r"\S+", text)

        step = max(1, size - overlap)

        for start in range(0, len(words), step):
            passage = " ".join(words[start:start + size])

            if len(passage.split()) >= 10:
                chunks.append({
                    "page": page_no,
                    "text": passage
                })

    return chunks


# Upload PDF files
pdfs = st.file_uploader(
    "Upload PDF papers",
    type=["pdf"],
    accept_multiple_files=True
)

if pdfs:

    chunks = []
    empty_pages = 0

    for pdf in pdfs:
        try:
            pages = extract_pages(pdf)

            for page_no, text in pages:
                if not text.strip():
                    empty_pages += 1

            items = make_chunks(pages)

            for item in items:
                item["source"] = pdf.name
                chunks.append(item)

        except Exception as err:
            st.error(f"Could not read {pdf.name}: {err}")

    if chunks:

        st.success(
            f"Successfully extracted {len(chunks)} passages "
            f"from your {len(pdfs)} PDF(s)."
        )

        if empty_pages:
            st.warning(
                f"{empty_pages} pages contained no extractable text. "
                "These pages may require OCR."
            )

        query = st.text_input(
            "Enter a question or keywords"
        )

        if query.strip():

            texts = [c["text"] for c in chunks]

            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2)
            )

            try:
                matrix = vectorizer.fit_transform(
                    texts + [query]
                )

                scores = cosine_similarity(
                    matrix[-1],
                    matrix[:-1]
                ).ravel()

                shown = 0

                for idx in scores.argsort()[::-1][:3]:

                    if scores[idx] <= 0:
                        continue

                    shown += 1
                    item = chunks[idx]

                    with st.container(border=True):

                        st.markdown(
                            f"**{item['source']} — "
                            f"Page {item['page']}**"
                        )

                        st.write(item["text"])

                        st.caption(
                            f"TF-IDF relevance score: "
                            f"{scores[idx]:.3f}"
                        )

                if not shown:
                    st.info(
                        "No useful text match. Try different keywords."
                    )

                st.warning(
                    "This prototype retrieves relevant passages; "
                    "it does not generate AI answers. "
                    "Verify results in the original paper."
                )

            except ValueError:
                st.error(
                    "Unable to process the search query. "
                    "Try uploading a different PDF."
                )

    else:
        st.error(
            "No text passages could be extracted. "
            "Check whether your PDFs contain selectable text "
            "or require OCR."
        )

else:
    st.info(
        "Upload one or more text-based research-paper PDFs to start."
    )
