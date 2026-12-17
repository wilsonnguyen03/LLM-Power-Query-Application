import streamlit as st
from sentence_transformers import SentenceTransformer

import rag

st.set_page_config(page_title="LLM Power Query", page_icon="🧠", layout="wide")
st.title("🧠 LLM Power Query")
st.caption("Upload a PDF and ask questions about it. Everything runs locally.")


@st.cache_resource
def load_models():
    embed_model = SentenceTransformer(rag.EMBED_MODEL)
    reranker = rag.load_reranker()
    gen_model = rag.load_reader()
    return embed_model, reranker, gen_model


@st.cache_resource(show_spinner=False)
def index_pdf(file_bytes):
    """Extract, chunk, embed and index a PDF. Cached on the file contents,
    so changing the question does not re-embed the whole document."""
    pages = rag.extract_pages(file_bytes)
    chunks = rag.chunk_pages(pages)
    retriever = rag.Retriever(chunks, embed_model, reranker=reranker)
    return len(pages), sum(len(t) for _, t in pages), retriever


embed_model, reranker, gen_model = load_models()

uploaded_file = st.file_uploader("📄 Upload a PDF", type=["pdf"])

if not uploaded_file:
    st.info("👆 Upload a PDF to begin.")
    st.stop()

with st.spinner("Reading and indexing the document..."):
    n_pages, n_chars, retriever = index_pdf(uploaded_file.getvalue())

if n_chars < 200:
    st.error(
        "No readable text found in this PDF. It is most likely a scan, "
        "so the pages are images rather than text. This app does not do "
        "OCR, so try a PDF you can select text in."
    )
    st.stop()

st.success(f"✅ Indexed {len(retriever.chunks)} passages from {n_pages} pages.")

query = st.text_input("🔍 Ask a question about your document:")
k = st.slider("Passages to search", 1, rag.MAX_PASSAGES, rag.DEFAULT_PASSAGES)

if st.button("Search") and query.strip():
    with st.spinner("Searching and generating..."):
        answer, passages = rag.answer_query(retriever, gen_model, query, k)

    st.subheader("💬 Answer")
    if answer == rag.NOT_FOUND:
        st.warning(answer)
    else:
        st.write(answer)

    st.subheader("📚 Source passages")
    for i, p in enumerate(passages, 1):
        with st.expander(f"Passage {i} — page {p['page']} — relevance {p['score']:.2f}"):
            st.write(p["text"])
