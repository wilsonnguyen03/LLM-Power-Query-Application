import streamlit as st
from sentence_transformers import SentenceTransformer
from transformers import pipeline

import rag

st.set_page_config(page_title="LLM Power Query", page_icon="🧠", layout="wide")
st.title("🧠 LLM Power Query")
st.caption("Upload a PDF and ask questions about it. Everything runs locally.")


@st.cache_resource
def load_models():
    embed_model = SentenceTransformer(rag.EMBED_MODEL)
    gen_model = pipeline("text2text-generation", model=rag.GEN_MODEL)
    return embed_model, gen_model


@st.cache_data(show_spinner=False)
def index_pdf(file_bytes):
    """Chunk and index a PDF. Cached on the file contents, so changing
    the question does not re-embed the whole document."""
    import io

    text = rag.clean_text(rag.extract_text_from_pdf(io.BytesIO(file_bytes)))
    chunks = rag.chunk_text(text)
    vectors = rag.embed(embed_model, chunks)
    return chunks, vectors


embed_model, gen_model = load_models()

uploaded_file = st.file_uploader("📄 Upload a PDF", type=["pdf"])

if not uploaded_file:
    st.info("👆 Upload a PDF to begin.")
    st.stop()

with st.spinner("Reading and indexing the document..."):
    chunks, vectors = index_pdf(uploaded_file.getvalue())
    index = rag.build_index(vectors.copy())

st.success(f"✅ Indexed {len(chunks)} chunks.")

query = st.text_input("🔍 Ask a question about your document:")
k = st.slider("Passages to retrieve", 1, 10, 3)

if st.button("Search") and query.strip():
    with st.spinner("Searching and generating..."):
        answer, retrieved = rag.answer_query(
            index, chunks, embed_model, gen_model, query, k
        )

    st.subheader("💬 Answer")
    if answer == "Not found in this document.":
        st.warning(answer)
    else:
        st.write(answer)

    st.subheader("📚 Retrieved passages")
    for i, (chunk, score) in enumerate(retrieved, 1):
        with st.expander(f"Passage {i} — similarity {score:.3f}"):
            st.write(chunk)
