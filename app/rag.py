"""Core RAG pipeline: load, chunk, embed, index, retrieve, answer.

Both the Streamlit app and the notebooks import from here so that
retrieval behaves identically everywhere.
"""

import re

import faiss
import numpy as np
from pypdf import PdfReader

EMBED_MODEL = "all-mpnet-base-v2"
GEN_MODEL = "google/flan-t5-base"

CHUNK_WORDS = 350
CHUNK_OVERLAP = 50

# Cosine similarity below this means nothing relevant was found,
# so the system says so instead of guessing.
MIN_SIMILARITY = 0.30


# ---------- Text preparation ----------

def extract_text_from_pdf(file):
    """Pull raw text out of a PDF file or file-like object."""
    reader = PdfReader(file)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def clean_text(text):
    """Collapse whitespace so chunk sizes are consistent."""
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text, n_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """Split text into overlapping word windows.

    The overlap stops a sentence that straddles a chunk boundary from
    being cut in half and lost from both chunks.
    """
    words = text.split()
    step = n_words - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunk = words[start:start + n_words]
        if chunk:
            chunks.append(" ".join(chunk))
        if start + n_words >= len(words):
            break
    return chunks


# ---------- Index ----------

def build_index(embeddings):
    """Build a cosine-similarity FAISS index.

    Vectors are L2-normalised first, which turns inner product into
    cosine similarity and puts every score on a 0 to 1 scale.
    """
    embeddings = np.asarray(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def embed(embed_model, texts):
    """Encode texts and normalise them to match the index."""
    vectors = np.asarray(embed_model.encode(texts), dtype="float32")
    faiss.normalize_L2(vectors)
    return vectors


# ---------- Retrieval and generation ----------

def retrieve(index, chunks, embed_model, query, k=3):
    """Return the top k chunks with their similarity scores."""
    q_vec = embed(embed_model, [query])
    scores, indices = index.search(q_vec, k)
    return [(chunks[i], float(s)) for i, s in zip(indices[0], scores[0]) if i != -1]


def build_prompt(query, contexts):
    """Assemble retrieved passages and the question into one prompt."""
    context_text = "\n\n".join(contexts)
    return (
        "Answer the question using only the context below. "
        "If the context does not contain the answer, say you do not know.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {query}\n\nAnswer:"
    )


def answer_query(index, chunks, embed_model, gen_model, query, k=3):
    """Retrieve, then generate a grounded answer.

    Returns (answer, retrieved) where retrieved is a list of
    (chunk, score) pairs. If nothing clears MIN_SIMILARITY the model is
    never called, so the system abstains instead of inventing an answer.
    """
    retrieved = retrieve(index, chunks, embed_model, query, k)

    if not retrieved or retrieved[0][1] < MIN_SIMILARITY:
        return "Not found in this document.", retrieved

    contexts = [chunk for chunk, _ in retrieved]
    prompt = build_prompt(query, contexts)
    answer = gen_model(prompt, max_new_tokens=200)[0]["generated_text"]
    return answer, retrieved
