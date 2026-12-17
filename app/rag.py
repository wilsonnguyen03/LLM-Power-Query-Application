"""Core RAG pipeline: load, chunk, embed, index, retrieve, rerank, answer.

Both the Streamlit app and the evaluation script import from here so that
retrieval behaves identically everywhere.

Retrieval is three stages:
  1. Hybrid candidates: dense (embedding) search plus BM25 keyword search,
     merged with reciprocal rank fusion. Dense finds paraphrases; BM25 finds
     exact names, numbers and designations ("Apollo 13", "24,300 mph") that
     embeddings blur together.
  2. Cross-encoder rerank of the merged candidates. It reads the question
     and each passage together, which is far more precise than comparing
     two independently computed vectors.
  3. Abstain if even the best reranked passage scores below a threshold.
"""

import math
import re
from collections import Counter, defaultdict

import faiss
import fitz  # PyMuPDF
import numpy as np
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

EMBED_MODEL = "all-mpnet-base-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
READER_MODEL = "deepset/roberta-base-squad2"
READER_MIN_MARGIN = 0.0

# flan-t5 accepts 512 input tokens, so passages must stay short.
CHUNK_WORDS = 110
MAX_INPUT_TOKENS = 512
MAX_PASSAGES = 8
DEFAULT_PASSAGES = 5

# Candidates pulled from each retriever before fusion, and how many of the
# fused list go to the (slower) reranker.
CANDIDATES = 30
RERANK_TOP = 20
RRF_K = 60

# A chunk with more digits than this is a table, not prose.
MAX_DIGIT_RATIO = 0.15

# Mission-elapsed timestamps like 55:53:19 appear in logs and
# chronologies, never in prose. Three or more means a table.
TIMESTAMP = re.compile(r"\b\d{1,3}:\d{2}:\d{2}")
MAX_TIMESTAMPS = 2

# Photo captions and diagrams come out of the PDF as OCR debris
# ("^ ^ -- 1t ^ -fir"). Real prose is mostly ordinary words.
MIN_WORD_RATIO = 0.60
WORD = re.compile(r"\W*[A-Za-z][A-Za-z'-]{2,}\W*")

# Below these scores the best passage is judged not to answer the question
# and the system abstains. The reranker score is a raw logit (higher is
# more relevant); cosine is the fallback when no reranker is loaded.
MIN_RERANK_SCORE = 0.0
MIN_SIMILARITY = 0.30

NOT_FOUND = "Not found in this document."


# ---------- Text preparation ----------

def clean_text(text):
    """Collapse whitespace and repair words the PDF split across lines."""
    text = re.sub(r"(\w)- (\w)", r"\1\2", text)  # "astro- nauts" -> "astronauts"
    return re.sub(r"\s+", " ", text).strip()


def extract_pages(file_bytes):
    """Return [(page_number, cleaned_text)] with 1-based page numbers.

    PyMuPDF rather than pypdf: it parses a wider range of PDF structures.
    Page numbers are kept so every answer can cite where it came from.
    Scanned PDFs yield empty text and would need OCR.
    """
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        return [(i + 1, clean_text(p.get_text())) for i, p in enumerate(doc)]


def read_pdf_text(file_bytes):
    """All text in the PDF as one string (used for the 'is it a scan?' check)."""
    return " ".join(text for _, text in extract_pages(file_bytes))


def is_prose(chunk):
    """Reject chunks that are tables or OCR debris rather than prose.

    Three tests. Digit density catches purely numeric tables. The timestamp
    count catches chronologies, whose rows are mostly words and so slip
    under the digit test (9% digits). The word ratio catches the garbage
    that photo captions and diagrams turn into.
    """
    if not chunk:
        return False
    if sum(c.isdigit() for c in chunk) / len(chunk) >= MAX_DIGIT_RATIO:
        return False
    if len(TIMESTAMP.findall(chunk)) > MAX_TIMESTAMPS:
        return False
    tokens = chunk.split()
    words = sum(1 for t in tokens if WORD.fullmatch(t))
    return words / len(tokens) >= MIN_WORD_RATIO if tokens else False


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")


def split_sentences(text):
    return [s for s in _SENTENCE_END.split(text) if s]


def chunk_pages(pages, n_words=CHUNK_WORDS):
    """Split each page into sentence-aligned chunks, keeping only prose.

    Chunks end on sentence boundaries, so a fact is never cut in half, and
    each chunk starts with the last sentence of the previous one so context
    carries across the seam. Chunks never span pages, so the page number
    on each is exact. Returns [{"text": str, "page": int}].
    """
    chunks = []
    for page, text in pages:
        sentences = split_sentences(text)
        current, count = [], 0
        for sent in sentences:
            n = len(sent.split())
            if current and count + n > n_words:
                chunks.append((page, " ".join(current)))
                current, count = [current[-1]], len(current[-1].split())
            current.append(sent)
            count += n
        if current and (not chunks or " ".join(current) != chunks[-1][1]):
            chunks.append((page, " ".join(current)))
    return [{"text": t, "page": p} for p, t in chunks if is_prose(t)]


# ---------- Indexes ----------

def build_index(embeddings):
    """Build a cosine-similarity FAISS index (L2-normalised inner product)."""
    embeddings = np.asarray(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def embed(embed_model, texts):
    """Encode texts and normalise them to match the index."""
    if not texts:
        raise ValueError("Nothing to embed: no text chunks were produced.")
    vectors = np.asarray(embed_model.encode(texts), dtype="float32")
    faiss.normalize_L2(vectors)
    return vectors


_STOP = frozenset(
    "a an and are as at be by did do does for from had has have how in is it "
    "its of on or that the their this to was were what when where which who "
    "whom why with".split()
)


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class BM25:
    """Okapi BM25 keyword ranking over the chunk texts."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)  # term -> [(doc, term frequency)]
        self.lengths = []
        for i, doc in enumerate(docs):
            tokens = tokenize(doc)
            self.lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings[term].append((i, tf))
        self.n = len(docs)
        self.avg_len = sum(self.lengths) / max(self.n, 1)

    def search(self, query, k):
        scores = defaultdict(float)
        for term in set(tokenize(query)):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = math.log(1 + (self.n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                norm = 1 - self.b + self.b * self.lengths[i] / self.avg_len
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return sorted(scores, key=scores.get, reverse=True)[:k]


def reciprocal_rank_fusion(rankings, k=RRF_K):
    """Merge ranked lists of doc ids. Rank-based, so it needs no score scaling."""
    fused = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            fused[doc] += 1.0 / (k + rank + 1)
    return sorted(fused, key=fused.get, reverse=True)


def load_reranker(model_name=RERANK_MODEL):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)


class Retriever:
    """Hybrid dense + BM25 search with optional cross-encoder reranking."""

    def __init__(self, chunks, embed_model, vectors=None, reranker=None, use_bm25=True):
        self.chunks = chunks
        self.use_bm25 = use_bm25
        self.embed_model = embed_model
        self.reranker = reranker
        texts = [c["text"] for c in chunks]
        if vectors is None:
            vectors = embed(embed_model, texts)
        self.index = build_index(np.array(vectors, dtype="float32"))
        self.bm25 = BM25(texts)
        self.min_score = MIN_RERANK_SCORE if reranker else MIN_SIMILARITY

    def search(self, query, k=3):
        """Return the top k chunks as [{"text", "page", "score"}], best first."""
        q_vec = embed(self.embed_model, [query])
        sims, ids = self.index.search(q_vec, min(CANDIDATES, len(self.chunks)))
        dense = [int(i) for i in ids[0] if i != -1]
        cosine = {int(i): float(s) for i, s in zip(ids[0], sims[0]) if i != -1}
        rankings = [dense] + ([self.bm25.search(query, CANDIDATES)] if self.use_bm25 else [])
        fused = reciprocal_rank_fusion(rankings)

        if self.reranker is None:
            ranked = fused[:RERANK_TOP]
            scores = [self._cos(q_vec, i, cosine) for i in ranked]
        else:
            cand = fused[:RERANK_TOP]
            raw = self.reranker.predict([(query, self.chunks[i]["text"]) for i in cand])
            order = np.argsort(-raw)
            ranked = [cand[j] for j in order]
            scores = [float(raw[j]) for j in order]

        return [
            {**self.chunks[i], "score": s} for i, s in list(zip(ranked, scores))[:k]
        ]

    def _cos(self, q_vec, i, cosine):
        if i in cosine:
            return cosine[i]
        return float(self.index.reconstruct(i) @ q_vec[0])


# ---------- Generation ----------

def load_generator(model_name=GEN_MODEL):
    """Load a local language model and return generate(question, passages).

    Seq2seq models (flan-t5) take one flat prompt truncated to 512 tokens.
    Instruct/chat models (Qwen, Phi, Llama...) get a system prompt plus the
    numbered passages and a much larger context, so they can use all of
    the retrieved evidence. Loaded directly rather than through the
    pipeline helper, which dropped these tasks in transformers v5.
    """
    import torch

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if "t5" in model_name.lower():
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        def generate(query, passages, max_new_tokens=120):
            inputs = tokenizer(
                build_prompt(query, passages), return_tensors="pt",
                truncation=True, max_length=MAX_INPUT_TOKENS,
            )
            out = model.generate(**inputs, max_new_tokens=max_new_tokens)
            return tokenizer.decode(out[0], skip_special_tokens=True)

        return generate

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
    model.eval()

    def generate(query, passages, max_new_tokens=120):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_chat_prompt(query, passages)},
        ]
        ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
        return tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    return generate


SYSTEM_PROMPT = (
    "You answer questions about a document using only the numbered passages "
    "provided. Answer in one or two sentences with the specific fact asked "
    "for, and cite the page like (p. 12). If the passages do not contain "
    "the answer, reply with exactly: NOT_FOUND"
)


def build_chat_prompt(query, passages):
    context = "\n\n".join(f"Passage {i} (p. {p['page']}): {p['text']}" for i, p in enumerate(passages, 1))
    return f"{context}\n\nQuestion: {query}"


def build_prompt(query, passages):
    """Flat prompt for flan-t5, passages best first."""
    context_text = "\n\n".join(f"[p. {p['page']}] {p['text']}" for p in passages)
    return (
        "Answer the question using only the context below. Reply in one "
        "short sentence. If the context does not contain the answer, say "
        "you do not know.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {query}\n\nAnswer:"
    )


def load_reader(model_name=READER_MODEL):
    """Extractive QA reader: returns generate(query, passages).

    Instead of writing an answer it picks the exact span in the passages
    that answers the question, so it cannot invent facts, and it can say
    there is no answer. Output looks like: 'about one mph (p. 55)'.
    """
    from transformers import AutoModelForQuestionAnswering
    import torch

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name).eval()

    def generate(query, passages):
        best = (-1e9, None, None)
        for p in passages:
            enc = tok(query, p["text"], return_tensors="pt", truncation="only_second", max_length=384)
            with torch.no_grad():
                out = model(**enc)
            start, end = out.start_logits[0], out.end_logits[0]
            null = float(start[0] + end[0])  # score for "no answer in this passage"
            seq = enc.sequence_ids(0)
            ctx = [i for i, sid in enumerate(seq) if sid == 1]
            if not ctx:
                continue
            si = max(ctx, key=lambda i: start[i]); sj = max((i for i in ctx if i >= si and i - si < 30), key=lambda i: end[i])
            span = float(start[si] + end[sj])
            if span - null > best[0]:
                a, b = enc.token_to_chars(si).start, enc.token_to_chars(sj).end
                best = (span - null, p["text"][a:b].strip(), p["page"])
        if best[1] is None or best[0] < READER_MIN_MARGIN:
            return "NOT_FOUND"
        return f"{best[1]} (p. {best[2]})"

    return generate


def answer_query(retriever, gen_model, query, k=DEFAULT_PASSAGES):
    """Retrieve, then generate a grounded answer.

    Returns (answer, passages). If the best passage scores below the
    retriever's threshold the model is never called, so the system abstains
    instead of inventing an answer.
    """
    passages = retriever.search(query, k)
    if not passages or passages[0]["score"] < retriever.min_score:
        return NOT_FOUND, passages
    answer = gen_model(query, passages).strip()
    if not answer or "NOT_FOUND" in answer.upper().replace(" ", "_"):
        return NOT_FOUND, passages
    return answer, passages
