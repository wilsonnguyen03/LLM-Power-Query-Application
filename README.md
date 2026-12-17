# LLM Power Query

Ask questions about a long PDF and get an answer with the source passages attached. Everything runs on your own machine, so no document ever leaves it.

![demo](docs/demo.gif)

---

## Why I built it

Searching a long document with Ctrl+F only finds the words you already guessed. I wanted to ask a question in plain English and get back both an answer and the passages it came from, so I could check the answer rather than trust it.

Sending company or personal documents to a hosted API was not an option, so the whole pipeline runs locally.

## How it works

```
PDF  →  clean + chunk  →  embed  →  FAISS index
                                        │
                      question  →  embed  →  top-k search
                                        │
                           retrieved passages + question
                                        │
                                  local LLM  →  answer
```

1. **Chunk.** Text is split into 350-word windows with a 50-word overlap, so a sentence sitting on a boundary is not cut in half and lost from both chunks.
2. **Embed.** Each chunk becomes a vector using `all-mpnet-base-v2`.
3. **Index.** Vectors are L2-normalised and stored in a FAISS inner-product index, which makes every similarity score a cosine value between 0 and 1.
4. **Retrieve.** The question is embedded the same way and the closest k chunks come back with their scores.
5. **Answer.** The retrieved passages and the question go to a local `flan-t5-base`, which is told to answer from the context only.

**If the best passage scores below 0.30, the model is never called and the system returns "Not found in this document."** A RAG system that invents an answer when the document does not contain one is worse than no system, so abstaining is the default.

## Example

Document: *[name the PDF you used]*

### 1. Answer stated directly in the text

> **Q:** [your question]
>
> **A:** [the answer it gave]
>
> Top passage, similarity 0.XX: *[the passage]*

### 2. Answer requiring two separate sections

> **Q:** [your question]
>
> **A:** [the answer it gave]
>
> Retrieved from pages X and Y.

### 3. Question the document does not answer

> **Q:** [your question]
>
> **A:** Not found in this document.
>
> Best passage scored 0.XX, below the 0.30 threshold, so no answer was generated.

## Results

Retrieval evaluated on N held-out questions:

| Metric | Score |
|---|---|
| Recall@3 | 0.XX |
| Recall@5 | 0.XX |

See `notebooks/04_evaluation.ipynb`.

## Running it

```bash
pip install -r requirements.txt
streamlit run app/main.py
```

First run downloads the models (about 1.5 GB). After that it works offline.

To rebuild the index from a folder of documents instead of a single upload, drop files into `data/raw/` and run the notebooks in order.

## Project layout

```
app/
  rag.py      core pipeline: chunk, embed, index, retrieve, answer
  main.py     Streamlit interface
notebooks/
  01_data_cleaning.ipynb       PDF and HTML to cleaned chunks
  02_embedding_indexing.ipynb  build and save the FAISS index
  03_query_pipeline.ipynb      end-to-end query walkthrough
  04_evaluation.ipynb          retrieval evaluation
```

The app and the notebooks both import `app/rag.py`, so retrieval behaves identically in each.

## What I would do next

- Swap `flan-t5-base` for a stronger local model; generation is the weakest link, not retrieval
- Chunk on sentence boundaries rather than word counts
- Add a reranker over the top-20 before passing to the LLM
- Cite page numbers in the answer, not just the passage text

## Built with

Python · FAISS · Sentence-Transformers · Hugging Face Transformers · Streamlit · pypdf
