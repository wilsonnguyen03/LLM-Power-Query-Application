# LLM Power Query

Fully local RAG question answering over long PDFs. Hybrid dense + BM25 retrieval, cross-encoder reranking, extractive reader with page citations, and abstention when nothing relevant is found. 91% accuracy on a held-out set, up from 26%.

Tested on a 329-page NASA history of Apollo (`apollo-expeditions-to-the-moon.pdf`).

## Results

Measured by `eval/run_eval.py` against two question sets written from facts in the PDF. Each question has verified answer strings, and about a fifth to a quarter of them are questions the book cannot answer, where the correct behaviour is to decline.

| Question set | Questions | Overall accuracy | Answerable correct | Unanswerable declined |
|---|---|---|---|---|
| Dev (used to choose the design) | 39 | **82%** (32/39) | 77% (24/31) | 100% (8/8) |
| Held-out (never tuned against) | 23 | **91%** (21/23) | 88% (15/17) | 100% (6/6) |

The first version of this project scored **26%** on the dev set (16% of answerable questions correct, 62% of unanswerable ones declined).

What moved the number, measured on the dev set:

| Retrieval stage | Recall@1 | Recall@3 | Recall@5 |
|---|---|---|---|
| Original pipeline (dense only, fixed word windows) | n/a | 0.68 | 0.77 |
| Dense only, new chunking | 0.55 | 0.71 | 0.77 |
| + BM25 keyword search | 0.77 | 0.84 | 0.94 |
| + cross-encoder rerank | **0.94** | **0.97** | **0.97** |

Recall@k is the share of answerable questions where one of the top k passages contains the answer text.

| Answer stage (dev set, overall accuracy) | Score |
|---|---|
| flan-t5-base generator (original) | 26% |
| Qwen2.5-0.5B-Instruct generator, new retrieval | 69% |
| Extractive reader (RoBERTa, SQuAD 2.0), new retrieval | **82%** |

Caveats worth stating plainly:

- Both sets are small (39 and 23 questions), so a single question moves the score by 3 to 4 points. Treat the numbers as "roughly 80 to 90%", not as precise.
- Correctness is a string match against accepted answers, not human grading, so a right answer worded unexpectedly counts as a miss.
- The reader and k=5 were chosen by looking at the dev set. The held-out set was written afterwards and not used to tune anything. Retrieval filter thresholds were set by inspecting the dev chunks.
- Results are for this one document. I have not measured other PDFs.

## Example

All outputs below are real, from questions that are in neither evaluation set.

**Answer stated in the text**

> **Q:** How many tasks had to be accomplished to put a man on the Moon?
>
> **A:** more than 10,000 (p. 12)
>
> Source, page 12, relevance 9.3: *"As planning for Apollo began, we identified more than 10,000 separate tasks that had to be accomplished to put a man on the Moon."*

**Question phrased differently from the text**

> **Q:** What speed does the crawler carrying the rocket travel at?
>
> **A:** one mph (p. 55)
>
> Source, page 55, relevance 7.2: *"Riding its crawler past spaceport marshes, the rocket moves at about one mph."*

**Question the document does not answer**

> **Q:** When did SpaceX first launch the Falcon 9 rocket?
>
> **A:** Not found in this document.
>
> The best passage scored -2.5, below the threshold of 0, so nothing was generated.

**A failure, shown on purpose**

> **Q:** Who was the first American to orbit the Earth, and when?
>
> **A:** Yuri Gagarin (p. 36)
>
> The right answer (John Glenn, February 20, 1962) is on page 40, and that page was retrieved in the top two. But the reader chose a span from page 36, which says Yuri Gagarin was the first man to orbit the Earth. It ignored the word "American". Extractive readers match on text and do not reason well about qualifiers like this.

## How it works

```
PDF → pages → sentence-aligned chunks (page number kept on each)
                         │
         ┌───────────────┴───────────────┐
   embed + FAISS (dense)              BM25 (keyword)
         └───────────────┬───────────────┘
              reciprocal rank fusion  →  top 20
                         │
              cross-encoder rerank  →  top 5
                         │
        best score below threshold?  →  "Not found in this document."
                         │
        extractive reader picks the answer span  →  "answer (p. N)"
```

1. **Chunk.** Each page is split on sentence boundaries into chunks of about 110 words, so a fact is never cut in half. Chunks never span pages, so every citation is exact. Tables, chronologies, book-index pages and OCR debris from photo captions are filtered out, because they retrieve well and answer nothing.
2. **Hybrid search.** Dense embeddings (`all-mpnet-base-v2`) find paraphrases. BM25 finds exact names, numbers and designations that embeddings blur together ("Apollo 13", "24,300 mph"). Reciprocal rank fusion merges the two lists without needing to compare their scores.
3. **Rerank.** A cross-encoder (`ms-marco-MiniLM-L-6-v2`) reads the question and each candidate together. This was the largest single gain: Recall@1 went from 0.77 to 0.94.
4. **Abstain.** If even the best reranked passage scores below 0, the reader is never called. A RAG system that invents an answer when the document does not contain one is worse than no system.
5. **Answer.** An extractive question-answering model (`deepset/roberta-base-squad2`) selects the exact span that answers the question and can itself decline. Because it copies text rather than writing it, it cannot invent a fact that is not in the document.

### Why an extractive reader and not a chat model

I tried generating answers with `flan-t5-base` and `Qwen2.5-0.5B-Instruct`. They produced fluent but wrong answers: the 0.5B model named the "USS Yorktown" as the Apollo 13 recovery ship, when the passages and the book say it was the Iwo Jima. Feeding the model only the top sentences instead of whole passages made it worse (56% against 69%). The extractive reader scored higher and has no way to hallucinate. A larger instruct model would likely write nicer full-sentence answers, but a 1.5B model did not fit in memory on my 16 GB laptop, so that is untested.

The trade-off is that answers are short spans rather than full sentences, and they cannot combine facts from two passages.

## Running it

```bash
pip install -r requirements.txt
streamlit run app/main.py
```

First run downloads about 1 GB of models. After that it works offline.

To reproduce the numbers:

```bash
python eval/run_eval.py --set eval_set.json       # dev set
python eval/run_eval.py --set heldout_set.json    # held-out set
python eval/run_eval.py --no-gen                  # retrieval only, fast
```

## Project layout

```
app/
  rag.py             chunking, hybrid retrieval, reranking, reader
  main.py            Streamlit interface
eval/
  eval_set.json      39 dev questions (31 answerable, 8 not)
  heldout_set.json   23 held-out questions (17 answerable, 6 not)
  run_eval.py        retrieval ablation and end-to-end accuracy
notebooks/           early exploration; superseded by app/ and eval/
```

## Limitations and what I would do next

- Answers are spans, not sentences, and cannot join facts across pages.
- Qualifiers such as "American" or "first" are sometimes ignored (see the failure above).
- Scanned PDFs have no text layer and would need OCR.
- Multi-part questions ("how much did it weigh and when was it launched?") get one part answered.
- Try a larger instruct model, with the extractive span passed in as evidence, on a machine with more memory.
- Grow the held-out set well beyond 23 questions and add a second document.

## Built with

Python · FAISS · Sentence-Transformers · Hugging Face Transformers · PyMuPDF · Streamlit
