# RAG Support Chatbot with Evaluation

A customer-support chatbot that answers **only from a help-centre document**, cites the sections
it used, and says *"I don't have that information"* instead of guessing. The focus is on
**measuring** it: retrieval quality, answer correctness, refusals and faithfulness on a fixed
test set, so every change can be compared with numbers instead of impressions.

## How it works
1. **Chunking:** the help centre (`knowledge_base.md`, a fictional Indian e-commerce company
   "CartKart") is split into one chunk per section, each with a stable id such as `refund-timelines`.
2. **Retrieval**, three options:
   - **BM25** keyword search (written from scratch, no API key needed)
   - **Gemini embeddings** (`gemini-embedding-001`) for meaning-based search
   - **Hybrid:** both rankings combined with reciprocal rank fusion (RRF)
3. **Grounded generation:** Gemini answers from the top 3 sections only, with temperature 0,
   exact numbers, a citation list like `[sources: refund-timelines]`, and a fixed refusal
   sentence when the answer is not in the context.

## Evaluation
`eval_set.json` has **25 questions**: 21 answerable (each labelled with the right section and the
facts the answer must contain) and 4 that the help centre cannot answer ("Do you deliver to
Dubai?"), to test that the bot refuses instead of making things up.

| Metric | What it checks |
|---|---|
| Hit@1, Hit@3, MRR | Is the right section retrieved, and how high? (per retriever) |
| Correctness | The answer contains every expected fact (for example "499", "5" and "7") |
| Citation | The answer cites the right section |
| Correct refusals | Unanswerable questions are refused |
| False refusals | Answerable questions are not wrongly refused |
| Faithfulness | Optional LLM judge: every claim is supported by the retrieved context |
| Latency | Median seconds per answer |

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env ; then add your Gemini key

python -m pytest -q                         # unit tests, no key needed
python evaluate.py --retrieval-only         # BM25 retrieval scores, no key needed
python evaluate.py                          # all retrievers + answer metrics (about 30 API calls)
python evaluate.py --judge                  # adds the faithfulness judge
streamlit run app.py                        # chat interface
python rag.py "How long do UPI refunds take?"
```

`evaluate.py` writes `eval_results.md` (summary tables) and `eval_details.csv` (every question,
answer, retrieved sections and pass/fail), so failures can be read one by one.

A free Gemini API key is available from Google AI Studio. Keep it in `.env`; `.gitignore`
already excludes that file.

## What to look for
- Where BM25 fails: questions with different words from the document ("Can I get my order
  tomorrow?" vs "Express delivery (next day)"). This is where embeddings and hybrid retrieval help.
- Refusals: a support bot that invents a policy is worse than one that says it doesn't know.
- When an answer is wrong, check `eval_details.csv` to see whether retrieval or generation failed.

## Files
| File | Purpose |
|---|---|
| `knowledge_base.md` | Fictional help-centre content (12 sections) |
| `rag.py` | Chunking, BM25, embeddings, hybrid retrieval, grounded prompt, Gemini call |
| `evaluate.py` | Retrieval and answer evaluation, writes results |
| `eval_set.json` | 25 labelled test questions |
| `app.py` | Streamlit chat interface |
| `test_rag.py` | Unit tests (no API key needed) |
| `.env.example` | Template for your own `.env` |
