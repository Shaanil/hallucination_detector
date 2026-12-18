# Simple Hallucination Detector

A beginner-friendly Python and Streamlit project that estimates how much of a
model's prediction is not grounded in a source document.

## How it works

1. The app splits the source document into overlapping word chunks.
2. If you enter a question, it retrieves relevant chunks using keyword search or simple TF-IDF vector search.
3. It turns the prediction and retrieved context into lowercase words.
4. It ignores common words such as `the`, `is`, and `and`.
5. It checks whether each meaningful prediction word appears in the context.
6. It calculates:

   `hallucination estimate = unsupported words / meaningful prediction words * 100`

The default chunk size is 80 words with 20 words of overlap. This is a
transparent baseline for learning. It does not understand meaning, dates,
negation, or whether a sentence is factually true. For example, `happy` and
`joyful` are treated as different words.

## Keyword search and vector search

Keyword search counts words shared by the question and each chunk.

Vector search converts the question and chunks into small TF-IDF vectors, then
uses cosine similarity to rank them. TF-IDF gives more weight to words that are
rare across the document. This is a real vector-search idea, but it is not a
neural embedding model: `happy` and `joyful` are still different words.

Neural embeddings such as Sentence Transformers could be added later, but this
local TF-IDF version is easier to understand and runs without an API key.

## Run the app

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the local address shown by Streamlit in your browser.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

## Example

Source document:

> The Eiffel Tower is in Paris and was completed in 1889.

Prediction:

> The Eiffel Tower is in Paris and was completed in 1900.

The word `1900` is not in the source, so the app flags it as unsupported.

If you also enter a question, the app first selects the most relevant document
chunks and then checks the prediction against those chunks. This adds the
retrieval step used in a simple RAG workflow.
