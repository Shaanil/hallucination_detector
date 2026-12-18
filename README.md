# Simple Hallucination Detector

A beginner-friendly Python and Streamlit project that estimates how much of a
model's prediction is not grounded in a source document.

## How it works

1. The app splits the source document into overlapping word chunks.
2. If you enter a question, it retrieves chunks that share meaningful words with that question.
3. It turns the prediction and retrieved context into lowercase words.
4. It ignores common words such as `the`, `is`, and `and`.
5. It checks whether each meaningful prediction word appears in the context.
6. It calculates:

   `hallucination estimate = unsupported words / meaningful prediction words * 100`

The default chunk size is 80 words with 20 words of overlap. This is a
transparent baseline for learning. It does not understand meaning, dates,
negation, or whether a sentence is factually true. For example, `happy` and
`joyful` are treated as different words.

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
