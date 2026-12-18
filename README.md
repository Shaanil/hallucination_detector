# Simple Hallucination Detector

A beginner-friendly Python and Streamlit project that estimates how much of a
model's prediction is not grounded in a source document.

## How it works

1. The app turns the source document and prediction into lowercase words.
2. It ignores common words such as `the`, `is`, and `and`.
3. It checks whether each meaningful prediction word appears in the document.
4. It calculates:

   `hallucination estimate = unsupported words / meaningful prediction words * 100`

This is a transparent baseline for learning. It does not understand meaning,
dates, negation, or whether a sentence is factually true. For example,
`happy` and `joyful` are treated as different words.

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
