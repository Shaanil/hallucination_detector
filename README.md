# Simple Hallucination Detector

A beginner-friendly Python and Streamlit project that estimates how much of a
model's prediction is not grounded in a source document.

## How it works

1. The app splits the source document into overlapping word chunks.
2. It retrieves relevant chunks using semantic embeddings, keyword search, or simple TF-IDF vector search.
3. It sends only those retrieved chunks and the question to the AI model.
4. It checks each answer claim against only those same retrieved chunks.
5. It ignores common words such as `the`, `is`, and `and` for the original baseline score.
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

The app now includes Sentence Transformers for semantic embeddings. TF-IDF is
still available as a simpler comparison method. The first semantic search may
download the embedding model and cache it locally.

## Complete RAG flow

The app now follows this flow:

```text
Document -> chunks -> relevant chunks -> AI answer -> grounding check
                              ^              |
                              |              |
                           question --------+
```

The hallucination check receives only the retrieved context. The full document
is not used to give the answer a second source of information.

The claim checker reports `Supported`, `Uncertain`, or `Possible hallucination`.
It uses semantic similarity and separately flags numbers that do not appear in
the retrieved context. These are warnings for review, not mathematical proof
that a claim is true or false.

## Run the app

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the local address shown by Streamlit in your browser.

## Enable AI answer generation

The AI step uses the OpenAI API. Set an API key before starting Streamlit:

```bash
export OPENAI_API_KEY="your-api-key"
streamlit run app.py
```

You can also enter the key in the sidebar while the app is running. Never
commit an API key to the project. You can also manually enter all three parts:

1. Source document
2. Prompt or question
3. LLM response

The app will check the manually pasted response against the retrieved context.
If the response field is empty, it can generate an answer using the OpenAI key.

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
