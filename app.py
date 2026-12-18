import os

import streamlit as st

from ai_generation import generate_answer
from claim_checker import check_claims, claim_hallucination_score

from hallucination_detector import (
    analyze_prediction,
    chunk_text,
    retrieve_chunks,
    retrieve_chunks_vector,
    score_label,
)
from semantic_retrieval import retrieve_chunks_semantic


st.set_page_config(page_title="Simple Hallucination Detector", page_icon="🔎")

st.title("🔎 Simple Hallucination Detector")
st.write("Retrieve document context, generate an answer, and check its grounding.")

st.info(
    "This is a learning project. It is a word-overlap estimate, not a complete "
    "fact checker. Similar words with different spelling or meaning may be missed."
)

uploaded_file = st.file_uploader("Optionally upload a .txt document", type=["txt"])
document = st.text_area(
    "1. Source document",
    value=uploaded_file.getvalue().decode("utf-8") if uploaded_file else "",
    height=220,
    placeholder="Example: The Eiffel Tower is in Paris and was completed in 1889.",
)

question = st.text_area(
    "2. Prompt or question",
    height=100,
    placeholder="Example: When was the Eiffel Tower completed?",
    help="Enter the question or prompt that produced the LLM response.",
)

prediction = st.text_area(
    "3. LLM response to check",
    height=160,
    placeholder="Paste the response produced by your LLM here.",
)

search_method = st.radio(
    "Retrieval method",
    [
        "Semantic embeddings",
        "Keyword search",
        "Vector search (TF-IDF)",
    ],
    horizontal=True,
    help="Semantic embeddings understand meaning better than keyword search.",
)

with st.sidebar:
    st.header("AI settings")
    api_key = st.text_input(
        "OpenAI API key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Keep this key private. You can also set OPENAI_API_KEY in your terminal.",
    )
    model = st.text_input(
        "Model",
        value=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        help="Change this if your account uses another model.",
    )

if st.button("Check response (generate if blank)", type="primary"):
    if not document.strip() or not question.strip():
        st.warning("Please provide both a source document and a question.")
    else:
        chunks = chunk_text(document)
        if search_method == "Semantic embeddings":
            try:
                retrieved_chunks = retrieve_chunks_semantic(question, chunks)
            except ImportError:
                st.error("Install the embedding libraries with: pip install -r requirements.txt")
                st.stop()
        elif search_method == "Vector search (TF-IDF)":
            retrieved_chunks = retrieve_chunks_vector(question, chunks)
        else:
            retrieved_chunks = retrieve_chunks(question, chunks)

        if not retrieved_chunks:
            st.error("No relevant context was found. Try a different question.")
            st.stop()

        # Only retrieved chunks are sent to the generator and the checker.
        comparison_context = "\n\n".join(retrieved_chunks)

        # Prefer the manually pasted response. This makes it possible to test
        # answers from any LLM, not only the OpenAI integration.
        if prediction.strip():
            answer = prediction
            answer_title = "Manual LLM response"
        elif api_key.strip():
            with st.spinner("Generating an answer from the retrieved context..."):
                try:
                    answer = generate_answer(
                        question,
                        comparison_context,
                        api_key=api_key.strip(),
                        model=model.strip() or None,
                    )
                except Exception as error:
                    st.error(f"AI generation failed: {error}")
                    st.stop()
            answer_title = "AI-generated answer"
        else:
            st.warning("Paste an LLM response or add an OpenAI API key to generate one.")
            st.stop()

        result = analyze_prediction(comparison_context, answer)
        claim_results = check_claims(answer, comparison_context)
        claim_score = claim_hallucination_score(claim_results)
        score = result["hallucination_score"]

        st.subheader(answer_title)
        st.write(answer)

        st.subheader("Result")
        first, second, third = st.columns(3)
        first.metric("Hallucination estimate", f"{score}%")
        second.metric("Supported words", result["supported_count"])
        third.metric("Unsupported words", result["unsupported_count"])
        st.progress(int(score), text=score_label(score))

        st.subheader("Claim-level grounding")
        st.metric("Claims needing review", f"{claim_score}%")
        st.dataframe(
            [
                {
                    "Claim": item["claim"],
                    "Status": item["status"],
                    "Similarity": item["similarity"],
                    "Reason": item["reason"],
                }
                for item in claim_results
            ],
            use_container_width=True,
            hide_index=True,
        )

        if question.strip():
            st.subheader("Retrieved context")
            if retrieved_chunks:
                for number, chunk in enumerate(retrieved_chunks, start=1):
                    st.write(f"**Chunk {number}**")
                    st.write(chunk)
            else:
                st.warning("No chunk matched the question, so the full document was used.")
        else:
            st.caption(f"The document was split into {len(chunks)} chunk(s).")

        left, right = st.columns(2)
        with left:
            st.write("**Supported tokens**")
            st.write(", ".join(result["supported_tokens"]) or "None")
        with right:
            st.write("**Unsupported tokens**")
            st.write(", ".join(result["unsupported_tokens"]) or "None")

        st.caption(
            "Formula: unsupported meaningful tokens ÷ all meaningful prediction "
            "tokens × 100"
        )
