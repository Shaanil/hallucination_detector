import streamlit as st

from hallucination_detector import (
    analyze_prediction,
    chunk_text,
    retrieve_chunks,
    score_label,
)


st.set_page_config(page_title="Simple Hallucination Detector", page_icon="🔎")

st.title("🔎 Simple Hallucination Detector")
st.write(
    "Paste a source document and a model prediction. The app checks how many "
    "meaningful prediction words also appear in the document."
)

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

prediction = st.text_area(
    "2. Paste the predicted tokens or generated answer",
    height=160,
    placeholder="Example: The Eiffel Tower is in Paris and was completed in 1900.",
)

question = st.text_input(
    "Optional question or topic",
    placeholder="Example: When was the Eiffel Tower completed?",
    help="If provided, the app retrieves the most relevant document chunks first.",
)

if st.button("Analyze prediction", type="primary"):
    if not document.strip() or not prediction.strip():
        st.warning("Please provide both a source document and a prediction.")
    else:
        chunks = chunk_text(document)
        retrieved_chunks = retrieve_chunks(question, chunks) if question.strip() else chunks
        comparison_context = "\n\n".join(retrieved_chunks) or document
        result = analyze_prediction(comparison_context, prediction)
        score = result["hallucination_score"]

        st.subheader("Result")
        first, second, third = st.columns(3)
        first.metric("Hallucination estimate", f"{score}%")
        second.metric("Supported words", result["supported_count"])
        third.metric("Unsupported words", result["unsupported_count"])
        st.progress(int(score), text=score_label(score))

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
