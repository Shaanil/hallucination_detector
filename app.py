import streamlit as st

from hallucination_detector import analyze_prediction, score_label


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

if st.button("Analyze prediction", type="primary"):
    if not document.strip() or not prediction.strip():
        st.warning("Please provide both a source document and a prediction.")
    else:
        result = analyze_prediction(document, prediction)
        score = result["hallucination_score"]

        st.subheader("Result")
        first, second, third = st.columns(3)
        first.metric("Hallucination estimate", f"{score}%")
        second.metric("Supported words", result["supported_count"])
        third.metric("Unsupported words", result["unsupported_count"])
        st.progress(int(score), text=score_label(score))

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
