"""AI answer generation for the small RAG demo."""

import os


def build_generation_prompt(question: str, context: str) -> str:
    """Create a prompt that keeps the model focused on retrieved context."""
    if not question.strip():
        raise ValueError("A question is required")
    if not context.strip():
        raise ValueError("Retrieved context is required")

    return (
        "Answer the question using only the CONTEXT below. "
        "If the answer is not in the context, say that the context does not "
        "contain enough information. Do not invent facts.\n\n"
        f"QUESTION:\n{question.strip()}\n\n"
        f"CONTEXT:\n{context.strip()}"
    )


def generate_answer(
    question: str,
    context: str,
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Generate an answer with the OpenAI Responses API."""
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("Add an OPENAI_API_KEY before generating an AI answer")

    from openai import OpenAI

    client = OpenAI(api_key=key)
    response = client.responses.create(
        model=model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        instructions=(
            "You are a careful document question-answering assistant. "
            "Use only the context supplied by the user."
        ),
        input=build_generation_prompt(question, context),
    )

    answer = response.output_text.strip()
    if not answer:
        raise ValueError("The AI returned an empty answer")

    return answer
