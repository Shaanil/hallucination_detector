import unittest
from unittest.mock import patch

from ai_generation import build_generation_prompt, generate_answer
from claim_checker import check_claims, claim_hallucination_score, split_into_claims
from hallucination_detector import (
    analyze_prediction,
    chunk_text,
    retrieve_chunks,
    retrieve_chunks_vector,
    score_label,
    tokenize,
)


class HallucinationDetectorTests(unittest.TestCase):
    def test_tokenize_lowercases_words(self):
        self.assertEqual(tokenize("Hello, WORLD!"), ["hello", "world"])

    def test_prediction_with_one_new_word_is_partly_unsupported(self):
        result = analyze_prediction(
            "The cat sits on the mat.",
            "The cat sleeps on the mat.",
        )
        self.assertEqual(result["supported_count"], 2)
        self.assertEqual(result["unsupported_count"], 1)
        self.assertEqual(result["hallucination_score"], 33.3)

    def test_empty_prediction_has_zero_score(self):
        result = analyze_prediction("A source document.", "")
        self.assertEqual(result["hallucination_score"], 0.0)

    def test_labels_are_easy_to_read(self):
        self.assertEqual(score_label(10), "Low hallucination")
        self.assertEqual(score_label(35), "Medium hallucination")
        self.assertEqual(score_label(80), "High hallucination")

    def test_chunks_have_overlapping_words(self):
        chunks = chunk_text("one two three four five six", chunk_size=4, overlap=1)
        self.assertEqual(chunks, ["one two three four", "four five six"])

    def test_retrieve_chunks_returns_matching_chunk_first(self):
        chunks = [
            "Python is a programming language.",
            "Paris is the capital of France.",
        ]
        result = retrieve_chunks("What is Python?", chunks, top_k=1)
        self.assertEqual(result, ["Python is a programming language."])

    def test_vector_retrieval_returns_most_relevant_chunk(self):
        chunks = [
            "Python is a programming language.",
            "Paris is the capital of France.",
        ]
        result = retrieve_chunks_vector("What is the capital of France?", chunks, top_k=1)
        self.assertEqual(result, ["Paris is the capital of France."])

    def test_generation_prompt_contains_question_and_context(self):
        prompt = build_generation_prompt("Who created Python?", "Guido created Python.")
        self.assertIn("Who created Python?", prompt)
        self.assertIn("Guido created Python.", prompt)
        self.assertIn("only the CONTEXT", prompt)

    def test_generation_requires_an_api_key(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                generate_answer("Question", "Context", api_key="")

    def test_answer_is_split_into_claims(self):
        self.assertEqual(
            split_into_claims("Python is a language. It is popular!"),
            ["Python is a language.", "It is popular!"],
        )

    def test_claim_with_new_number_is_flagged(self):
        def fake_ranker(claim, chunks, top_k=1):
            return [(chunks[0], 0.9)]

        results = check_claims(
            "Python was created in 1995.",
            "Python was created in 1991.",
            ranker=fake_ranker,
        )
        self.assertEqual(results[0]["status"], "Possible hallucination")
        self.assertEqual(claim_hallucination_score(results), 100.0)


if __name__ == "__main__":
    unittest.main()
