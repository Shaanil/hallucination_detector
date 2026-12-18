import unittest

from hallucination_detector import analyze_prediction, score_label, tokenize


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


if __name__ == "__main__":
    unittest.main()
