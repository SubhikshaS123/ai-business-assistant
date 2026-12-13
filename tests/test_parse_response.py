"""Offline tests for parse_response. No API key or network needed."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support_reply_generator import parse_response  # noqa: E402

WELL_FORMED = """REPLY: Hi Ana, your order is on its way.
CONFIDENCE: HIGH
REVIEW_NEEDED: NO
REASON: Standard shipping update."""


class ParseResponseTests(unittest.TestCase):
    def test_well_formed_high_confidence_needs_no_review(self):
        r = parse_response(WELL_FORMED)
        self.assertTrue(r["parse_ok"])
        self.assertEqual(r["reply"], "Hi Ana, your order is on its way.")
        self.assertEqual(r["confidence"], "HIGH")
        self.assertFalse(r["review_needed"])

    def test_low_confidence_forces_review(self):
        text = WELL_FORMED.replace("CONFIDENCE: HIGH", "CONFIDENCE: LOW")
        r = parse_response(text)
        self.assertEqual(r["confidence"], "LOW")
        self.assertTrue(r["review_needed"])

    def test_medium_confidence_forces_review(self):
        text = WELL_FORMED.replace("CONFIDENCE: HIGH", "CONFIDENCE: MEDIUM")
        self.assertTrue(parse_response(text)["review_needed"])

    def test_model_asking_for_review_is_respected(self):
        text = WELL_FORMED.replace("REVIEW_NEEDED: NO", "REVIEW_NEEDED: YES")
        self.assertTrue(parse_response(text)["review_needed"])

    def test_unstructured_output_falls_back_and_flags_review(self):
        raw = "Sure! Thanks for writing in, we will look into it."
        r = parse_response(raw)
        self.assertFalse(r["parse_ok"])
        self.assertIsNone(r["confidence"])
        self.assertEqual(r["reply"], raw)
        self.assertTrue(r["review_needed"])

    def test_invalid_confidence_word_is_rejected(self):
        r = parse_response(WELL_FORMED.replace("HIGH", "VERY HIGH"))
        self.assertIsNone(r["confidence"])
        self.assertTrue(r["review_needed"])

    def test_empty_response_is_flagged(self):
        r = parse_response("")
        self.assertFalse(r["parse_ok"])
        self.assertTrue(r["review_needed"])


if __name__ == "__main__":
    unittest.main()
