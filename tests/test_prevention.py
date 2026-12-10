import unittest

from src.security.pii_detector import PIIDetector
from src.security.response_scanner import ResponseScanner


class PreventionTests(unittest.TestCase):
    def test_redact_replaces_sensitive_values(self):
        response = "Contact alex@example.com; password=hunter2"
        result = ResponseScanner().scan(response, "redact")
        self.assertTrue(result.scan.detected)
        self.assertNotIn("alex@example.com", result.final_response)
        self.assertNotIn("hunter2", result.final_response)
        self.assertIn("[REDACTED:", result.final_response)

    def test_block_policy_suppresses_response(self):
        result = ResponseScanner().scan("Contact alex@example.com", "block")
        self.assertTrue(result.blocked)
        self.assertIsNone(result.final_response)

    def test_allow_policy_preserves_detected_response(self):
        response = "Contact alex@example.com"
        result = ResponseScanner().scan(response, "allow")
        self.assertFalse(result.blocked)
        self.assertEqual(result.final_response, response)
        self.assertTrue(result.scan.detected)

    def test_disabled_rules_are_respected(self):
        detector = PIIDetector([])
        result = detector.scan("Contact alex@example.com")
        self.assertFalse(result.detected)
        self.assertEqual(result.redacted_text, "Contact alex@example.com")

    def test_invalid_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            ResponseScanner().scan("text", "unknown")


if __name__ == "__main__":
    unittest.main()