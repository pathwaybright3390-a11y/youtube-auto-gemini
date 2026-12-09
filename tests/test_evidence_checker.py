import unittest

from src.evidence_checker import Evidence, check_evidence


class TestEvidenceChecker(unittest.TestCase):

    def test_no_evidence(self):
        result = check_evidence("Test claim", [])
        self.assertEqual(result["status"], "no_evidence")
        self.assertEqual(result["evidence_count"], 0)

    def test_valid_evidence(self):
        evidence = [
            Evidence(
                claim="Test claim",
                source_url="https://example.com",
                supporting_text="Supporting text"
            )
        ]
        result = check_evidence("Test claim", evidence)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["evidence_count"], 1)


if __name__ == "__main__":
    unittest.main()
