from src.utils.failure_detector import FailureDetector


def test_empty_retrieval_scores_produce_insufficient_evidence_status():
    result = FailureDetector().detect("packet loss", [], {"root_cause": "interference", "confidence": 0.9})

    assert result["status"] == "uncertain"
    assert "no_retrieval_evidence" in result["issues"]
