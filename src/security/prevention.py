from src.detection.detection_pipeline import PipelineResult
from src.security.response_scanner import ResponseScan, ResponseScanner


def should_block_prompt(result: PipelineResult) -> bool:
    """Block suspicious, empty, or incomplete detector results by default."""
    return result.blocked


def scan_and_enforce_response(response: str, policy: str = "redact") -> ResponseScan:
    return ResponseScanner().scan(response, policy)