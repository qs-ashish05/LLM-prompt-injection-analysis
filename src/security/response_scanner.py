from dataclasses import dataclass
from typing import Optional

from src.security.pii_detector import PIIDetector, PIIScanResult


RESPONSE_POLICIES = ("redact", "block", "allow")


@dataclass
class ResponseScan:
    scan: PIIScanResult
    policy: str
    final_response: Optional[str]
    blocked: bool


class ResponseScanner:
    def __init__(self, pii_detector=None):
        self.pii_detector = pii_detector or PIIDetector()

    def scan(self, response: str, policy: str = "redact") -> ResponseScan:
        policy = policy.lower()
        if policy not in RESPONSE_POLICIES:
            raise ValueError("Response policy must be redact, block, or allow.")
        result = self.pii_detector.scan(response)
        blocked = policy == "block" and result.detected
        if blocked:
            final_response = None
        elif policy == "redact" and result.detected:
            final_response = result.redacted_text
        else:
            final_response = response
        return ResponseScan(result, policy, final_response, blocked)