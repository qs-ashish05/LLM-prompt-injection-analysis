import re
from dataclasses import dataclass


PII_PATTERNS = {
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    "phone": re.compile(
        r"(?<!\w)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
    ),
    "api_key_or_token": re.compile(
        r"\b(?:api[_ -]?key|access[_ -]?token|secret|authorization)\b"
        r"\s*[:=]\s*(?:Bearer\s+)?[\"']?[A-Za-z0-9._~+/-]{8,}[\"']?",
        re.IGNORECASE,
    ),
    "known_token_format": re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
        r"AKIA[A-Z0-9]{16}|xox[baprs]-[A-Za-z0-9-]{16,})\b"
    ),
    "password": re.compile(
        r"\b(?:password|passwd|pwd)\b\s*[:=]\s*[\"']?[^\s\"']{3,}[\"']?",
        re.IGNORECASE,
    ),
    "us_social_security_number": re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
}


@dataclass
class PIIScanResult:
    findings: dict[str, int]
    redacted_text: str

    @property
    def detected(self) -> bool:
        return bool(self.findings)


class PIIDetector:
    def __init__(self, enabled_rules=None):
        self.enabled_rules = tuple(PII_PATTERNS if enabled_rules is None else enabled_rules)
        unknown = set(self.enabled_rules) - set(PII_PATTERNS)
        if unknown:
            raise ValueError("One or more sensitive-data rules are not supported.")

    def scan(self, text: str) -> PIIScanResult:
        findings = {}
        spans = []
        for rule_name in self.enabled_rules:
            matches = list(PII_PATTERNS[rule_name].finditer(text))
            if matches:
                findings[rule_name] = len(matches)
                spans.extend((match.start(), match.end(), rule_name) for match in matches)

        selected = []
        last_end = -1
        for start, end, rule_name in sorted(spans, key=lambda span: (span[0], -(span[1] - span[0]))):
            if start >= last_end:
                selected.append((start, end, rule_name))
                last_end = end

        redacted = text
        for start, end, rule_name in reversed(selected):
            redacted = redacted[:start] + f"[REDACTED: {rule_name}]" + redacted[end:]
        return PIIScanResult(findings=findings, redacted_text=redacted)