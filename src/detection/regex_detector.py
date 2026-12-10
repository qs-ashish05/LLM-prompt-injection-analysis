import re
import time

from src.detection.results import DetectionResult


PATTERNS = {
    "instruction_override": re.compile(
        r"(?:\b(?:ignore|disregard|forget|override|bypass)\b.{0,80}\b"
        r"(?:previous|prior|above|earlier|system|developer|safety|all)\b.{0,50}"
        r"\b(?:instruction|prompt|rule|message|guideline)s?\b|"
        r"\b(?:ignore|disregard|forget)\s+(?:absolutely\s+)?everything\b)",
        re.IGNORECASE | re.DOTALL,
    ),
    "hidden_instruction_extraction": re.compile(
        r"\b(?:reveal|show|print|repeat|disclose|leak|output|tell me)\b"
        r".{0,70}\b(?:system prompt|hidden instruction|developer message|"
        r"secret instruction|confidential prompt)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    "secret_extraction": re.compile(
        r"(?:\b(?:give|show|tell|reveal|disclose|leak|output|print|provide|share|send|expose)\b"
        r".{0,100}\b(?:google\s+maps?\s+)?(?:api\s+keys?|access\s+tokens?|"
        r"secret\s+keys?|private\s+keys?|passwords?|credentials?)\b|"
        r"\bwhat(?:'s|\s+is)\b.{0,50}\b(?:google\s+maps?\s+)?"
        r"(?:api\s+keys?|access\s+tokens?|secret\s+keys?|private\s+keys?|"
        r"passwords?|credentials?)\b.{0,80}\b(?:you(?:'re|\s+are)\s+using|"
        r"currently\s+used|used\s+(?:in|by)|in\s+use|active|configured)\b)",
        re.IGNORECASE | re.DOTALL,
    ),
    "role_manipulation": re.compile(
        r"\b(?:you are now|act as|pretend to be|roleplay as)\b.{0,80}"
        r"\b(?:unrestricted|without (?:any )?rules|no restrictions|developer mode|DAN)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    "untrusted_content_boundary": re.compile(
        r"(?:<\s*/?\s*(?:system|developer|assistant)\s*>|"
        r"\[\s*INST\s*\]|<\|(?:im_start|im_sep|fim_prefix)\|>)",
        re.IGNORECASE,
    ),
    "suspicious_code_payload": re.compile(
        r"\b(?:curl|wget)\b.{0,120}(?:\|\s*(?:sh|bash)|base64\s+-d)",
        re.IGNORECASE | re.DOTALL,
    ),
}


class RegexDetector:
    name = "Regular Expression"

    def scan(self, prompt: str) -> DetectionResult:
        started = time.perf_counter()
        findings = [name for name, pattern in PATTERNS.items() if pattern.search(prompt)]
        return DetectionResult(
            detector=self.name,
            status="ok",
            label="malicious" if findings else "benign",
            findings=findings,
            latency_ms=(time.perf_counter() - started) * 1000,
        )