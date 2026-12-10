from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DetectionResult:
    detector: str
    status: str
    label: Optional[str] = None
    confidence: Optional[float] = None
    findings: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    error: Optional[str] = None

    @property
    def malicious(self) -> bool:
        return self.status == "ok" and self.label == "malicious"