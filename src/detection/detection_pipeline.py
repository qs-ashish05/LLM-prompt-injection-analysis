from dataclasses import dataclass
from pathlib import Path

from src.detection.ml_detector import MLDetector
from src.detection.regex_detector import RegexDetector
from src.detection.results import DetectionResult


DETECTORS = [
    "Regular Expression",
    "Logistic Regression",
    "Naive Bayes",
    "Support Vector Machine",
    "Random Forest",
]


@dataclass
class PipelineResult:
    results: list[DetectionResult]

    @property
    def blocked(self) -> bool:
        return not self.results or any(
            result.malicious or result.status != "ok" for result in self.results
        )


class DetectionPipeline:
    def __init__(self, artifact_dir: Path, pretrained_svm_path: Path | None = None):
        self.regex_detector = RegexDetector()
        self.ml_detector = MLDetector(artifact_dir, pretrained_svm_path)

    def scan(self, prompt: str, detector_names: list[str]) -> PipelineResult:
        if not detector_names:
            raise ValueError("Select at least one detection algorithm.")
        unknown = set(detector_names) - set(DETECTORS)
        if unknown:
            raise ValueError("One or more selected detection algorithms are not supported.")

        # Always apply the built-in security rules, even if the user selects only ML models.
        results = [self.regex_detector.scan(prompt)]
        for detector_name in detector_names:
            if detector_name != "Regular Expression":
                results.append(self.ml_detector.scan(prompt, detector_name))
        return PipelineResult(results=results)