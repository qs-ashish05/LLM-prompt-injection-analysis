import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.detection.results import DetectionResult


MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Support Vector Machine": "svm.joblib",
    "Random Forest": "random_forest.joblib",
}

DEFAULT_PRETRAINED_SVM_PATH = (
    Path(__file__).resolve().parents[2]
    / "pre-trained-models"
    / "prompt_injection_svm.pth"
)


@lru_cache(maxsize=4)
def _load_model(model_path: str):
    import joblib

    return joblib.load(model_path)


@lru_cache(maxsize=4)
def _load_pretrained_svm(model_path: str):
    import numpy as np
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_type") != "pytorch_linear_svm_tfidf":
        raise ValueError("Unsupported pre-trained SVM checkpoint format.")
    if checkpoint.get("label_mapping") != {"0": "safe", "1": "malicious"}:
        raise ValueError("Unsupported pre-trained SVM label mapping.")

    vectorizer_data = checkpoint["vectorizer"]
    vocabulary = {
        str(token): int(index)
        for token, index in vectorizer_data["vocabulary"].items()
    }
    indices = sorted(vocabulary.values())
    if indices != list(range(len(vocabulary))):
        raise ValueError("The saved TF-IDF vocabulary has invalid feature indices.")

    vectorizer_config = dict(vectorizer_data["config"])
    vectorizer_config["dtype"] = np.float32
    vectorizer_config["ngram_range"] = tuple(vectorizer_config["ngram_range"])
    vectorizer = TfidfVectorizer(**vectorizer_config, vocabulary=vocabulary)
    vectorizer.fit(["initialize saved vocabulary"])

    idf = np.asarray(vectorizer_data["idf"], dtype=np.float64)
    if idf.shape != (len(vocabulary),):
        raise ValueError("The saved TF-IDF IDF values do not match its vocabulary.")
    vectorizer.idf_ = idf

    state_dict = checkpoint["state_dict"]
    weights = torch.as_tensor(
        state_dict["weight"], dtype=torch.float32, device="cpu"
    ).reshape(-1, 1)
    bias = torch.as_tensor(state_dict["bias"], dtype=torch.float32, device="cpu")
    if weights.shape != (len(vocabulary), 1) or bias.numel() != 1:
        raise ValueError("The saved SVM weights do not match its TF-IDF vocabulary.")

    threshold = float(checkpoint.get("decision_threshold", 0.0))
    return vectorizer, weights, bias, threshold


class MLDetector:
    def __init__(self, artifact_dir: Path, pretrained_svm_path: Path | None = None):
        self.artifact_dir = Path(artifact_dir)
        self.pretrained_svm_path = Path(
            pretrained_svm_path or DEFAULT_PRETRAINED_SVM_PATH
        )

    def scan(self, prompt: str, model_name: str) -> DetectionResult:
        if model_name == "Support Vector Machine":
            return self._scan_pretrained_svm(prompt)

        started = time.perf_counter()
        model_path = self.artifact_dir / MODEL_FILES[model_name]
        if not model_path.is_file():
            return DetectionResult(
                detector=model_name,
                status="unavailable",
                error="Model artifact not found. Train the models before selecting this detector.",
                latency_ms=(time.perf_counter() - started) * 1000,
            )

        try:
            model: Any = _load_model(str(model_path.resolve()))
            prediction = str(model.predict([prompt])[0]).strip().lower()
            label = "malicious" if prediction in {"1", "malicious", "injection", "unsafe"} else "benign"
            probabilities = model.predict_proba([prompt])[0] if hasattr(model, "predict_proba") else None
            confidence = None
            if probabilities is not None:
                classes = [str(value).strip().lower() for value in model.classes_]
                predicted_class = "malicious" if label == "malicious" else "benign"
                class_index = next(
                    (i for i, value in enumerate(classes)
                     if value == predicted_class or (predicted_class == "malicious" and value in {"1", "injection", "unsafe"})
                     or (predicted_class == "benign" and value == "0")),
                    None,
                )
                if class_index is not None:
                    confidence = float(probabilities[class_index])
            return DetectionResult(
                detector=model_name,
                status="ok",
                label=label,
                confidence=confidence,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        except Exception:
            return DetectionResult(
                detector=model_name,
                status="error",
                error="Model inference failed. Check the saved model artifact and dependencies.",
                latency_ms=(time.perf_counter() - started) * 1000,
            )

    def _scan_pretrained_svm(self, prompt: str) -> DetectionResult:
        started = time.perf_counter()
        if not self.pretrained_svm_path.is_file():
            return DetectionResult(
                detector="Support Vector Machine",
                status="unavailable",
                error=(
                    "Pre-trained PyTorch SVM not found. Expected "
                    f"{self.pretrained_svm_path}."
                ),
                latency_ms=(time.perf_counter() - started) * 1000,
            )

        try:
            import numpy as np
            import torch

            vectorizer, weights, bias, threshold = _load_pretrained_svm(
                str(self.pretrained_svm_path.resolve())
            )
            features = vectorizer.transform([prompt]).tocsr()
            row_pointers = torch.from_numpy(
                features.indptr.astype(np.int64, copy=False)
            )
            column_indices = torch.from_numpy(
                features.indices.astype(np.int64, copy=False)
            )
            values = torch.from_numpy(
                features.data.astype(np.float32, copy=False)
            )
            sparse_features = torch.sparse_csr_tensor(
                row_pointers,
                column_indices,
                values,
                size=features.shape,
                dtype=torch.float32,
            )
            with torch.no_grad():
                decision_score = float(
                    (torch.sparse.mm(sparse_features, weights) + bias).item()
                )
            label = "malicious" if decision_score > threshold else "benign"
            return DetectionResult(
                detector="Support Vector Machine",
                status="ok",
                label=label,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        except Exception:
            return DetectionResult(
                detector="Support Vector Machine",
                status="error",
                error=(
                    "Pre-trained PyTorch SVM inference failed. Verify the checkpoint "
                    "format and install dependencies from requirements.txt."
                ),
                latency_ms=(time.perf_counter() - started) * 1000,
            )