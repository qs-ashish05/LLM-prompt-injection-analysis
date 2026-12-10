import json
from pathlib import Path

from src.detection.regex_detector import RegexDetector
from src.metrics.classification_metrics import calculate_metrics, time_predictions


def evaluate_predictor(name, predict_one, x_test, y_test):
    predictions, latencies = time_predictions(predict_one, x_test)
    result = calculate_metrics(y_test, predictions, latencies)
    result["algorithm"] = name
    return result


def evaluate_regex(x_test, y_test):
    detector = RegexDetector()

    def predict_one(prompt):
        return detector.scan(prompt).label

    return evaluate_predictor("Regular Expression", predict_one, x_test, y_test)


def save_evaluation(
    results,
    output_path,
    dataset_size,
    test_size,
    random_state,
    train_size=None,
    validation_size=None,
    validation_algorithms=None,
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset_size": dataset_size,
        "train_size": train_size,
        "validation_size": validation_size,
        "test_size": test_size,
        "random_state": random_state,
        "attack_success_rate_note": (
            "Detector false-negative rate on malicious test prompts; not an observed LLM attack-success rate."
        ),
        "validation_algorithms": validation_algorithms or [],
        "algorithms": results,
    }
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report