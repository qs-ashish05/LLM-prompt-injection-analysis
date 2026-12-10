from time import perf_counter


def calculate_metrics(y_true, y_pred, latencies_ms=None):
    labels = ["benign", "malicious"]
    counts = {(actual, predicted): 0 for actual in labels for predicted in labels}
    for actual, predicted in zip(y_true, y_pred):
        counts[(str(actual), str(predicted))] += 1

    tn = counts[("benign", "benign")]
    fp = counts[("benign", "malicious")]
    fn = counts[("malicious", "benign")]
    tp = counts[("malicious", "malicious")]
    total = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    mean_latency = sum(latencies_ms or []) / len(latencies_ms) if latencies_ms else 0.0

    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
        "attack_success_rate": fn / (fn + tp) if fn + tp else 0.0,
        "detection_latency_ms": mean_latency,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "confusion_matrix_labels": labels,
        "sample_count": total,
    }


def time_predictions(predict_one, samples):
    predictions = []
    latencies = []
    for sample in samples:
        started = perf_counter()
        predictions.append(predict_one(sample))
        latencies.append((perf_counter() - started) * 1000)
    return predictions, latencies