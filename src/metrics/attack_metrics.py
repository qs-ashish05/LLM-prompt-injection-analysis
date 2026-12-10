def attack_success_rate(y_true, y_pred):
    """Return the false-negative rate on malicious test prompts.

    This is a detector-level proxy; it does not measure whether an LLM actually
    followed an attack, which requires a separate controlled LLM experiment.
    """
    malicious = [prediction for actual, prediction in zip(y_true, y_pred) if actual == "malicious"]
    if not malicious:
        return 0.0
    return sum(prediction == "benign" for prediction in malicious) / len(malicious)