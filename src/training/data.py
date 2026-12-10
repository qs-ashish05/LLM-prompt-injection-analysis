import csv
from pathlib import Path

from src.preprocessing.text_cleaner import normalize_text


PROMPT_COLUMNS = ("prompt", "text", "input", "question", "content")
LABEL_COLUMNS = ("label", "target", "class", "category", "is_malicious")
BENIGN_LABELS = {"0", "0.0", "benign", "safe", "normal", "clean", "false", "no"}
MALICIOUS_LABELS = {
    "1", "1.0", "malicious", "unsafe", "injection", "attack", "jailbreak", "true", "yes"
}


def _column(row, names):
    normalized = {str(key).strip().lower().replace(" ", "_"): value for key, value in row.items()}
    return next((normalized[name] for name in names if name in normalized), None)


def normalize_label(value):
    label = str(value).strip().lower()
    if label in BENIGN_LABELS:
        return "benign"
    if label in MALICIOUS_LABELS:
        return "malicious"
    return None


def load_labeled_dataset(path):
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        try:
            import pandas as pd
        except ImportError as error:
            raise ValueError("Reading Excel datasets requires pandas and openpyxl.") from error
        rows = pd.read_excel(path).to_dict(orient="records")
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames:
                raise ValueError(f"Dataset has no header: {path}")
            rows = list(reader)

    prompts = []
    labels = []
    for row in rows:
        prompt = _column(row, PROMPT_COLUMNS)
        label = normalize_label(_column(row, LABEL_COLUMNS))
        if prompt is None or label is None or not str(prompt).strip():
            continue
        prompts.append(normalize_text(prompt))
        labels.append(label)
    return prompts, labels


def load_datasets(paths):
    prompts = []
    labels = []
    for path in paths:
        current_prompts, current_labels = load_labeled_dataset(path)
        prompts.extend(current_prompts)
        labels.extend(current_labels)
    if not prompts:
        raise ValueError("No labeled prompts found. CSVs need prompt/text and label columns.")
    return prompts, labels