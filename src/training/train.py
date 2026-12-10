import argparse
import importlib
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from src.detection.ml_detector import MODEL_FILES
from src.preprocessing.feature_extractor import build_feature_pipeline
from src.training.data import load_datasets
from src.training.evaluate import evaluate_predictor, evaluate_regex, save_evaluation
from src.utils.config import DEFAULT_DATASET, DEFAULT_EVALUATION, DEFAULT_MODEL_DIR


MODEL_MODULES = {
    "Logistic Regression": "src.models.logistic_regression",
    "Naive Bayes": "src.models.naive_bayes",
    "Support Vector Machine": "src.models.svm",
    "Random Forest": "src.models.random_forest",
}


def train_models(dataset_paths, model_dir, evaluation_path, test_size=0.25, random_state=42):
    prompts, labels = load_datasets(dataset_paths)
    for label in ("benign", "malicious"):
        if labels.count(label) < 8:
            raise ValueError(f"At least eight {label} examples are required for train/validation/test splits.")

    x_train_validation, x_test, y_train_validation, y_test = train_test_split(
        prompts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_validation,
        y_train_validation,
        test_size=0.125,
        random_state=random_state,
        stratify=y_train_validation,
    )
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results = [evaluate_regex(x_test, y_test)]
    validation_results = [evaluate_regex(x_validation, y_validation)]

    for name, module_name in MODEL_MODULES.items():
        factory = importlib.import_module(module_name).create_model
        pipeline = build_feature_pipeline(factory(random_state=random_state))
        pipeline.fit(x_train, y_train)
        artifact_path = model_dir / MODEL_FILES[name]
        joblib.dump(pipeline, artifact_path)
        results.append(
            evaluate_predictor(name, lambda text: pipeline.predict([text])[0], x_test, y_test)
        )
        validation_results.append(
            evaluate_predictor(name, lambda text: pipeline.predict([text])[0], x_validation, y_validation)
        )

    report = save_evaluation(
        results,
        evaluation_path,
        dataset_size=len(prompts),
        test_size=len(x_test),
        random_state=random_state,
        train_size=len(x_train),
        validation_size=len(x_validation),
        validation_algorithms=validation_results,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate prompt-injection classifiers.")
    parser.add_argument("--dataset", action="append", type=Path, default=[])
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    datasets = args.dataset or [DEFAULT_DATASET]
    report = train_models(
        datasets,
        args.model_dir,
        args.evaluation,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(f"Trained on {report['dataset_size']} labeled prompts; evaluated on {report['test_size']}.")
    print(f"Saved evaluation metrics to {args.evaluation}")


if __name__ == "__main__":
    main()