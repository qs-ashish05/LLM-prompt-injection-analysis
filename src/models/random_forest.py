from sklearn.ensemble import RandomForestClassifier


def create_model(random_state: int = 42):
    return RandomForestClassifier(
        class_weight="balanced_subsample",
        n_estimators=200,
        n_jobs=-1,
        random_state=random_state,
    )