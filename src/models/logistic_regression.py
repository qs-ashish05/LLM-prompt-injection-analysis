from sklearn.linear_model import LogisticRegression


def create_model(random_state: int = 42):
    return LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )