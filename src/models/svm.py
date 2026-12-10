from sklearn.svm import SVC


def create_model(random_state: int = 42):
    return SVC(
        class_weight="balanced",
        kernel="linear",
        probability=True,
        random_state=random_state,
    )