from sklearn.naive_bayes import MultinomialNB


def create_model(random_state: int = 42):
    del random_state
    return MultinomialNB(alpha=0.3)