from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.preprocessing.text_cleaner import normalize_text


def normalize_documents(documents):
    return [normalize_text(document) for document in documents]


def build_feature_pipeline(classifier):
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    strip_accents="unicode",
                    sublinear_tf=True,
                    max_features=50000,
                ),
            ),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    strip_accents="unicode",
                    sublinear_tf=True,
                    max_features=50000,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("normalize", FunctionTransformer(normalize_documents, validate=False)),
            ("features", features),
            ("classifier", classifier),
        ]
    )