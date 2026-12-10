import unicodedata


def normalize_text(text: str) -> str:
    """Normalize Unicode and whitespace without removing instruction meaning."""
    return " ".join(unicodedata.normalize("NFKC", str(text)).split())