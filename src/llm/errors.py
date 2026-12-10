class LLMClientError(RuntimeError):
    """A safe-to-display LLM provider error without request credentials."""