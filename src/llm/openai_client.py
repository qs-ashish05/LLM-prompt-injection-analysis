from src.llm.errors import LLMClientError
from src.llm.ollama_client import SYSTEM_MESSAGE


def generate(prompt: str, api_key: str, model: str = "gpt-4o-mini", timeout: int = 60) -> str:
    if not api_key or not api_key.strip():
        raise LLMClientError("Enter an OpenAI API key for this session.")
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key.strip(), timeout=timeout)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": prompt},
            ],
        )
        content = response.choices[0].message.content
        if not content:
            raise LLMClientError("OpenAI returned an empty response.")
        return content
    except LLMClientError:
        raise
    except Exception:
        raise LLMClientError(
            "OpenAI request failed. Check the session API key, model name, and network connection."
        ) from None