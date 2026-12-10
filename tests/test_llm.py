import json
import unittest
from unittest.mock import patch

from src.llm.ollama_client import generate


class MockResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return b'{"message":{"content":"A sample reply."}}'


class LLMClientTests(unittest.TestCase):
    @patch("src.llm.ollama_client.urlopen", return_value=MockResponse())
    def test_ollama_chat_request_is_non_streaming_and_has_separate_system_message(self, urlopen):
        result = generate("A safe request", "gemma3:1b")
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(result, "A sample reply.")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][1], {"role": "user", "content": "A safe request"})


if __name__ == "__main__":
    unittest.main()