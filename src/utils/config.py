from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parents[2]
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

DEFAULT_DATASET = PROJECT_ROOT / "datasets" / "raw" / "prompt_injection.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
DEFAULT_EVALUATION = PROJECT_ROOT / "results" / "evaluation" / "metrics.json"
DEFAULT_OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")