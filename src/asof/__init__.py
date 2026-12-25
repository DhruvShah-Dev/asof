"""AsOf: which version of a rule applied on a date, and what changed."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("ASOF_DATA", ROOT / "data"))

# Nothing about a user's documents may be sent to a tracing service.
for _k in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
    os.environ[_k] = "false"
os.environ["USE_HUB_KERNELS"] = "NO"  # transformers would otherwise download extra code when it loads a model
