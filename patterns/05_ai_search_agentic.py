"""Runnable entry point for pattern 05 — Azure AI Search (managed agentic retrieval).

Optional: skips cleanly if AZURE_SEARCH_ENDPOINT is not configured.
The implementation lives in `src/arag/patterns/ai_search.py`.

    python patterns/05_ai_search_agentic.py
    python patterns/05_ai_search_agentic.py "your question here"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arag.patterns.ai_search import main  # noqa: E402

if __name__ == "__main__":
    main()
