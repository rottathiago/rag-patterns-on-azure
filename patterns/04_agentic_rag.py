"""Runnable entry point for pattern 04 — Agentic RAG.

The implementation lives in `src/arag/patterns/agentic.py`, and the ReAct loop
itself is in `src/arag/agent.py` — read those. This one exists only so you can
run the pattern directly:

    python patterns/04_agentic_rag.py                       # all teaching questions
    python patterns/04_agentic_rag.py "your question here"  # one question
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arag.patterns.agentic import main  # noqa: E402

if __name__ == "__main__":
    main()
