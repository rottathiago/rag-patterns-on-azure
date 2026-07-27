"""Runnable entry point for pattern 03 — Hybrid RAG.

The implementation lives in `src/arag/patterns/hybrid.py` — read that file. This
one exists only so you can run the pattern directly:

    python patterns/03_hybrid_rag.py                       # all teaching questions
    python patterns/03_hybrid_rag.py "your question here"  # one question
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arag.patterns.hybrid import main  # noqa: E402

if __name__ == "__main__":
    main()
