"""Runnable entry point for pattern 02 — Query Rewriting.

The implementation lives in `src/arag/patterns/rewriting.py` — read that file.
This one exists only so you can run the pattern directly:

    python patterns/02_query_rewrite.py                       # all teaching questions
    python patterns/02_query_rewrite.py "your question here"  # one question
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arag.patterns.rewriting import main  # noqa: E402

if __name__ == "__main__":
    main()
