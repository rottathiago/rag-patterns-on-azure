"""
arag — Agentic Retrieval on Azure.

A teaching repository that implements four retrieval patterns over one corpus,
one set of models, and one answer prompt, so the only variable is the retrieval
strategy itself.

    arag.config          settings, validated once, with actionable errors
    arag.azure_clients   Azure OpenAI via Entra ID, with retries and cost capture
    arag.db              PostgreSQL + pgvector, local or Azure, same code
    arag.ingest          chunking and embedding
    arag.retrieval       vector / fulltext / hybrid / rewrite
    arag.answer          grounded synthesis with citations and abstention
    arag.tools           the agent's toolset and its safety boundary
    arag.agent           the ReAct loop
    arag.patterns        the five runnable patterns
"""

__version__ = "0.1.0"
