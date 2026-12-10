"""Retrieval over the Corpus (brief R14-R16).

`search(conn, query, state=..., k=..., embedder=...)` returns ranked `SearchResult`s:
exact typed citations first, then pieces fused from full-text and vector search, with a
small preference for recent Opinions and higher courts. Only the selected Covered State's
Authorities and federal ones apply (R15); `state=None` searches federal Statutes and
Regulations only. Importing this package loads no embedding model.
"""

from lawyer_bot.retrieval.core import DEFAULT_K, Retriever, search
from lawyer_bot.retrieval.models import SearchResult
from lawyer_bot.retrieval.query import COVERED_STATES, QueryError

__all__ = ["COVERED_STATES", "DEFAULT_K", "QueryError", "Retriever", "SearchResult", "search"]
