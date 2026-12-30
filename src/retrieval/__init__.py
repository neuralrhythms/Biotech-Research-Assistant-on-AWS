"""
Retrieval package for the Biomedical Research Assistant.

Exports the core hybrid retrieval components used by sub-agents to query
OpenSearch Serverless with vector k-NN, BM25, reciprocal rank fusion, and
Bedrock Rerank.
"""

from .hybrid_retrieval import (
    Citation,
    Document,
    HybridRetriever,
    MetadataFilter,
    to_citation,
)

__all__ = [
    "Citation",
    "Document",
    "HybridRetriever",
    "MetadataFilter",
    "to_citation",
]
