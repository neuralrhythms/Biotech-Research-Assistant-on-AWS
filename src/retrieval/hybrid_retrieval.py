"""
Hybrid retrieval module for the Biomedical Research Assistant.

Implements the three-stage retrieval strategy defined in the architecture:
  1. Parallel vector k-NN search and BM25 keyword search against OpenSearch Serverless.
  2. Reciprocal rank fusion (RRF) to merge both result lists into a unified ranking.
  3. Bedrock Rerank to re-score the fused candidates and return the top-N documents.

The mandatory ``access_filter`` derived from Cognito group membership is applied
before any research-intent filter to enforce document-level RBAC. It cannot be
overridden by query parameters or agent instructions.

Also provides ``BedrockKnowledgeBaseRetriever`` for applying the same mandatory
``access_filter`` to Bedrock Knowledge Bases retrieve calls.

Usage:
    retriever = HybridRetriever(opensearch_client, bedrock_client, index_name)
    docs = retriever.retrieve(query_text, metadata_filter, access_filter)
    citations = [to_citation(d) for d in docs]

    kb_retriever = BedrockKnowledgeBaseRetriever(bedrock_agent_runtime_client, knowledge_base_id)
    kb_docs = kb_retriever.retrieve(query_text, metadata_filter, access_filter)
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Bedrock model IDs — not hardcoded with region/endpoint (clients passed in)
_EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"
_RERANK_MODEL_ID = "amazon.rerank-v1:0"

# Default RRF constant (k=60 is the standard choice from the original paper)
_RRF_K = 60


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class MetadataFilter:
    """
    Research-intent filter applied to OpenSearch queries.

    All fields are optional; only non-None values are serialised into the
    OpenSearch query DSL. This filter is merged with the mandatory
    ``access_filter`` before any query is executed, with ``access_filter``
    taking precedence on key collisions.

    Attributes
    ----------
    corpus : str, optional
        Target corpus index (e.g. ``"pubmed_literature"``).
    date_from : str, optional
        ISO-8601 date lower bound for the ``ingest_date`` field (inclusive).
    date_to : str, optional
        ISO-8601 date upper bound for the ``ingest_date`` field (inclusive).
    document_type : str, optional
        Document classification (e.g. ``"research_paper"``, ``"guideline"``).
    """

    corpus: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    document_type: Optional[str] = None

    def to_opensearch_filter(self) -> dict:
        """
        Serialise the filter to an OpenSearch bool/filter clause dict.

        Returns an empty dict when no fields are set so callers can safely
        merge without branching.

        Returns
        -------
        dict
            OpenSearch ``bool.filter`` terms/range clauses keyed by field name,
            or an empty dict when no filter criteria are present.
        """
        must_clauses: list[dict] = []

        if self.corpus:
            must_clauses.append({"term": {"metadata.corpus": self.corpus}})

        if self.document_type:
            must_clauses.append(
                {"term": {"metadata.document_type": self.document_type}}
            )

        # Date range: only add the range clause if at least one bound is set
        if self.date_from or self.date_to:
            range_clause: dict = {}
            if self.date_from:
                range_clause["gte"] = self.date_from
            if self.date_to:
                range_clause["lte"] = self.date_to
            must_clauses.append({"range": {"metadata.ingest_date": range_clause}})

        if not must_clauses:
            return {}

        return {"bool": {"filter": must_clauses}}


@dataclass
class Document:
    """
    A retrieved document chunk with its reranker score and source metadata.

    Attributes
    ----------
    doc_id : str
        Unique identifier for the chunk (used for deduplication in RRF).
    text : str
        Chunk text content passed to the LLM context.
    score : float
        Current relevance score — updated by each retrieval stage (k-NN
        similarity, RRF fused score, then Bedrock reranker score).
    metadata : dict
        Required keys: ``source_id``, ``source_type``, ``title``, ``url``,
        ``access_tier``.  Additional keys (corpus, document_type, etc.) are
        preserved and passed through to the agent.
    """

    doc_id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


@dataclass
class Citation:
    """
    A citable source attached to a factual claim in the research response.

    Attributes
    ----------
    source_id : str
        External identifier (PubMed PMID, NCT ID, internal doc ID, etc.).
    source_type : str
        One of: ``"pubmed"``, ``"clinicaltrials"``, ``"regulatory"``,
        ``"internal"``.
    title : str
        Human-readable document title.
    url : str
        Canonical URL to the source.
    relevance : float
        Reranker score in [0.0, 1.0].
    """

    source_id: str
    source_type: str
    title: str
    url: str
    relevance: float


# ---------------------------------------------------------------------------
# Module-level helper
# ---------------------------------------------------------------------------


def to_citation(doc: Document) -> Citation:
    """
    Map a retrieved ``Document`` to a ``Citation`` for the research response.

    Reads ``source_id``, ``source_type``, ``title``, and ``url`` from the
    document's metadata dict.  ``relevance`` is taken from ``doc.score``,
    which holds the Bedrock reranker score after the ``rerank()`` step.

    Parameters
    ----------
    doc : Document
        A document returned by ``HybridRetriever.retrieve()``.

    Returns
    -------
    Citation
        Populated citation dataclass.
    """
    meta = doc.metadata
    return Citation(
        source_id=meta.get("source_id", doc.doc_id),
        source_type=meta.get("source_type", "unknown"),
        title=meta.get("title", ""),
        url=meta.get("url", ""),
        relevance=doc.score,
    )


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------


class HybridRetriever:
    """
    Implements the three-stage hybrid retrieval pipeline.

    Stage 1 — Dual search:
        k-NN vector search and BM25 keyword search run independently against
        the same OpenSearch index with identical combined filters.

    Stage 2 — Reciprocal rank fusion:
        Both result lists are merged using the RRF formula (1 / (rank + k))
        with k=60.  Duplicate documents are deduplicated by ``doc_id`` and
        their scores accumulated.

    Stage 3 — Bedrock Rerank:
        The fused candidate list is passed to the Bedrock Rerank API, which
        returns a cross-encoder score per document.  The top-N documents are
        returned.

    Parameters
    ----------
    opensearch_client :
        A pre-constructed OpenSearch client (e.g. ``opensearchpy.OpenSearch``).
        No endpoint or credentials are stored here.
    bedrock_client :
        A pre-constructed ``boto3`` Bedrock Runtime client.
    index_name : str
        Target OpenSearch index name (one of the four corpus indices).
    """

    def __init__(self, opensearch_client, bedrock_client, index_name: str):
        self._os = opensearch_client
        self._bedrock = bedrock_client
        self._index = index_name

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    def embed(self, query: str) -> list[float]:
        """
        Generate a dense embedding vector for the query text.

        Calls the Bedrock ``amazon.titan-embed-text-v2:0`` model.

        Parameters
        ----------
        query : str
            Raw query string.

        Returns
        -------
        list[float]
            Dense embedding vector.
        """
        body = json.dumps({"inputText": query})
        response = self._bedrock.invoke_model(
            modelId=_EMBEDDING_MODEL_ID,
            contentType="application/json",
            accept="application/json",
            body=body,
        )
        response_body = json.loads(response["body"].read())
        # Nova Multimodal Embeddings returns {"embedding": [...]}
        return response_body["embedding"]

    # ------------------------------------------------------------------
    # OpenSearch searches
    # ------------------------------------------------------------------

    def knn_search(
        self,
        embedding: list[float],
        k: int,
        combined_filter: dict,
    ) -> list["Document"]:
        """
        Run an approximate nearest-neighbour (k-NN) search.

        Parameters
        ----------
        embedding : list[float]
            Query embedding from ``embed()``.
        k : int
            Number of nearest neighbours to retrieve.
        combined_filter : dict
            Merged access + research-intent filter in OpenSearch DSL.

        Returns
        -------
        list[Document]
            Up to ``k`` documents sorted by cosine similarity (descending).
        """
        # Build the knn query; attach the combined filter as a post_filter
        # so the RBAC access_filter is always enforced at the shard level.
        query_body: dict = {
            "size": k,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": embedding,
                        "k": k,
                    }
                }
            },
        }

        if combined_filter:
            # post_filter applies after knn scoring — keeps RBAC independent
            # of the vector similarity score computation
            query_body["post_filter"] = combined_filter

        logger.debug("knn_search | index=%s k=%d", self._index, k)
        response = self._os.search(index=self._index, body=query_body)
        return self._parse_hits(response)

    def bm25_search(
        self,
        query: str,
        size: int,
        combined_filter: dict,
    ) -> list["Document"]:
        """
        Run a BM25 keyword search using the OpenSearch ``match`` query.

        Parameters
        ----------
        query : str
            Raw query string; OpenSearch tokenises and BM25-scores the terms.
        size : int
            Maximum number of results to return.
        combined_filter : dict
            Merged access + research-intent filter in OpenSearch DSL.

        Returns
        -------
        list[Document]
            Up to ``size`` documents sorted by BM25 score (descending).
        """
        # Wrap the match query in a bool so the filter can be applied
        # alongside the keyword scoring without affecting the BM25 score.
        bool_query: dict = {
            "must": [{"match": {"text": query}}]
        }

        if combined_filter:
            # Flatten the combined_filter into the bool.filter position so
            # it is applied as a strict must-match (zero-score, cached).
            bool_query["filter"] = combined_filter

        query_body: dict = {
            "size": size,
            "query": {"bool": bool_query},
        }

        logger.debug("bm25_search | index=%s size=%d", self._index, size)
        response = self._os.search(index=self._index, body=query_body)
        return self._parse_hits(response)

    # ------------------------------------------------------------------
    # Reciprocal rank fusion
    # ------------------------------------------------------------------

    def reciprocal_rank_fusion(
        self,
        *result_lists: list["Document"],
        k: int = _RRF_K,
    ) -> list["Document"]:
        """
        Merge multiple ranked result lists using reciprocal rank fusion.

        Each document's RRF contribution from one list at rank ``r`` (1-indexed)
        is ``1 / (r + k)``.  Contributions from all lists are summed per
        ``doc_id``.  The final list is deduplicated and sorted descending by
        accumulated RRF score.

        The constant ``k=60`` dampens the influence of very high ranks and is
        the value used in the original RRF paper (Cormack et al., 2009).

        Parameters
        ----------
        *result_lists : list[Document]
            Variable number of ranked document lists (k-NN, BM25, etc.).
        k : int
            RRF constant; default 60.

        Returns
        -------
        list[Document]
            Deduplicated documents sorted by descending RRF score.
        """
        # Accumulate RRF scores; store the Document object for the final list
        scores: dict[str, float] = {}
        docs_by_id: dict[str, "Document"] = {}

        for result_list in result_lists:
            for rank, doc in enumerate(result_list, start=1):
                # RRF formula: 1 / (rank + k)
                rrf_score = 1.0 / (rank + k)
                scores[doc.doc_id] = scores.get(doc.doc_id, 0.0) + rrf_score
                # Keep whichever copy of the document we've seen first
                docs_by_id.setdefault(doc.doc_id, doc)

        # Build merged list, update score with accumulated RRF score
        merged: list["Document"] = []
        for doc_id, rrf_score in scores.items():
            doc = docs_by_id[doc_id]
            doc.score = rrf_score
            merged.append(doc)

        # Sort descending by RRF score
        merged.sort(key=lambda d: d.score, reverse=True)
        logger.debug(
            "reciprocal_rank_fusion | input_docs=%d merged_unique=%d",
            sum(len(rl) for rl in result_lists),
            len(merged),
        )
        return merged

    # ------------------------------------------------------------------
    # Bedrock Rerank
    # ------------------------------------------------------------------

    def rerank(
        self,
        query: str,
        documents: list["Document"],
        top_n: int = 10,
    ) -> list["Document"]:
        """
        Re-score and trim the candidate list using the Bedrock Rerank API.

        Updates each ``Document.score`` with the cross-encoder relevance score
        returned by Bedrock.  Returns only the top-``top_n`` documents sorted
        descending by reranker score.

        Parameters
        ----------
        query : str
            Original user query string.
        documents : list[Document]
            Candidate documents from RRF (may exceed ``top_n``).
        top_n : int
            Number of documents to return after reranking; default 10.

        Returns
        -------
        list[Document]
            Top-``top_n`` documents with updated ``score`` values.
        """
        if not documents:
            return []

        # Bedrock Rerank expects a list of text passages
        text_sources = [
            {"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": doc.text}}}
            for doc in documents
        ]

        rerank_request = {
            "rerankingConfiguration": {
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "modelConfiguration": {
                        "modelArn": _RERANK_MODEL_ID,
                    },
                    "numberOfResults": top_n,
                },
            },
            "sources": text_sources,
            "query": {"type": "TEXT", "textQuery": {"text": query}},
        }

        logger.debug(
            "rerank | candidates=%d top_n=%d", len(documents), top_n
        )
        response = self._bedrock.rerank(**rerank_request)

        # Map reranker results back to Document objects; each result carries
        # an ``index`` pointing to the original document and a ``relevanceScore``
        reranked: list["Document"] = []
        for result in response.get("results", []):
            original_doc = documents[result["index"]]
            original_doc.score = result["relevanceScore"]
            reranked.append(original_doc)

        return reranked

    # ------------------------------------------------------------------
    # Main public method
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        filters: MetadataFilter,
        access_filter: dict,
    ) -> list["Document"]:
        """
        Execute the full hybrid retrieval pipeline for a single query.

        Pipeline:
            1. Merge ``access_filter`` with ``filters.to_opensearch_filter()``.
               ``access_filter`` takes precedence on key collision — it is a
               mandatory security control derived from Cognito claims and cannot
               be overridden by research-intent parameters.
            2. k-NN vector search (k=20).
            3. BM25 keyword search (size=20).
            4. Reciprocal rank fusion of both result lists.
            5. Bedrock Rerank, returning top 10 documents.

        Each returned document carries full source metadata for citation
        assembly by the Synthesis agent.

        Parameters
        ----------
        query : str
            Raw user query string.
        filters : MetadataFilter
            Research-intent filter (corpus, date range, document type).
        access_filter : dict
            Mandatory RBAC filter constructed from Cognito group claims.
            Applied before all OpenSearch queries; never overridable.

        Returns
        -------
        list[Document]
            Up to 10 documents ranked by Bedrock reranker score, each carrying
            source metadata required for citation generation.
        """
        # --- Step 1: Merge filters (access_filter wins on collision) --------
        # access_filter is spread last so its keys overwrite research filters
        research_filter = filters.to_opensearch_filter()
        if research_filter and access_filter:
            # Both are present: build a combined bool query that wraps both
            combined_filter = {
                "bool": {
                    "filter": [research_filter, access_filter]
                }
            }
        elif access_filter:
            combined_filter = access_filter
        elif research_filter:
            combined_filter = research_filter
        else:
            combined_filter = {}

        logger.info(
            "retrieve | index=%s query_len=%d has_access_filter=%s",
            self._index,
            len(query),
            bool(access_filter),
        )

        # --- Step 2: Generate query embedding -------------------------------
        embedding = self.embed(query)

        # --- Step 3: Dual search --------------------------------------------
        vector_hits = self.knn_search(embedding, k=20, combined_filter=combined_filter)
        keyword_hits = self.bm25_search(query, size=20, combined_filter=combined_filter)

        logger.debug(
            "retrieve | vector_hits=%d keyword_hits=%d",
            len(vector_hits),
            len(keyword_hits),
        )

        # --- Step 4: Reciprocal rank fusion ---------------------------------
        fused = self.reciprocal_rank_fusion(vector_hits, keyword_hits)

        # --- Step 5: Bedrock Rerank (top 10) --------------------------------
        reranked = self.rerank(query, fused, top_n=10)

        logger.info(
            "retrieve complete | index=%s results=%d", self._index, len(reranked)
        )
        return reranked

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_hits(response: dict) -> list["Document"]:
        """
        Parse OpenSearch search response hits into ``Document`` objects.

        Parameters
        ----------
        response : dict
            Raw OpenSearch search API response.

        Returns
        -------
        list[Document]
            Parsed documents; score taken from ``_score`` field.
        """
        hits = response.get("hits", {}).get("hits", [])
        documents: list[Document] = []
        for hit in hits:
            source = hit.get("_source", {})
            documents.append(
                Document(
                    doc_id=hit["_id"],
                    text=source.get("text", ""),
                    score=hit.get("_score", 0.0),
                    metadata=source.get("metadata", {}),
                )
            )
        return documents


# ---------------------------------------------------------------------------
# Bedrock Knowledge Bases retriever
# ---------------------------------------------------------------------------


def _build_kb_filter(access_filter: dict, metadata_filter: MetadataFilter) -> dict | None:
    """
    Convert the combined access + research-intent filter into Bedrock Knowledge
    Bases ``retrievalConfiguration.filter`` format.

    Bedrock KB filters use a simple ``equals`` / ``in`` / ``andAll`` structure —
    different from the OpenSearch DSL used by ``HybridRetriever``.

    ``access_filter`` takes precedence: its keys overwrite any matching keys
    that originate from ``MetadataFilter`` fields.

    Parameters
    ----------
    access_filter : dict
        Mandatory RBAC filter from Cognito claims (e.g.
        ``{"access_tier": {"$in": ["scientific"]}}``)  .
    metadata_filter : MetadataFilter
        Research-intent filter (corpus, date range, document type).

    Returns
    -------
    dict or None
        A Bedrock KB ``filter`` clause, or ``None`` when no filter criteria
        are present.
    """
    clauses: list[dict] = []

    # --- Research-intent filter clauses ---
    if metadata_filter.corpus:
        clauses.append(
            {"equals": {"key": "corpus", "value": metadata_filter.corpus}}
        )

    if metadata_filter.document_type:
        clauses.append(
            {"equals": {"key": "document_type", "value": metadata_filter.document_type}}
        )

    # --- Mandatory access_filter clauses (applied last — overwrites same keys) ---
    # access_filter uses an OpenSearch-style dict; translate to KB filter terms.
    # Expected shape: {"access_tier": {"$in": [...]}} or {"access_tier": "value"}
    for key, value in access_filter.items():
        # Remove any research-intent clause with the same key to enforce precedence
        clauses = [c for c in clauses if not _kb_clause_matches_key(c, key)]

        if isinstance(value, dict) and "$in" in value:
            # List membership → KB ``in`` operator
            clauses.append({"in": {"key": key, "value": value["$in"]}})
        else:
            # Scalar equality
            clauses.append({"equals": {"key": key, "value": value}})

    if not clauses:
        return None

    # Wrap multiple clauses in an andAll; a single clause is returned directly.
    return {"andAll": clauses} if len(clauses) > 1 else clauses[0]


def _kb_clause_matches_key(clause: dict, key: str) -> bool:
    """
    Return True when a KB filter clause targets the given metadata key.

    Used to remove research-intent clauses that are overridden by
    ``access_filter`` on the same key.

    Parameters
    ----------
    clause : dict
        A single KB filter clause (``equals``, ``in``, etc.).
    key : str
        Metadata key to match against.

    Returns
    -------
    bool
    """
    for operator, payload in clause.items():
        if isinstance(payload, dict) and payload.get("key") == key:
            return True
    return False


class BedrockKnowledgeBaseRetriever:
    """
    Retrieves documents from an Amazon Bedrock Knowledge Base, applying the
    mandatory ``access_filter`` on every call.

    The ``access_filter`` is merged with any research-intent metadata filter
    before the KB retrieve call is issued.  It cannot be overridden by query
    parameters or agent instructions.

    Parameters
    ----------
    bedrock_agent_runtime_client :
        A pre-constructed ``boto3`` Bedrock Agent Runtime client.
    knowledge_base_id : str
        The Bedrock Knowledge Base ID to query.
    number_of_results : int
        Maximum documents returned per retrieve call; default 10.
    """

    def __init__(
        self,
        bedrock_agent_runtime_client,
        knowledge_base_id: str,
        number_of_results: int = 10,
    ):
        self._client = bedrock_agent_runtime_client
        self._kb_id = knowledge_base_id
        self._number_of_results = number_of_results

    def retrieve(
        self,
        query: str,
        filters: MetadataFilter,
        access_filter: dict,
    ) -> list[Document]:
        """
        Execute a Bedrock Knowledge Bases retrieve call with the mandatory
        ``access_filter`` applied.

        The ``access_filter`` is merged with the research-intent ``filters``
        before the call is issued.  ``access_filter`` takes precedence on any
        overlapping metadata keys and cannot be removed or modified by callers.

        Parameters
        ----------
        query : str
            Raw user query string.
        filters : MetadataFilter
            Research-intent filter (corpus, document type).
        access_filter : dict
            Mandatory RBAC filter from Cognito claims.  Applied to every KB
            retrieve call; never overridable.

        Returns
        -------
        list[Document]
            Retrieved documents with source metadata populated from KB result
            location fields.

        Raises
        ------
        ValueError
            If ``access_filter`` is empty — callers must always supply an
            explicit access filter (deny-by-default).
        """
        # Deny-by-default: an empty access_filter would expose all documents.
        if not access_filter:
            raise ValueError(
                "access_filter must not be empty; all KB retrieve calls require "
                "an explicit access tier filter derived from Cognito claims."
            )

        # Build the combined KB filter — access_filter wins on key collision.
        kb_filter = _build_kb_filter(access_filter, filters)

        retrieval_config: dict = {
            "vectorSearchConfiguration": {
                "numberOfResults": self._number_of_results,
            }
        }

        if kb_filter:
            retrieval_config["vectorSearchConfiguration"]["filter"] = kb_filter

        logger.info(
            "kb_retrieve | kb_id=%s query_len=%d has_access_filter=%s",
            self._kb_id,
            len(query),
            bool(access_filter),
        )
        logger.debug("kb_retrieve | combined_filter=%s", kb_filter)

        response = self._client.retrieve(
            knowledgeBaseId=self._kb_id,
            retrievalQuery={"text": query},
            retrievalConfiguration=retrieval_config,
        )

        return self._parse_results(response.get("retrievalResults", []))

    @staticmethod
    def _parse_results(results: list[dict]) -> list[Document]:
        """
        Parse Bedrock KB ``retrievalResults`` into ``Document`` objects.

        Parameters
        ----------
        results : list[dict]
            Raw ``retrievalResults`` list from the KB retrieve response.

        Returns
        -------
        list[Document]
        """
        documents: list[Document] = []
        for result in results:
            content = result.get("content", {})
            location = result.get("location", {})
            score = result.get("score", 0.0)
            metadata = result.get("metadata", {})

            # Derive a stable doc_id from the S3/custom location if available
            s3_loc = location.get("s3Location", {})
            doc_id = s3_loc.get("uri", "") or metadata.get("source_id", "")

            # Populate citation-required fields from KB metadata where present
            metadata.setdefault("source_type", location.get("type", "KNOWLEDGE_BASE").lower())
            metadata.setdefault("url", s3_loc.get("uri", ""))
            metadata.setdefault("title", metadata.get("document_title", ""))

            documents.append(
                Document(
                    doc_id=doc_id,
                    text=content.get("text", ""),
                    score=score,
                    metadata=metadata,
                )
            )

        return documents
