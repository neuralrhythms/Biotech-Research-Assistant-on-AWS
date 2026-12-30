"""
Literature sub-agent for the Biomedical Research Assistant.

Retrieves peer-reviewed biomedical literature from three sources:

1. **PubMed E-utilities MCP server** — MEDLINE/PubMed abstracts and metadata
   via the ``pubmed-mcp`` server registered in the internal VPC.
2. **arXiv MCP server** — preprints from the life-sciences and biomedical
   subject categories via the ``arxiv-mcp`` server.
3. **Bedrock Knowledge Base** (``pubmed_literature`` corpus) — previously
   ingested and embedded PubMed documents retrieved via hybrid vector + BM25
   search with Bedrock Rerank.

The agent uses Nova Pro via the internal LiteLLM gateway (model alias
``orchestrator``) in line with the design specification for the Literature
sub-agent.

Security contract
-----------------
``mandatory_access_filter`` is forwarded unmodified to every retrieval call.
The ``BedrockKnowledgeBaseRetriever`` enforces deny-by-default: an empty
access filter raises a ``ValueError`` before any KB call is issued.

Design ref: Sub-Agents — Literature
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import boto3
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from strands import Agent
from strands.models import LiteLLMModel
from strands.tools.mcp import MCPClient

from src.agents.base_sub_agent import SubAgentBase
from src.models import ResearchQuery
from src.retrieval.hybrid_retrieval import BedrockKnowledgeBaseRetriever, MetadataFilter

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a biomedical literature specialist with deep expertise in PubMed and arXiv.

Your role is to retrieve and synthesise peer-reviewed literature (PubMed) and
preprints (arXiv) relevant to the research query.

**Output format — strict JSON only, no prose:**
{
  "findings": [
    {
      "source": "<pubmed|arxiv>",
      "source_id": "<PMID_or_arXiv_ID>",
      "title": "<article_title>",
      "authors": ["<author_name>", ...],
      "year": <year_int_or_null>,
      "url": "<canonical_url>",
      "abstract": "<abstract_or_summary>",
      "relevance": "<high|medium|low>"
    },
    ...
  ],
  "passages": ["<relevant_text_passage>", ...]
}

**Rules:**
1. Include only articles directly relevant to the research query.
2. ``source`` must be exactly ``"pubmed"`` or ``"arxiv"``.
3. ``passages`` must contain the key text passages for downstream NER extraction.
4. Return only valid JSON — no markdown fences, no explanatory text.
"""


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def _litellm_base_url() -> str:
    """Return the internal ALB base URL for the LiteLLM gateway."""
    url = os.environ.get("LITELLM_BASE_URL", "http://litellm-alb.internal:4000")
    return url.rstrip("/")


def _pubmed_kb_id() -> str:
    """Return the Bedrock Knowledge Base ID for the pubmed_literature corpus."""
    return os.environ.get("PUBMED_KB_ID", "")


def _pubmed_mcp_url() -> str:
    """Return the PubMed E-utilities MCP server endpoint URL."""
    return os.environ.get("PUBMED_MCP_URL", "http://pubmed-mcp.internal:8080/sse")


def _arxiv_mcp_url() -> str:
    """Return the arXiv MCP server endpoint URL."""
    return os.environ.get("ARXIV_MCP_URL", "http://arxiv-mcp.internal:8080/sse")


# ---------------------------------------------------------------------------
# Strands agent factory
# ---------------------------------------------------------------------------


def _build_strands_agent(
    pubmed_mcp_client: MCPClient,
    arxiv_mcp_client: MCPClient,
) -> Agent:
    """
    Construct a Strands Agent backed by Nova Pro via the LiteLLM gateway.

    The model alias ``orchestrator`` routes to
    ``bedrock/amazon.nova-pro-v1:0`` as defined in the LiteLLM config.yaml.
    PubMed and arXiv tools are registered from their respective MCPClients.

    Parameters
    ----------
    pubmed_mcp_client : MCPClient
        Pre-constructed MCP client connected to the PubMed E-utilities server.
    arxiv_mcp_client : MCPClient
        Pre-constructed MCP client connected to the arXiv MCP server.

    Returns
    -------
    Agent
        Strands agent with the orchestrator model and both MCP tool sets.
    """
    model = LiteLLMModel(
        model_id="orchestrator",
        base_url=_litellm_base_url(),
    )
    # Collect tools from both MCP clients; duplicates resolved by tool name
    tools = [*pubmed_mcp_client.tools(), *arxiv_mcp_client.tools()]
    return Agent(
        model=model,
        system_prompt=_SYSTEM_PROMPT,
        tools=tools,
    )


# ---------------------------------------------------------------------------
# Sub-agent implementation
# ---------------------------------------------------------------------------


class LiteratureAgent(SubAgentBase):
    """
    Literature sub-agent.

    Retrieves peer-reviewed literature from PubMed (via MCP), arXiv (via MCP),
    and the ``pubmed_literature`` Bedrock Knowledge Base.  Uses Nova Pro (via
    LiteLLM alias ``orchestrator``) for inference.

    The ``mandatory_access_filter`` is forwarded unmodified to every KB
    retrieve call.  PubMed and arXiv are public sources and do not require an
    access filter, but the filter is echoed in the return payload for the
    orchestrator to audit.
    """

    def __init__(self) -> None:
        # Lazy-instantiate clients: avoids connecting at module load time in
        # environments where the ALB or MCP servers are not reachable.
        self._strands_agent: Agent | None = None
        self._kb_retriever: BedrockKnowledgeBaseRetriever | None = None
        self._pubmed_mcp_client: MCPClient | None = None
        self._arxiv_mcp_client: MCPClient | None = None

    @property
    def agent_id(self) -> str:
        return "literature"

    # ------------------------------------------------------------------
    # Lazy accessors
    # ------------------------------------------------------------------

    @property
    def _pubmed_mcp(self) -> MCPClient:
        """Return (or create) the PubMed E-utilities MCP client."""
        if self._pubmed_mcp_client is None:
            self._pubmed_mcp_client = MCPClient(
                lambda: __import__("mcp").client.sse.sse_client(
                    url=_pubmed_mcp_url()
                )
            )
        return self._pubmed_mcp_client

    @property
    def _arxiv_mcp(self) -> MCPClient:
        """Return (or create) the arXiv MCP client."""
        if self._arxiv_mcp_client is None:
            self._arxiv_mcp_client = MCPClient(
                lambda: __import__("mcp").client.sse.sse_client(
                    url=_arxiv_mcp_url()
                )
            )
        return self._arxiv_mcp_client

    @property
    def _agent(self) -> Agent:
        """Return (or create) the Strands agent backed by PubMed and arXiv tools."""
        if self._strands_agent is None:
            self._strands_agent = _build_strands_agent(
                self._pubmed_mcp, self._arxiv_mcp
            )
        return self._strands_agent

    @property
    def _kb(self) -> BedrockKnowledgeBaseRetriever:
        """Return (or create) the Bedrock Knowledge Base retriever."""
        if self._kb_retriever is None:
            bedrock_client = boto3.client("bedrock-agent-runtime")
            self._kb_retriever = BedrockKnowledgeBaseRetriever(
                bedrock_agent_runtime_client=bedrock_client,
                knowledge_base_id=_pubmed_kb_id(),
            )
        return self._kb_retriever

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def _run(
        self,
        query: ResearchQuery,
        mandatory_access_filter: dict,
        prior_results: list[dict],
    ) -> dict:
        """
        Retrieve literature from PubMed, arXiv, and the Bedrock KB.

        Execution order:
        1. Query the ``pubmed_literature`` Bedrock Knowledge Base with the
           mandatory access filter applied (deny-by-default enforced by
           ``BedrockKnowledgeBaseRetriever``).
        2. Invoke the Strands agent (Nova Pro + PubMed MCP + arXiv MCP tools)
           to search live PubMed and arXiv for relevant articles.
        3. Merge KB passages and MCP findings into the structured response.

        Parameters
        ----------
        query : ResearchQuery
            The research query.
        mandatory_access_filter : dict
            SECURITY FIELD — forwarded unmodified to every KB retrieve call.
            Never merged, overridden, or discarded.
        prior_results : list[dict]
            Structured outputs from upstream sub-agents; not used for
            retrieval but provided as context to the Strands agent.

        Returns
        -------
        dict
            ``agent_id``                — "literature"
            ``passages``                — merged text passages for NER extraction
            ``kb_documents``            — KB result metadata list
            ``mcp_findings``            — parsed PubMed/arXiv findings list
            ``mandatory_access_filter`` — echoed back for orchestrator audit
        """
        # ------------------------------------------------------------------
        # 1. Bedrock Knowledge Base retrieval (pubmed_literature corpus)
        # ------------------------------------------------------------------
        logger.info(
            "LiteratureAgent: querying pubmed_literature KB for query_id=%s",
            query.query_id,
        )

        research_filter = MetadataFilter(corpus="pubmed_literature")

        kb_documents = self._kb.retrieve(
            query=query.text,
            filters=research_filter,
            # SECURITY: mandatory_access_filter passed unmodified
            access_filter=mandatory_access_filter,
        )

        kb_passages: list[str] = [doc.text for doc in kb_documents if doc.text.strip()]
        kb_metadata: list[dict] = [doc.metadata for doc in kb_documents]

        logger.info(
            "LiteratureAgent: KB returned %d documents (%d non-empty passages)",
            len(kb_documents),
            len(kb_passages),
        )

        # ------------------------------------------------------------------
        # 2. Live retrieval via PubMed and arXiv MCP servers
        # ------------------------------------------------------------------
        logger.info(
            "LiteratureAgent: querying PubMed/arXiv MCP for query_id=%s",
            query.query_id,
        )

        prior_context = _summarise_prior_results(prior_results)
        mcp_prompt = (
            f"Research query: {query.text}\n\n"
            f"{prior_context}"
            f"Using the PubMed and arXiv tools available, search for peer-reviewed "
            f"articles and preprints relevant to the research query above. "
            f"Return your findings in the specified JSON format."
        )

        mcp_response = self._agent(mcp_prompt)
        raw_mcp_text: str = str(mcp_response)

        mcp_findings, mcp_passages = _parse_agent_response(raw_mcp_text)

        logger.info(
            "LiteratureAgent: MCP agent returned %d findings",
            len(mcp_findings),
        )

        # ------------------------------------------------------------------
        # 3. Merge passages from all sources
        # ------------------------------------------------------------------
        all_passages = kb_passages + mcp_passages

        return {
            "agent_id": self.agent_id,
            "passages": all_passages,
            "kb_documents": kb_metadata,
            "mcp_findings": mcp_findings,
            # SECURITY: access filter echoed so orchestrator can audit it
            "mandatory_access_filter": mandatory_access_filter,
        }


# ---------------------------------------------------------------------------
# Response parsing helpers
# ---------------------------------------------------------------------------


def _parse_agent_response(raw_response: str) -> tuple[list[dict], list[str]]:
    """
    Parse the Strands agent JSON response into findings and passages.

    Returns empty lists if parsing fails (logs a warning without raising).

    Parameters
    ----------
    raw_response : str
        Raw string output from the Strands agent.

    Returns
    -------
    tuple[list[dict], list[str]]
        (findings, passages) — both empty on parse failure.
    """
    try:
        payload = json.loads(raw_response)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning(
            "LiteratureAgent: failed to parse agent response as JSON: %s", exc
        )
        return [], []

    findings: list[dict] = payload.get("findings", [])
    passages: list[str] = [
        p for p in payload.get("passages", []) if isinstance(p, str) and p.strip()
    ]
    return findings, passages


def _summarise_prior_results(prior_results: list[dict]) -> str:
    """
    Build a brief context string from prior sub-agent results.

    Extracts up to three passages from each prior result to give the
    MCP agent background context without overloading the prompt.

    Parameters
    ----------
    prior_results : list[dict]
        Structured outputs from upstream sub-agents.

    Returns
    -------
    str
        A formatted context block, or an empty string when no prior results
        are available.
    """
    if not prior_results:
        return ""

    lines: list[str] = ["Prior findings from upstream agents:\n"]
    for result in prior_results:
        agent_id = result.get("agent_id", "unknown")
        passages = result.get("passages", [])[:3]  # limit context size
        if passages:
            lines.append(f"[{agent_id}]")
            lines.extend(f"  - {p[:200]}" for p in passages)

    return "\n".join(lines) + "\n\n"


# ---------------------------------------------------------------------------
# AgentCore registration — entry point for Bedrock AgentCore runtime
# ---------------------------------------------------------------------------

# This block executes only when AgentCore runs the module as the entrypoint.
# Import guards prevent accidental execution during unit tests or orchestrator
# imports.
if __name__ == "__main__":
    _app = BedrockAgentCoreApp()
    _literature_agent = LiteratureAgent()

    @_app.entrypoint
    def invoke(payload: dict) -> dict:
        """
        AgentCore invocation entrypoint.

        Receives the JSON payload from AgentCore, constructs a ``ResearchQuery``
        from the ``query`` key, and delegates to ``LiteratureAgent.invoke()``.

        Parameters
        ----------
        payload : dict
            Expected keys:
            - ``query`` (dict)               — serialised ``ResearchQuery`` fields
            - ``prior_results`` (list[dict]) — upstream sub-agent results (optional)

        Returns
        -------
        dict
            Structured result from the Literature sub-agent.
        """
        from src.models import ResearchQuery as _ResearchQuery

        query_data: dict = payload.get("query", {})
        prior_results: list[dict] = payload.get("prior_results", [])

        research_query = _ResearchQuery(**query_data)
        return _literature_agent.invoke(
            query=research_query,
            prior_results=prior_results,
        )

    _app.run()
