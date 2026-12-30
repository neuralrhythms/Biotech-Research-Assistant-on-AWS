"""
Regulatory sub-agent for the Biomedical Research Assistant.

Retrieves regulatory guidance documents (FDA, EMA, ICH guidelines) from the
``regulatory_docs`` Bedrock Knowledge Base and compound/target data from the
ChEMBL MCP server.  Uses Nova 2 Lite via the internal LiteLLM gateway (model
alias ``lightweight``).

Security contract
-----------------
``mandatory_access_filter`` is forwarded unmodified to every retrieval call.
The Bedrock Knowledge Base retriever enforces deny-by-default: an empty
access filter raises a ``ValueError`` before any KB call is issued.

Design ref: Sub-Agents — Regulatory
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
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
You are a regulatory affairs expert specialising in biomedical and pharmaceutical research.

Your role is to retrieve and interpret regulatory guidance documents (FDA, EMA, ICH guidelines)
and compound/target regulatory information from ChEMBL relevant to the research query.

**Output format — strict JSON only, no prose:**
{
  "findings": [
    {
      "source": "<regulatory_body_or_chembl>",
      "document_title": "<title>",
      "summary": "<brief_regulatory_finding>",
      "relevance": "<high|medium|low>"
    },
    ...
  ],
  "passages": ["<verbatim_or_paraphrased_passage>", ...]
}

**Rules:**
1. Include only findings directly relevant to the query.
2. `source` must name the regulatory body (FDA, EMA, ICH) or "ChEMBL".
3. `passages` must contain the raw text passages for downstream NER extraction.
4. Return only valid JSON — no markdown fences, no explanatory text.
"""

# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def _litellm_base_url() -> str:
    """Return the internal ALB base URL for the LiteLLM gateway."""
    url = os.environ.get("LITELLM_BASE_URL", "http://litellm-alb.internal:4000")
    return url.rstrip("/")


def _regulatory_kb_id() -> str:
    """Return the Bedrock Knowledge Base ID for the regulatory_docs corpus."""
    return os.environ.get("REGULATORY_KB_ID", "")


def _chembl_mcp_url() -> str:
    """Return the ChEMBL MCP server endpoint URL."""
    return os.environ.get("CHEMBL_MCP_URL", "http://chembl-mcp.internal:8080/sse")


# ---------------------------------------------------------------------------
# Strands agent factory
# ---------------------------------------------------------------------------


def _build_strands_agent(chembl_mcp_client: MCPClient) -> Agent:
    """
    Construct a Strands Agent backed by Nova 2 Lite via LiteLLM.

    The model alias ``lightweight`` routes to
    ``bedrock/amazon.nova-2-lite-v1:0`` as defined in the LiteLLM config.yaml.
    ChEMBL tools are registered via the MCPClient.

    Parameters
    ----------
    chembl_mcp_client : MCPClient
        Pre-constructed MCP client connected to the ChEMBL MCP server.

    Returns
    -------
    Agent
        Strands agent with the lightweight model and ChEMBL MCP tools.
    """
    model = LiteLLMModel(
        model_id="lightweight",
        base_url=_litellm_base_url(),
    )
    return Agent(
        model=model,
        system_prompt=_SYSTEM_PROMPT,
        tools=chembl_mcp_client.tools(),
    )


# ---------------------------------------------------------------------------
# Sub-agent implementation
# ---------------------------------------------------------------------------


class RegulatoryAgent(SubAgentBase):
    """
    Regulatory sub-agent.

    Retrieves regulatory guidance documents from the ``regulatory_docs``
    Bedrock Knowledge Base and compound/target data from the ChEMBL MCP server.
    Uses Nova 2 Lite (via LiteLLM alias ``lightweight``) for inference.

    The ``mandatory_access_filter`` is forwarded unmodified to every KB
    retrieve call.  ChEMBL is a public database and does not require an
    access filter, but the filter is echoed in the return payload for the
    orchestrator to audit.
    """

    def __init__(self) -> None:
        # Lazy-instantiate clients to avoid connecting at module load time
        # in environments where the ALB or MCP server is not reachable.
        self._strands_agent: Agent | None = None
        self._kb_retriever: BedrockKnowledgeBaseRetriever | None = None
        self._mcp_client: MCPClient | None = None

    @property
    def agent_id(self) -> str:
        return "regulatory"

    # ------------------------------------------------------------------
    # Lazy accessors
    # ------------------------------------------------------------------

    @property
    def _mcp(self) -> MCPClient:
        """Return (or create) the ChEMBL MCP client."""
        if self._mcp_client is None:
            self._mcp_client = MCPClient(
                lambda: __import__("mcp").client.sse.sse_client(
                    url=_chembl_mcp_url()
                )
            )
        return self._mcp_client

    @property
    def _agent(self) -> Agent:
        """Return (or create) the Strands agent backed by ChEMBL MCP tools."""
        if self._strands_agent is None:
            self._strands_agent = _build_strands_agent(self._mcp)
        return self._strands_agent

    @property
    def _kb(self) -> BedrockKnowledgeBaseRetriever:
        """Return (or create) the Bedrock Knowledge Base retriever."""
        if self._kb_retriever is None:
            bedrock_client = boto3.client("bedrock-agent-runtime")
            self._kb_retriever = BedrockKnowledgeBaseRetriever(
                bedrock_agent_runtime_client=bedrock_client,
                knowledge_base_id=_regulatory_kb_id(),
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
        Retrieve regulatory documents and compound data for the research query.

        Execution order:
        1. Query the ``regulatory_docs`` Bedrock Knowledge Base with the
           mandatory access filter applied (deny-by-default enforced by
           ``BedrockKnowledgeBaseRetriever``).
        2. Invoke the Strands agent (Nova 2 Lite + ChEMBL MCP tools) to
           retrieve ChEMBL compound/target data relevant to the query.
        3. Merge KB passages and ChEMBL findings into the structured response.

        Parameters
        ----------
        query : ResearchQuery
            The research query.
        mandatory_access_filter : dict
            SECURITY FIELD — forwarded unmodified to every KB retrieve call.
            Never merged, overridden, or discarded.
        prior_results : list[dict]
            Structured outputs from upstream sub-agents; not used for
            retrieval but made available for context enrichment.

        Returns
        -------
        dict
            ``agent_id``                — "regulatory"
            ``passages``                — text passages for NER extraction
            ``kb_documents``            — KB result metadata list
            ``chembl_findings``         — parsed ChEMBL findings list
            ``mandatory_access_filter`` — echoed back for orchestrator audit
        """
        # ------------------------------------------------------------------
        # 1. Bedrock Knowledge Base retrieval (regulatory_docs corpus)
        # ------------------------------------------------------------------
        logger.info(
            "RegulatoryAgent: querying regulatory_docs KB for query_id=%s",
            query.query_id,
        )

        # Corpus filter targets only the regulatory_docs index
        research_filter = MetadataFilter(corpus="regulatory_docs")

        kb_documents = self._kb.retrieve(
            query=query.text,
            filters=research_filter,
            # SECURITY: mandatory_access_filter passed unmodified
            access_filter=mandatory_access_filter,
        )

        # Extract text passages for downstream NER extraction
        kb_passages: list[str] = [doc.text for doc in kb_documents if doc.text.strip()]
        kb_metadata: list[dict] = [doc.metadata for doc in kb_documents]

        logger.info(
            "RegulatoryAgent: KB returned %d documents (%d non-empty passages)",
            len(kb_documents),
            len(kb_passages),
        )

        # ------------------------------------------------------------------
        # 2. ChEMBL MCP retrieval via Strands agent
        # ------------------------------------------------------------------
        logger.info(
            "RegulatoryAgent: querying ChEMBL MCP for query_id=%s",
            query.query_id,
        )

        # Provide context from KB passages and prior results to the agent
        prior_context = _summarise_prior_results(prior_results)
        chembl_prompt = (
            f"Research query: {query.text}\n\n"
            f"{prior_context}"
            f"Using the ChEMBL tools available, retrieve compound and target "
            f"regulatory information relevant to the research query above. "
            f"Return your findings in the specified JSON format."
        )

        chembl_response = self._agent(chembl_prompt)
        raw_chembl_text: str = str(chembl_response)

        # Parse ChEMBL findings from the agent response
        chembl_findings, chembl_passages = _parse_agent_response(raw_chembl_text)

        logger.info(
            "RegulatoryAgent: ChEMBL agent returned %d findings",
            len(chembl_findings),
        )

        # ------------------------------------------------------------------
        # 3. Merge passages from both sources
        # ------------------------------------------------------------------
        all_passages = kb_passages + chembl_passages

        return {
            "agent_id": self.agent_id,
            "passages": all_passages,
            "kb_documents": kb_metadata,
            "chembl_findings": chembl_findings,
            # SECURITY: access filter echoed so orchestrator can audit it
            "mandatory_access_filter": mandatory_access_filter,
        }


# ---------------------------------------------------------------------------
# Response parsing helpers
# ---------------------------------------------------------------------------


def _parse_agent_response(raw_response: str) -> tuple[list[dict], list[str]]:
    """
    Parse the Strands agent JSON response into findings and passages.

    Returns empty lists if parsing fails (logs the error without raising).

    Parameters
    ----------
    raw_response : str
        Raw string output from the Strands agent.

    Returns
    -------
    tuple[list[dict], list[str]]
        (findings, passages) — both empty on parse failure.
    """
    import json

    try:
        payload = json.loads(raw_response)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning(
            "RegulatoryAgent: failed to parse agent response as JSON: %s", exc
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
    ChEMBL agent background context without overloading the prompt.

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

# This block is only executed when the module is run directly by AgentCore.
# Import guards prevent execution during unit tests or orchestrator imports.
if __name__ == "__main__":
    _app = BedrockAgentCoreApp()
    _regulatory_agent = RegulatoryAgent()

    @_app.entrypoint
    def invoke(payload: dict) -> dict:
        """
        AgentCore invocation entrypoint.

        Receives the JSON payload from AgentCore, constructs a ``ResearchQuery``
        from the ``query`` key, and delegates to ``RegulatoryAgent.invoke()``.

        Parameters
        ----------
        payload : dict
            Expected keys:
            - ``query`` (dict) — serialised ``ResearchQuery`` fields
            - ``prior_results`` (list[dict], optional) — upstream results

        Returns
        -------
        dict
            Structured result from the Regulatory sub-agent.
        """
        from src.models import ResearchQuery as _ResearchQuery

        query_data: dict = payload.get("query", {})
        prior_results: list[dict] = payload.get("prior_results", [])

        research_query = _ResearchQuery(**query_data)
        return _regulatory_agent.invoke(
            query=research_query,
            prior_results=prior_results,
        )

    _app.run()
