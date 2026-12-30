"""
Clinical Trials sub-agent for the Biomedical Research Assistant pipeline.

Uses the Strands Agents SDK with model alias ``lightweight`` (Nova 2 Lite via
LiteLLM internal ALB) to search ClinicalTrials.gov via MCP and the Bedrock
Knowledge Base (``clinical_trials`` corpus).

Security contract
-----------------
``mandatory_access_filter`` is extracted once by ``SubAgentBase.invoke`` and
passed explicitly to ``_run``.  It is forwarded unmodified to every retrieval
call — it is never merged, discarded, or overridden by this class.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import boto3

from strands import Agent
from strands.models.litellm import LiteLLMModel
from strands.tools.mcp import MCPClient

from src.agents.base_sub_agent import SubAgentBase
from src.models import ResearchQuery
from src.retrieval.hybrid_retrieval import BedrockKnowledgeBaseRetriever, MetadataFilter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment-driven configuration — no hardcoded endpoints or identifiers.
# ---------------------------------------------------------------------------
_LITELLM_ALB_URL: str = os.environ.get("LITELLM_ALB_URL", "http://litellm-alb.internal:4000")
_MODEL_ALIAS: str = "lightweight"

_CLINICAL_TRIALS_KB_ID: str = os.environ.get("CLINICAL_TRIALS_KB_ID", "")
_CLINICAL_TRIALS_MCP_URL: str = os.environ.get("CLINICAL_TRIALS_MCP_URL", "")

# System prompt for the Strands agent invocation.
_SYSTEM_PROMPT = """You are a clinical trials research specialist.
Your task is to identify and summarise relevant clinical trials for a given
biomedical research query.

For each relevant trial, extract:
- NCT ID
- Title
- Phase
- Status (recruiting, completed, etc.)
- Primary condition / disease
- Intervention(s)
- Key eligibility criteria
- Brief summary of results (if available)

Always cite the NCT ID as the source identifier. Restrict results to trials
directly relevant to the query. Do not fabricate trial data.
"""


class ClinicalTrialsAgent(SubAgentBase):
    """
    Retrieves clinical trial study records from ClinicalTrials.gov and the
    ``clinical_trials`` Bedrock Knowledge Base.

    Parameters
    ----------
    bedrock_client : optional
        A pre-constructed boto3 ``bedrock-agent-runtime`` client.  If not
        supplied, a default regional client is created at instantiation.
    kb_number_of_results : int
        Maximum documents returned per Knowledge Base retrieve call.
    """

    def __init__(
        self,
        bedrock_client: Any | None = None,
        kb_number_of_results: int = 10,
    ) -> None:
        # boto3 client — injected for testability, defaulted for runtime use.
        self._bedrock_client = bedrock_client or boto3.client("bedrock-agent-runtime")

        self._kb_retriever = BedrockKnowledgeBaseRetriever(
            bedrock_agent_runtime_client=self._bedrock_client,
            knowledge_base_id=_CLINICAL_TRIALS_KB_ID,
            number_of_results=kb_number_of_results,
        ) if _CLINICAL_TRIALS_KB_ID else None

    @property
    def agent_id(self) -> str:
        return "clinical_trials"

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_strands_agent(self, tools: list) -> Agent:
        """
        Construct a Strands agent backed by the ``lightweight`` LiteLLM alias.

        Parameters
        ----------
        tools : list
            MCP or other Strands-compatible tool objects.

        Returns
        -------
        Agent
        """
        model = LiteLLMModel(
            model_id=f"openai/{_MODEL_ALIAS}",
            api_base=_LITELLM_ALB_URL,
        )
        return Agent(model=model, tools=tools, system_prompt=_SYSTEM_PROMPT)

    def _query_knowledge_base(
        self,
        query_text: str,
        mandatory_access_filter: dict,
    ) -> list[dict]:
        """
        Retrieve documents from the ``clinical_trials`` Knowledge Base.

        ``mandatory_access_filter`` is forwarded unmodified — it is never
        altered here.

        Parameters
        ----------
        query_text : str
            User research query text.
        mandatory_access_filter : dict
            SECURITY: passed directly to ``BedrockKnowledgeBaseRetriever.retrieve``.

        Returns
        -------
        list[dict]
            List of document dicts with ``source_id``, ``source_type``,
            ``title``, ``url``, ``content``, and ``relevance``.
        """
        if self._kb_retriever is None:
            logger.warning("CLINICAL_TRIALS_KB_ID not configured — skipping KB retrieval")
            return []

        # Research-intent filter: restrict to the clinical_trials corpus.
        intent_filter = MetadataFilter(corpus="clinical_trials")

        # SECURITY: mandatory_access_filter passed unmodified.
        docs = self._kb_retriever.retrieve(
            query=query_text,
            filters=intent_filter,
            access_filter=mandatory_access_filter,  # SECURITY: unmodified
        )

        return [
            {
                "source_id": doc.source_id,
                "source_type": "clinicaltrials",
                "title": doc.title,
                "url": doc.url,
                "content": doc.content,
                "relevance": doc.relevance,
            }
            for doc in docs
        ]

    # ------------------------------------------------------------------
    # SubAgentBase implementation
    # ------------------------------------------------------------------

    def _run(
        self,
        query: ResearchQuery,
        mandatory_access_filter: dict,
        prior_results: list[dict],
    ) -> dict:
        """
        Search ClinicalTrials.gov via MCP and retrieve from the Knowledge Base.

        ``mandatory_access_filter`` is forwarded unmodified to every retrieval
        call — it is never modified, merged beyond what the retriever requires,
        or discarded.

        Parameters
        ----------
        query : ResearchQuery
            The research query.
        mandatory_access_filter : dict
            SECURITY FIELD — passed unmodified to every retrieval call.
        prior_results : list[dict]
            Structured outputs from upstream sub-agents (not used directly
            here, but available for context enrichment).

        Returns
        -------
        dict
            Structured result with ``agent_id``, ``trials``, ``kb_documents``,
            and ``summary``.
        """
        logger.info("ClinicalTrialsAgent._run | query_id=%s", query.query_id)

        # -------------------------------------------------------------------
        # Step 1: Retrieve from Bedrock Knowledge Base (access-filter applied)
        # -------------------------------------------------------------------
        kb_docs = self._query_knowledge_base(
            query_text=query.text,
            mandatory_access_filter=mandatory_access_filter,  # SECURITY: unmodified
        )
        logger.info("ClinicalTrialsAgent | kb_docs_count=%d", len(kb_docs))

        # -------------------------------------------------------------------
        # Step 2: Query ClinicalTrials.gov via Strands + MCP
        # -------------------------------------------------------------------
        mcp_results: list[dict] = []

        if _CLINICAL_TRIALS_MCP_URL:
            try:
                # MCPClient is a sync context manager.  Pass the client instance
                # directly as a tool provider — Agent accepts MCPClient as a tool.
                with MCPClient(url=_CLINICAL_TRIALS_MCP_URL) as ct_mcp:
                    agent = self._build_strands_agent(tools=[ct_mcp])
                    prompt = (
                        f"Search ClinicalTrials.gov for clinical trials relevant to: "
                        f"{query.text}\n\n"
                        f"Return a structured list of matching trials with NCT ID, "
                        f"title, phase, status, and brief summary."
                    )
                    response = agent(prompt)
                    mcp_results = [{"source": "clinicaltrials_mcp", "content": str(response)}]
                    logger.info("ClinicalTrialsAgent | mcp_response_received")
            except Exception as exc:  # noqa: BLE001
                # Non-fatal: fall back to KB-only results per error handling design.
                logger.warning(
                    "ClinicalTrialsAgent | MCP call failed, using KB only: %s", exc
                )
        else:
            logger.warning(
                "CLINICAL_TRIALS_MCP_URL not configured — skipping MCP retrieval"
            )

        # -------------------------------------------------------------------
        # Step 3: Compose structured result
        # -------------------------------------------------------------------
        return {
            "agent_id": self.agent_id,
            "trials": mcp_results,
            "kb_documents": kb_docs,
            "query_id": query.query_id,
        }
