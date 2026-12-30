"""
Orchestrator agent for the Biomedical Research Assistant.

Receives a ResearchQuery from the API layer, determines which sub-agents are
relevant based on ``ResearchQuery.use_cases``, invokes them sequentially so
each sub-agent sees all prior results, delegates final synthesis, and returns
a fully cited ``ResearchResponse``.

Security contract
-----------------
``ResearchQuery.mandatory_access_filter`` is forwarded verbatim to every
sub-agent invocation.  The orchestrator must not inspect, modify, or omit it.

Design ref: Orchestrator Agent — routing logic, Sequential Sub-Agent Ordering
            Invariant (Property 5 in design.md)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from strands import Agent
from strands.models import LiteLLMModel

from src.agents.clinical_trials_agent import ClinicalTrialsAgent
from src.agents.internal_knowledge_agent import InternalKnowledgeAgent
from src.agents.literature_agent import LiteratureAgent
from src.agents.ner_extraction_agent import NERExtractionAgent
from src.agents.regulatory_agent import RegulatoryAgent
from src.agents.synthesis_agent import SynthesisAgent
from src.models import ResearchQuery, ResearchResponse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Use-case → sub-agent mapping (order matters for dependency resolution)
# ---------------------------------------------------------------------------

# Maps each use_case value to the registry key of the sub-agent that handles it.
_USE_CASE_AGENT_MAP: dict[str, str] = {
    "literature": "literature",
    "clinical_trials": "clinical_trials",
    "ner_extraction": "ner_extraction",
    "regulatory": "regulatory",
    "internal_knowledge": "internal_knowledge",
}

# Canonical execution order — NER runs after literature/trials so it can
# operate on domain text already gathered; regulatory and internal knowledge
# follow NER because they may refine entity-labelled queries.
_AGENT_EXECUTION_ORDER: list[str] = [
    "literature",
    "clinical_trials",
    "ner_extraction",
    "regulatory",
    "internal_knowledge",
]

# ---------------------------------------------------------------------------
# System prompt for the orchestrator LLM
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are the orchestrator for a biomedical research platform.

Given a research query and a list of requested use cases, determine the ordered
sequence of sub-agents to invoke.  Return ONLY a JSON array of agent IDs, e.g.:
["literature", "clinical_trials", "regulatory"]

Valid agent IDs: literature, clinical_trials, ner_extraction, regulatory, internal_knowledge

Rules:
1. Include only agents whose use case was requested.
2. Preserve the canonical dependency order: literature → clinical_trials → \
ner_extraction → regulatory → internal_knowledge.
3. Never add agents not listed above.
4. Return valid JSON only — no prose, no markdown fences.
"""


# ---------------------------------------------------------------------------
# Pipeline context
# ---------------------------------------------------------------------------


@dataclass
class AgentContext:
    """Mutable context passed through the sequential sub-agent chain."""

    query: ResearchQuery
    results: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def _litellm_base_url() -> str:
    """Return the internal ALB base URL for the LiteLLM gateway."""
    url = os.environ.get("LITELLM_BASE_URL", "http://litellm-alb.internal:4000")
    return url.rstrip("/")


# ---------------------------------------------------------------------------
# Orchestrator class
# ---------------------------------------------------------------------------


class OrchestratorAgent:
    """
    Orchestrator agent.

    Responsibilities:
    - Plan the sub-agent execution sequence from ``ResearchQuery.use_cases``.
    - Invoke sub-agents sequentially, accumulating results after each step.
    - Pass ``mandatory_access_filter`` unmodified to every sub-agent.
    - Delegate final synthesis to SynthesisAgent and return ResearchResponse.
    """

    def __init__(self) -> None:
        # Lazy-instantiate LLM and sub-agents
        self._strands_agent: Agent | None = None
        self._registry: dict[str, object] | None = None

    @property
    def _agent(self) -> Agent:
        """Return (or create) the Strands planning agent."""
        if self._strands_agent is None:
            model = LiteLLMModel(
                model_id="orchestrator",
                base_url=_litellm_base_url(),
            )
            self._strands_agent = Agent(
                model=model,
                system_prompt=_SYSTEM_PROMPT,
            )
        return self._strands_agent

    @property
    def _sub_agent_registry(self) -> dict[str, object]:
        """Return (or build) the sub-agent registry."""
        if self._registry is None:
            self._registry = {
                "literature": LiteratureAgent(),
                "clinical_trials": ClinicalTrialsAgent(),
                "ner_extraction": NERExtractionAgent(),
                "regulatory": RegulatoryAgent(),
                "internal_knowledge": InternalKnowledgeAgent(),
            }
        return self._registry

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def handle_query(self, query: ResearchQuery) -> ResearchResponse:
        """
        Process a research query end-to-end.

        Steps:
        1. Plan the sub-agent sequence from ``query.use_cases``.
        2. Invoke each sub-agent in order, appending results to context.
        3. Invoke SynthesisAgent with the full accumulated context.
        4. Return the ResearchResponse with agents_used matching invocation order.

        Parameters
        ----------
        query : ResearchQuery
            The validated research query.  ``mandatory_access_filter`` is
            treated as immutable and forwarded unmodified at every step.

        Returns
        -------
        ResearchResponse
            Fully cited synthesised research response.
        """
        logger.info(
            "OrchestratorAgent: starting query_id=%s use_cases=%s",
            query.query_id,
            query.use_cases,
        )

        context = AgentContext(query=query)

        # Step 1: Plan execution sequence
        planned_agents = _plan_sub_agent_sequence(
            query=query,
            strands_agent=self._agent,
        )
        logger.info(
            "OrchestratorAgent: planned sequence %s for query_id=%s",
            planned_agents,
            query.query_id,
        )

        # Step 2: Invoke sub-agents sequentially
        for agent_id in planned_agents:
            sub_agent = self._sub_agent_registry.get(agent_id)
            if sub_agent is None:
                logger.warning(
                    "OrchestratorAgent: unknown agent_id '%s' — skipping for query_id=%s",
                    agent_id,
                    query.query_id,
                )
                continue

            logger.info(
                "OrchestratorAgent: invoking '%s' with %d prior results for query_id=%s",
                agent_id,
                len(context.results),
                query.query_id,
            )
            try:
                # SECURITY: mandatory_access_filter forwarded via query object
                # unmodified — SubAgentBase.invoke() extracts it internally.
                result = sub_agent.invoke(
                    query=query,
                    prior_results=list(context.results),
                )
                context.results.append(result)
                logger.info(
                    "OrchestratorAgent: '%s' completed for query_id=%s",
                    agent_id,
                    query.query_id,
                )
            except Exception:
                # Design-specified error handling: skip failed agent, mark section
                # unavailable, continue pipeline.
                logger.exception(
                    "OrchestratorAgent: '%s' failed for query_id=%s — skipping",
                    agent_id,
                    query.query_id,
                )
                context.results.append(
                    {
                        "agent_id": agent_id,
                        "status": "unavailable",
                        "error": f"{agent_id} did not complete",
                        "mandatory_access_filter": query.mandatory_access_filter,
                    }
                )

        # Step 3: Synthesis
        logger.info(
            "OrchestratorAgent: invoking synthesis for query_id=%s with %d results",
            query.query_id,
            len(context.results),
        )
        synthesis_agent = SynthesisAgent()
        synthesis_result = synthesis_agent.invoke(
            query=query,
            prior_results=list(context.results),
        )

        # Step 4: Reconstruct ResearchResponse — agents_used = exact invocation order
        # The synthesis agent returns a serialised ResearchResponse inside "response".
        response_dict: dict = synthesis_result.get("response", {})
        invocation_order = [
            r["agent_id"]
            for r in context.results
            if isinstance(r, dict) and "agent_id" in r
        ]

        response = _deserialise_response(
            response_dict=response_dict,
            query_id=query.query_id,
            agents_used=invocation_order,
        )

        logger.info(
            "OrchestratorAgent: completed query_id=%s agents_used=%s",
            query.query_id,
            response.agents_used,
        )
        return response


# ---------------------------------------------------------------------------
# Planning logic
# ---------------------------------------------------------------------------


def _plan_sub_agent_sequence(
    query: ResearchQuery,
    strands_agent: Agent,
) -> list[str]:
    """
    Determine the ordered sub-agent execution sequence.

    Uses the LLM to interpret ``query.use_cases`` and select relevant agents,
    then enforces canonical ordering.  Falls back to a deterministic policy if
    the LLM response cannot be parsed.

    Parameters
    ----------
    query : ResearchQuery
        The research query whose ``use_cases`` drives agent selection.
    strands_agent : Agent
        Configured Strands agent for planning calls.

    Returns
    -------
    list[str]
        Ordered list of agent IDs to invoke.
    """
    import json
    import re

    # Build a compact planning prompt
    prompt = (
        f"Research query: {query.text}\n"
        f"Requested use cases: {', '.join(query.use_cases)}\n\n"
        "Return only the JSON array of agent IDs to invoke, in dependency order."
    )

    try:
        raw = str(strands_agent(prompt))
        # Strip optional markdown fences
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-z]*\n?", "", text)
            text = re.sub(r"```$", "", text.strip())
        planned: list[str] = json.loads(text)
    except Exception as exc:
        logger.warning(
            "OrchestratorAgent: LLM planning failed (%s) — falling back to use_case map",
            exc,
        )
        planned = _fallback_plan(query.use_cases)

    # Enforce canonical order and discard any unknown IDs
    return _enforce_canonical_order(planned)


def _fallback_plan(use_cases: list[str]) -> list[str]:
    """
    Deterministic fallback when the LLM planner cannot be used.

    Maps each use_case to its agent ID and returns all matched agents.
    """
    matched: list[str] = []
    for uc in use_cases:
        agent_id = _USE_CASE_AGENT_MAP.get(uc.lower().strip())
        if agent_id:
            matched.append(agent_id)
    return matched


def _enforce_canonical_order(planned: list[str]) -> list[str]:
    """
    Return ``planned`` filtered to known agents and sorted by canonical order.

    Agents not in ``_AGENT_EXECUTION_ORDER`` are silently dropped.
    """
    planned_set = set(planned)
    return [a for a in _AGENT_EXECUTION_ORDER if a in planned_set]


# ---------------------------------------------------------------------------
# Response deserialisation
# ---------------------------------------------------------------------------


def _deserialise_response(
    response_dict: dict,
    query_id: str,
    agents_used: list[str],
) -> ResearchResponse:
    """
    Reconstruct a ResearchResponse from the synthesis agent's dict output.

    Overrides ``agents_used`` with the orchestrator's authoritative invocation
    order (Property 5: Sequential Sub-Agent Ordering Invariant).

    Parameters
    ----------
    response_dict : dict
        Serialised ResearchResponse from SynthesisAgent._run.
    query_id : str
        Query ID for the response.
    agents_used : list[str]
        Exact sub-agent invocation order recorded by the orchestrator.

    Returns
    -------
    ResearchResponse
        Fully populated response dataclass.
    """
    from src.models import Citation, Section

    citations = [
        Citation(
            source_id=c.get("source_id", ""),
            source_type=c.get("source_type", "internal"),
            title=c.get("title", ""),
            url=c.get("url", ""),
            relevance=float(c.get("relevance", 0.0)),
        )
        for c in response_dict.get("citations", [])
    ]

    sections = [
        Section(
            use_case=s.get("use_case", ""),
            content=s.get("content", ""),
            citations=[
                Citation(
                    source_id=c.get("source_id", ""),
                    source_type=c.get("source_type", "internal"),
                    title=c.get("title", ""),
                    url=c.get("url", ""),
                    relevance=float(c.get("relevance", 0.0)),
                )
                for c in s.get("citations", [])
            ],
        )
        for s in response_dict.get("sections", [])
    ]

    # Timestamp from synthesis result or now
    raw_ts = response_dict.get("timestamp")
    try:
        timestamp = datetime.fromisoformat(raw_ts) if raw_ts else datetime.now(tz=timezone.utc)
    except (TypeError, ValueError):
        timestamp = datetime.now(tz=timezone.utc)

    return ResearchResponse(
        query_id=query_id,
        summary=response_dict.get("summary", ""),
        sections=sections,
        citations=citations,
        # Authoritative invocation order from the orchestrator — overrides
        # whatever the synthesis agent reported (Property 5).
        agents_used=agents_used,
        timestamp=timestamp,
    )


# ---------------------------------------------------------------------------
# Module-level convenience wrapper (matches existing stub interface)
# ---------------------------------------------------------------------------


def handle_query(query: ResearchQuery) -> ResearchResponse:
    """
    Module-level entry point for callers that prefer a function interface.

    Creates a new ``OrchestratorAgent`` instance per call.  For long-lived
    deployments, prefer instantiating ``OrchestratorAgent`` once and calling
    ``handle_query`` on the instance to reuse lazy-initialised sub-agents.

    Parameters
    ----------
    query : ResearchQuery
        The validated research query.

    Returns
    -------
    ResearchResponse
        Fully cited synthesised research response.
    """
    return OrchestratorAgent().handle_query(query)


# ---------------------------------------------------------------------------
# AgentCore registration — entry point for Bedrock AgentCore runtime
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _app = BedrockAgentCoreApp()
    _orchestrator = OrchestratorAgent()

    @_app.entrypoint
    def invoke(payload: dict) -> dict:
        """
        AgentCore invocation entrypoint.

        Receives the JSON payload from AgentCore, constructs a ``ResearchQuery``
        and delegates to ``OrchestratorAgent.handle_query()``.

        Parameters
        ----------
        payload : dict
            Expected key: ``query`` (dict) — serialised ``ResearchQuery`` fields.

        Returns
        -------
        dict
            Serialised ``ResearchResponse``.
        """
        from src.models import ResearchQuery as _ResearchQuery

        query_data: dict = payload.get("query", {})
        research_query = _ResearchQuery(**query_data)
        response = _orchestrator.handle_query(research_query)
        return _serialise_response(response)

    _app.run()


def _serialise_response(response: ResearchResponse) -> dict:
    """
    Serialise a ``ResearchResponse`` to a JSON-compatible dict.

    Parameters
    ----------
    response : ResearchResponse
        The populated response dataclass.

    Returns
    -------
    dict
        Serialised representation for AgentCore to return to the caller.
    """
    return {
        "query_id": response.query_id,
        "summary": response.summary,
        "sections": [
            {
                "use_case": s.use_case,
                "content": s.content,
                "citations": [
                    {
                        "source_id": c.source_id,
                        "source_type": c.source_type,
                        "title": c.title,
                        "url": c.url,
                        "relevance": c.relevance,
                    }
                    for c in s.citations
                ],
            }
            for s in response.sections
        ],
        "citations": [
            {
                "source_id": c.source_id,
                "source_type": c.source_type,
                "title": c.title,
                "url": c.url,
                "relevance": c.relevance,
            }
            for c in response.citations
        ],
        "agents_used": response.agents_used,
        "timestamp": response.timestamp.isoformat(),
    }
