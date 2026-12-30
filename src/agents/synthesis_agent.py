"""
Synthesis / Report sub-agent for the Biomedical Research Assistant.

Aggregates structured outputs from all upstream sub-agents (Literature,
Clinical Trials, NER/Extraction, Regulatory, Internal Knowledge), synthesises
a cited narrative summary, and returns a fully populated ``ResearchResponse``.

Responsibilities
----------------
- Accept ``prior_results`` carrying every sub-agent's structured output via
  ``context.results``.
- Instruct Nova Pro (via LiteLLM alias ``orchestrator``) to produce a
  synthesised narrative with inline citation references.
- Validate every ``Citation`` against the data model constraints:
  ``relevance`` ∈ [0.0, 1.0]; all inline refs in ``summary`` present in the
  top-level ``citations`` list.
- Return a ``ResearchResponse`` dataclass.

Security contract
-----------------
``mandatory_access_filter`` is forwarded unmodified through the pipeline.  The
Synthesis agent operates on results already access-filtered by each upstream
sub-agent; it does not perform retrieval and therefore does not apply the
filter directly, but echoes it in the response for audit purposes.

Design ref: Sub-Agents — Synthesis / Report
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from strands import Agent
from strands.models import LiteLLMModel

from src.agents.base_sub_agent import SubAgentBase
from src.models import Citation, ResearchQuery, ResearchResponse, Section

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a senior biomedical research analyst specialising in synthesising evidence \
from multiple sources into concise, cited reports.

You receive structured JSON findings from upstream agents covering literature, \
clinical trials, regulatory documents, NER extraction results, and internal knowledge.

Your task is to produce a JSON object with this exact structure — no prose, no \
markdown fences, no extra keys:

{
  "summary": "<narrative text with inline citation refs like [SOURCE_ID]>",
  "sections": [
    {
      "use_case": "<use_case_name>",
      "content": "<section narrative with inline refs>",
      "citations": [
        {
          "source_id": "<id>",
          "source_type": "<pubmed|clinicaltrials|regulatory|internal>",
          "title": "<title>",
          "url": "<url>",
          "relevance": <float 0.0-1.0>
        }
      ]
    }
  ],
  "citations": [
    {
      "source_id": "<id>",
      "source_type": "<pubmed|clinicaltrials|regulatory|internal>",
      "title": "<title>",
      "url": "<url>",
      "relevance": <float 0.0-1.0>
    }
  ],
  "agents_used": ["<agent_id>", ...]
}

**Rules — strictly enforce:**
1. Every claim in ``summary`` must be backed by an inline ref ``[SOURCE_ID]``.
2. Every ``SOURCE_ID`` referenced inline in ``summary`` must appear in the \
top-level ``citations`` list.
3. ``relevance`` must be a float strictly between 0.0 and 1.0 (inclusive).
4. ``source_type`` must be exactly one of: pubmed, clinicaltrials, regulatory, internal.
5. Return only valid JSON — no markdown, no explanatory text, no code fences.
"""


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def _litellm_base_url() -> str:
    """Return the internal ALB base URL for the LiteLLM gateway."""
    url = os.environ.get("LITELLM_BASE_URL", "http://litellm-alb.internal:4000")
    return url.rstrip("/")


# ---------------------------------------------------------------------------
# Strands agent factory
# ---------------------------------------------------------------------------


def _build_strands_agent() -> Agent:
    """
    Construct a Strands Agent backed by Nova Pro via the LiteLLM gateway.

    The model alias ``orchestrator`` routes to
    ``bedrock/amazon.nova-pro-v1:0`` as defined in the LiteLLM config.yaml.
    No external MCP tools are required — synthesis operates on prior results.

    Returns
    -------
    Agent
        Strands agent configured for synthesis.
    """
    model = LiteLLMModel(
        model_id="orchestrator",
        base_url=_litellm_base_url(),
    )
    return Agent(
        model=model,
        system_prompt=_SYSTEM_PROMPT,
    )


# ---------------------------------------------------------------------------
# Sub-agent implementation
# ---------------------------------------------------------------------------


class SynthesisAgent(SubAgentBase):
    """
    Synthesis / Report sub-agent.

    Aggregates all prior sub-agent results, invokes Nova Pro to generate a
    cited narrative, validates citation constraints, and returns a
    ``ResearchResponse`` dataclass.

    Citation invariants enforced
    ----------------------------
    - Every ``relevance`` score is clamped/validated to [0.0, 1.0].
    - Every inline ``[SOURCE_ID]`` reference in ``summary`` must have a
      matching entry in the top-level ``citations`` list.
    - Citations missing from the top-level list but referenced inline are
      either promoted from sections or dropped with a warning.
    """

    def __init__(self) -> None:
        # Lazy-instantiate to avoid connecting at module load time.
        self._strands_agent: Agent | None = None

    @property
    def agent_id(self) -> str:
        return "synthesis"

    @property
    def _agent(self) -> Agent:
        """Return (or create) the Strands agent."""
        if self._strands_agent is None:
            self._strands_agent = _build_strands_agent()
        return self._strands_agent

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
        Synthesise a cited research report from all upstream sub-agent results.

        Steps:
        1. Serialise ``prior_results`` into a structured prompt.
        2. Invoke the Strands agent (Nova Pro) to produce a JSON synthesis.
        3. Parse and validate the response into a ``ResearchResponse``.
        4. Return the dataclass serialised as a dict for pipeline compatibility.

        Parameters
        ----------
        query : ResearchQuery
            The original research query.
        mandatory_access_filter : dict
            SECURITY FIELD — echoed in return payload; not used for retrieval.
        prior_results : list[dict]
            Structured outputs from all upstream sub-agents.

        Returns
        -------
        dict
            Serialised ``ResearchResponse`` with an additional
            ``mandatory_access_filter`` key for orchestrator audit.
        """
        logger.info(
            "SynthesisAgent: synthesising report for query_id=%s from %d prior results",
            query.query_id,
            len(prior_results),
        )

        # ------------------------------------------------------------------
        # 1. Build synthesis prompt
        # ------------------------------------------------------------------
        prompt = _build_synthesis_prompt(query=query, prior_results=prior_results)

        # ------------------------------------------------------------------
        # 2. Invoke Nova Pro via Strands agent
        # ------------------------------------------------------------------
        raw_response = str(self._agent(prompt))

        logger.info(
            "SynthesisAgent: received raw response (%d chars) for query_id=%s",
            len(raw_response),
            query.query_id,
        )

        # ------------------------------------------------------------------
        # 3. Parse and validate
        # ------------------------------------------------------------------
        response = _parse_and_validate(
            raw_response=raw_response,
            query_id=query.query_id,
            prior_results=prior_results,
        )

        logger.info(
            "SynthesisAgent: produced ResearchResponse with %d citations for query_id=%s",
            len(response.citations),
            query.query_id,
        )

        # ------------------------------------------------------------------
        # 4. Return as dict for pipeline compatibility; include audit key
        # ------------------------------------------------------------------
        return {
            "agent_id": self.agent_id,
            "response": _response_to_dict(response),
            # SECURITY: access filter echoed so orchestrator can audit it
            "mandatory_access_filter": mandatory_access_filter,
        }


# ---------------------------------------------------------------------------
# Prompt construction helpers
# ---------------------------------------------------------------------------


def _build_synthesis_prompt(query: ResearchQuery, prior_results: list[dict]) -> str:
    """
    Build the synthesis prompt from the query and all upstream results.

    Each prior result is serialised to compact JSON and labelled by
    ``agent_id`` so the LLM can attribute findings to their source.

    Parameters
    ----------
    query : ResearchQuery
        The original research query.
    prior_results : list[dict]
        Structured outputs from all upstream sub-agents.

    Returns
    -------
    str
        Fully constructed prompt for the synthesis agent.
    """
    agent_sections: list[str] = []
    for result in prior_results:
        agent_id = result.get("agent_id", "unknown")
        # Exclude security audit key from LLM context
        payload = {k: v for k, v in result.items() if k != "mandatory_access_filter"}
        agent_sections.append(
            f"### {agent_id} agent findings\n{json.dumps(payload, indent=2)}"
        )

    findings_block = "\n\n".join(agent_sections) if agent_sections else "(no prior findings)"

    return (
        f"Research query: {query.text}\n"
        f"Query ID: {query.query_id}\n"
        f"Use cases requested: {', '.join(query.use_cases)}\n\n"
        f"## Upstream agent findings\n\n"
        f"{findings_block}\n\n"
        f"Synthesise the findings above into a cited research report following "
        f"the JSON schema in your system prompt exactly."
    )


# ---------------------------------------------------------------------------
# Response parsing and validation helpers
# ---------------------------------------------------------------------------


def _parse_and_validate(
    raw_response: str,
    query_id: str,
    prior_results: list[dict],
) -> ResearchResponse:
    """
    Parse the LLM JSON response and enforce citation invariants.

    Invariants enforced
    -------------------
    - ``relevance`` is clamped to [0.0, 1.0]; out-of-range values are logged.
    - Every inline ``[SOURCE_ID]`` ref in ``summary`` that is missing from
      ``citations`` is promoted from section-level citations if found there,
      otherwise the ref is dropped from the summary with a warning.

    Parameters
    ----------
    raw_response : str
        Raw string output from the Strands agent.
    query_id : str
        Query ID for log context.
    prior_results : list[dict]
        Used to identify which agent IDs were invoked.

    Returns
    -------
    ResearchResponse
        Validated and populated response dataclass.
    """
    payload = _parse_json_response(raw_response)

    summary: str = payload.get("summary", "")
    raw_citations: list[dict] = payload.get("citations", [])
    raw_sections: list[dict] = payload.get("sections", [])
    agents_used: list[str] = payload.get(
        "agents_used",
        [r.get("agent_id", "unknown") for r in prior_results],
    )

    # Build Citation objects, validating relevance range
    citations = [_build_citation(c, query_id) for c in raw_citations]

    # Build section-level citations index for promotion fallback
    section_citations_by_id: dict[str, Citation] = {}
    sections: list[Section] = []
    for raw_sec in raw_sections:
        sec_citations = [_build_citation(c, query_id) for c in raw_sec.get("citations", [])]
        for c in sec_citations:
            section_citations_by_id[c.source_id] = c
        sections.append(
            Section(
                use_case=raw_sec.get("use_case", ""),
                content=raw_sec.get("content", ""),
                citations=sec_citations,
            )
        )

    # Enforce: every inline [SOURCE_ID] in summary must be in top-level citations
    top_level_ids = {c.source_id for c in citations}
    summary, citations = _enforce_citation_completeness(
        summary=summary,
        citations=citations,
        top_level_ids=top_level_ids,
        section_citations_by_id=section_citations_by_id,
        query_id=query_id,
    )

    return ResearchResponse(
        query_id=query_id,
        summary=summary,
        sections=sections,
        citations=citations,
        agents_used=agents_used,
        timestamp=datetime.now(tz=timezone.utc),
    )


def _build_citation(raw: dict, query_id: str) -> Citation:
    """
    Construct a ``Citation`` from a raw dict, clamping ``relevance`` to [0.0, 1.0].

    Parameters
    ----------
    raw : dict
        Raw citation dict from the LLM response.
    query_id : str
        Query ID for log context.

    Returns
    -------
    Citation
        Validated ``Citation`` dataclass instance.
    """
    relevance = float(raw.get("relevance", 0.0))
    if not (0.0 <= relevance <= 1.0):
        logger.warning(
            "SynthesisAgent: citation '%s' has out-of-range relevance=%.4f for "
            "query_id=%s — clamping to [0.0, 1.0]",
            raw.get("source_id", "?"),
            relevance,
            query_id,
        )
        relevance = max(0.0, min(1.0, relevance))

    return Citation(
        source_id=raw.get("source_id", ""),
        source_type=raw.get("source_type", "internal"),
        title=raw.get("title", ""),
        url=raw.get("url", ""),
        relevance=relevance,
    )


def _enforce_citation_completeness(
    summary: str,
    citations: list[Citation],
    top_level_ids: set[str],
    section_citations_by_id: dict[str, Citation],
    query_id: str,
) -> tuple[str, list[Citation]]:
    """
    Ensure every inline ``[SOURCE_ID]`` reference in ``summary`` has a
    corresponding entry in ``citations``.

    Resolution order for missing refs:
    1. Promote from section-level citations if the source_id exists there.
    2. Log a warning and strip the reference from the summary text.

    Parameters
    ----------
    summary : str
        Synthesised narrative from the LLM.
    citations : list[Citation]
        Top-level citations list.
    top_level_ids : set[str]
        Pre-built set of source_ids already in ``citations``.
    section_citations_by_id : dict[str, Citation]
        All section-level citations indexed by source_id.
    query_id : str
        Query ID for log context.

    Returns
    -------
    tuple[str, list[Citation]]
        (possibly modified summary, updated citations list)
    """
    # Extract all [SOURCE_ID] references from the summary
    inline_refs = set(re.findall(r"\[([^\]]+)\]", summary))

    missing_refs = inline_refs - top_level_ids
    if not missing_refs:
        return summary, citations

    promoted_citations = list(citations)
    stripped_refs: list[str] = []

    for ref_id in missing_refs:
        if ref_id in section_citations_by_id:
            # Promote from section-level citations
            logger.info(
                "SynthesisAgent: promoting citation '%s' to top-level for query_id=%s",
                ref_id,
                query_id,
            )
            promoted_citations.append(section_citations_by_id[ref_id])
        else:
            # Cannot resolve — strip the ref from summary
            logger.warning(
                "SynthesisAgent: inline ref '[%s]' has no matching citation for "
                "query_id=%s — removing from summary",
                ref_id,
                query_id,
            )
            stripped_refs.append(ref_id)

    # Strip unresolvable refs from the summary text
    for ref_id in stripped_refs:
        summary = summary.replace(f"[{ref_id}]", "")

    return summary.strip(), promoted_citations


def _parse_json_response(raw_response: str) -> dict:
    """
    Extract and parse JSON from the LLM raw response string.

    Handles responses wrapped in markdown code fences by stripping them before
    parsing.  Returns an empty dict on failure (logged as a warning).

    Parameters
    ----------
    raw_response : str
        Raw string output from the Strands agent.

    Returns
    -------
    dict
        Parsed JSON payload, or ``{}`` on failure.
    """
    text = raw_response.strip()

    # Strip common markdown fences if present
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"```$", "", text.strip())

    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning(
            "SynthesisAgent: failed to parse LLM response as JSON: %s", exc
        )
        return {}


# ---------------------------------------------------------------------------
# Serialisation helper
# ---------------------------------------------------------------------------


def _response_to_dict(response: ResearchResponse) -> dict:
    """
    Serialise a ``ResearchResponse`` to a JSON-compatible dict.

    Parameters
    ----------
    response : ResearchResponse
        The populated response dataclass.

    Returns
    -------
    dict
        Serialised representation suitable for pipeline propagation.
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


# ---------------------------------------------------------------------------
# AgentCore registration — entry point for Bedrock AgentCore runtime
# ---------------------------------------------------------------------------

# This block executes only when AgentCore runs the module as the entrypoint.
if __name__ == "__main__":
    _app = BedrockAgentCoreApp()
    _synthesis_agent = SynthesisAgent()

    @_app.entrypoint
    def invoke(payload: dict) -> dict:
        """
        AgentCore invocation entrypoint.

        Receives the JSON payload from AgentCore, constructs a ``ResearchQuery``
        from the ``query`` key, and delegates to ``SynthesisAgent.invoke()``.

        Parameters
        ----------
        payload : dict
            Expected keys:
            - ``query`` (dict)               — serialised ``ResearchQuery`` fields
            - ``prior_results`` (list[dict]) — all upstream sub-agent results

        Returns
        -------
        dict
            Serialised ``ResearchResponse`` plus audit fields.
        """
        from src.models import ResearchQuery as _ResearchQuery

        query_data: dict = payload.get("query", {})
        prior_results: list[dict] = payload.get("prior_results", [])

        research_query = _ResearchQuery(**query_data)
        return _synthesis_agent.invoke(
            query=research_query,
            prior_results=prior_results,
        )

    _app.run()
