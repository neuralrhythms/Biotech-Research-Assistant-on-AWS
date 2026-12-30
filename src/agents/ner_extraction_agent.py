"""
NER / Extraction sub-agent for the Biomedical Research Assistant.

Extracts named biomedical entities (genes, diseases, drugs, pathways, variants)
from text passages provided by upstream sub-agents.  Uses Nova 2 Lite via the
internal LiteLLM gateway (model alias ``ner-extraction``).  Entity extraction is
performed by the LLM alone — no external databases (Comprehend Medical is
explicitly excluded per design).

Security contract
-----------------
This agent does not perform independent retrieval.  If any retrieval call is
ever added, ``mandatory_access_filter`` must be forwarded unmodified.

Design ref: Sub-Agents — NER / Extraction
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from typing import Any

from strands import Agent
from strands.models import LiteLLMModel

from src.agents.base_sub_agent import SubAgentBase
from src.models import ResearchQuery

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Entity taxonomy — the only valid values for ExtractedEntity.type
# ---------------------------------------------------------------------------
APPROVED_TAXONOMY: frozenset[str] = frozenset(
    {"gene", "disease", "drug", "pathway", "variant"}
)

# ---------------------------------------------------------------------------
# Structured output data model
# ---------------------------------------------------------------------------


@dataclass
class ExtractedEntity:
    """
    A single named biomedical entity extracted from text.

    Attributes
    ----------
    type : str
        Entity category — must be one of: gene, disease, drug, pathway, variant.
    text : str
        Verbatim span from the source text that identifies the entity.
    context : str
        Brief surrounding phrase that disambiguates the entity (optional but
        populated whenever the LLM provides it).
    """

    type: str   # one of APPROVED_TAXONOMY
    text: str   # non-empty verbatim span
    context: str = ""  # disambiguating context, may be empty


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
_SYSTEM_PROMPT = """\
You are a biomedical named-entity recognition (NER) expert.

Your task is to extract all biomedical entities from the text passages provided.

**Output format — strict JSON only, no prose:**
{{
  "entities": [
    {{
      "type": "<entity_type>",
      "text": "<verbatim_span>",
      "context": "<short_disambiguating_phrase>"
    }},
    ...
  ]
}}

**Entity taxonomy — only these types are valid:**
- gene       : gene names, symbols, locus identifiers (e.g. BRCA1, TP53)
- disease    : disease / condition names (e.g. breast cancer, type 2 diabetes)
- drug       : drug, compound, or small molecule (e.g. imatinib, aspirin)
- pathway    : biological pathway or process (e.g. MAPK pathway, apoptosis)
- variant    : genetic variant, mutation, or SNP (e.g. V600E, rs1799945)

**Rules:**
1. `type` must be exactly one value from the taxonomy above.
2. `text` must be a non-empty verbatim span from the source text.
3. Omit entities where you are not confident of the type.
4. Return only valid JSON — no markdown fences, no explanatory text.
"""

# ---------------------------------------------------------------------------
# Agent factory helpers
# ---------------------------------------------------------------------------


def _litellm_base_url() -> str:
    """Return the internal ALB base URL for the LiteLLM gateway."""
    url = os.environ.get("LITELLM_BASE_URL", "http://litellm-alb.internal:4000")
    return url.rstrip("/")


def _build_strands_agent() -> Agent:
    """
    Construct a Strands Agent backed by Nova 2 Lite via LiteLLM.

    The model alias ``ner-extraction`` routes to
    ``bedrock/amazon.nova-2-lite-v1:0`` as defined in the LiteLLM config.yaml.
    NER requires no tool calls — the agent operates in pure inference mode.
    """
    model = LiteLLMModel(
        # client_args carries the internal ALB base URL to LiteLLM
        client_args={"base_url": _litellm_base_url()},
        model_id="ner-extraction",
    )
    return Agent(
        model=model,
        system_prompt=_SYSTEM_PROMPT,
        # No tools — extraction is LLM-only (no Comprehend Medical, no DBs)
        tools=[],
    )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _validate_entity(raw: dict[str, Any]) -> ExtractedEntity | None:
    """
    Validate a raw entity dict against the approved taxonomy.

    Returns ``None`` and logs a warning if the entity is structurally invalid.
    """
    entity_type = raw.get("type", "").strip()
    entity_text = raw.get("text", "").strip()
    entity_context = raw.get("context", "").strip()

    if not entity_type or entity_type not in APPROVED_TAXONOMY:
        logger.warning(
            "NERExtractionAgent: dropped entity with invalid type=%r text=%r",
            entity_type,
            entity_text,
        )
        return None

    if not entity_text:
        logger.warning(
            "NERExtractionAgent: dropped entity with empty text, type=%r",
            entity_type,
        )
        return None

    return ExtractedEntity(type=entity_type, text=entity_text, context=entity_context)


def _parse_llm_response(raw_response: str) -> list[ExtractedEntity]:
    """
    Parse the LLM's JSON output into a list of validated ExtractedEntity objects.

    Drops any entity that fails taxonomy validation.  Returns an empty list
    if the JSON cannot be parsed (logs the error without raising).
    """
    try:
        payload = json.loads(raw_response)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.error(
            "NERExtractionAgent: failed to parse LLM response as JSON: %s", exc
        )
        return []

    raw_entities: list[dict] = payload.get("entities", [])
    validated: list[ExtractedEntity] = []

    for raw in raw_entities:
        entity = _validate_entity(raw)
        if entity is not None:
            validated.append(entity)

    return validated


# ---------------------------------------------------------------------------
# Sub-agent implementation
# ---------------------------------------------------------------------------


class NERExtractionAgent(SubAgentBase):
    """
    NER / Extraction sub-agent.

    Receives text passages from upstream sub-agents (Literature, Clinical
    Trials, etc.) and returns structured biomedical entities.  Uses Nova 2
    Lite (via LiteLLM alias ``ner-extraction``) for inference.

    Entity types: gene, disease, drug, pathway, variant.
    Each returned entity is guaranteed to have a non-empty ``type`` from the
    approved taxonomy and a non-empty ``text`` field.
    """

    def __init__(self) -> None:
        # Lazy-instantiate the Strands agent to avoid importing at module load
        # time in environments where the LiteLLM ALB is not reachable.
        self._strands_agent: Agent | None = None

    @property
    def agent_id(self) -> str:
        return "ner_extraction"

    @property
    def _agent(self) -> Agent:
        """Lazy accessor — builds the Strands agent on first use."""
        if self._strands_agent is None:
            self._strands_agent = _build_strands_agent()
        return self._strands_agent

    def _run(
        self,
        query: ResearchQuery,
        mandatory_access_filter: dict,
        prior_results: list[dict],
    ) -> dict:
        """
        Extract named biomedical entities from upstream retrieval passages.

        Collects all text passages from ``prior_results``, sends them to the
        LLM for entity extraction, validates the structured output, and returns
        the entity list alongside an audit trail.

        Parameters
        ----------
        query : ResearchQuery
            The original research query.
        mandatory_access_filter : dict
            SECURITY FIELD — forwarded unmodified to any retrieval call this
            agent may issue.  NER itself is retrieval-free, but the field is
            retained in the return payload for the orchestrator to audit.
        prior_results : list[dict]
            Structured outputs from upstream sub-agents; passages are extracted
            from the ``passages`` key of each result dict.

        Returns
        -------
        dict
            ``agent_id``        — "ner_extraction"
            ``entities``        — list of serialised ExtractedEntity dicts
            ``entity_count``    — number of validated entities
            ``source_passages`` — number of input passages processed
            ``mandatory_access_filter`` — echoed back for orchestrator audit
        """
        # ------------------------------------------------------------------
        # 1. Collect text passages from prior sub-agent results
        # ------------------------------------------------------------------
        passages: list[str] = []
        for result in prior_results:
            for passage in result.get("passages", []):
                if isinstance(passage, str) and passage.strip():
                    passages.append(passage.strip())

        if not passages:
            logger.info(
                "NERExtractionAgent: no passages from prior results — returning empty entity list"
            )
            return {
                "agent_id": self.agent_id,
                "entities": [],
                "entity_count": 0,
                "source_passages": 0,
                # SECURITY: access filter echoed so orchestrator can audit it
                "mandatory_access_filter": mandatory_access_filter,
            }

        # ------------------------------------------------------------------
        # 2. Build extraction prompt from collected passages
        # ------------------------------------------------------------------
        numbered = "\n\n".join(
            f"[Passage {i + 1}]\n{p}" for i, p in enumerate(passages)
        )
        user_message = (
            f"Extract all biomedical entities from the following passages:\n\n"
            f"{numbered}"
        )

        # ------------------------------------------------------------------
        # 3. Invoke Nova 2 Lite via Strands / LiteLLM
        # ------------------------------------------------------------------
        logger.info(
            "NERExtractionAgent: invoking ner-extraction model on %d passage(s)",
            len(passages),
        )
        response = self._agent(user_message)

        # Strands returns the last assistant message text via str(response)
        raw_text: str = str(response)

        # ------------------------------------------------------------------
        # 4. Parse and validate structured output
        # ------------------------------------------------------------------
        entities = _parse_llm_response(raw_text)

        logger.info(
            "NERExtractionAgent: extracted %d valid entities from %d passages",
            len(entities),
            len(passages),
        )

        return {
            "agent_id": self.agent_id,
            "entities": [asdict(e) for e in entities],
            "entity_count": len(entities),
            "source_passages": len(passages),
            # SECURITY: access filter echoed so orchestrator can audit it
            "mandatory_access_filter": mandatory_access_filter,
        }
