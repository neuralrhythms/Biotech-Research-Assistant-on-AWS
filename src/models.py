"""
Data models for the Biomedical Research Assistant.

Defines the core request/response contracts enforced at every API boundary
and propagated unchanged through the entire agent pipeline.
"""

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ResearchQuery:
    """
    Represents a user research query as it flows through the agent pipeline.

    Fields
    ------
    query_id : str
        UUID assigned at the API layer. Immutable after creation.
    user_id : str
        Cognito subject identifier of the requesting user.
    text : str
        Raw user question text.
    use_cases : list[str]
        Requested knowledge domains, e.g. ["literature", "regulatory"].
    filters : dict
        Research-intent filters supplied by the caller (corpus, date range, etc.).
        These are user-controllable.
    mandatory_access_filter : dict
        *** SECURITY FIELD — NEVER MODIFY OR OVERRIDE ***
        Access-tier filter derived exclusively from the user's Cognito group claims
        and injected by the API Gateway authoriser.  No query parameter, agent
        instruction, LLM output, or runtime logic may alter this value.
        It must be passed unmodified to every sub-agent invocation and to every
        retrieval call.  Any code path that ignores or overwrites this field
        VIOLATES the access-control guarantee of the system.
    timestamp : datetime
        UTC time the query was received at the API layer.
    """

    query_id: str
    user_id: str
    text: str
    use_cases: list[str]
    filters: dict
    # SECURITY: populated solely from Cognito claims by the API authoriser.
    # Must propagate unmodified through the entire pipeline — orchestrator,
    # all sub-agents, and all retrieval calls.  Never overridable.
    mandatory_access_filter: dict
    timestamp: datetime


@dataclass
class Citation:
    """A single source reference attached to a synthesised claim."""

    source_id: str    # PubMed PMID, NCT ID, internal doc ID, etc.
    source_type: str  # "pubmed" | "clinicaltrials" | "regulatory" | "internal"
    title: str
    url: str
    relevance: float  # reranker score [0.0, 1.0]


@dataclass
class Section:
    """A per-use-case structured output section within a ResearchResponse."""

    use_case: str
    content: str
    citations: list[Citation] = field(default_factory=list)


@dataclass
class ResearchResponse:
    """
    Structured response returned by the Synthesis agent to the API layer.

    Every factual claim in `summary` and `sections` must be backed by an
    entry in `citations` (source attribution invariant).
    """

    query_id: str           # matches the originating ResearchQuery.query_id
    summary: str            # synthesised narrative with inline citation refs
    sections: list[Section] # per-use-case structured output sections
    citations: list[Citation]  # mandatory — every claim backed by a source
    agents_used: list[str]  # audit trail of invoked sub-agents
    timestamp: datetime
