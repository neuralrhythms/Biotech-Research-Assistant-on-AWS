"""
Base class for all sub-agents in the Biomedical Research Assistant pipeline.

Every sub-agent (Literature, Clinical Trials, NER/Extraction, Regulatory,
Internal Knowledge) extends SubAgentBase.  The base class enforces the security
contract: mandatory_access_filter is extracted from the query once and passed
unmodified to every retrieval call.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import ResearchQuery


class SubAgentBase(ABC):
    """
    Abstract base for all pipeline sub-agents.

    Subclasses implement ``_run`` to perform domain-specific retrieval and
    reasoning.  They receive ``mandatory_access_filter`` as an explicit
    argument that must be forwarded to every retrieval call without alteration.
    """

    @property
    @abstractmethod
    def agent_id(self) -> str:
        """Unique identifier for this sub-agent (e.g. "literature")."""

    def invoke(self, query: ResearchQuery, prior_results: list[dict]) -> dict:
        """
        Invoke this sub-agent.

        Extracts ``mandatory_access_filter`` from the query and passes it
        unmodified to ``_run``.  Callers must not bypass this method.

        Parameters
        ----------
        query : ResearchQuery
            The research query.  ``query.mandatory_access_filter`` is treated
            as immutable and is never altered here.
        prior_results : list[dict]
            Structured outputs from earlier sub-agents in the pipeline.

        Returns
        -------
        dict
            Structured result for this sub-agent (domain-specific schema).
        """
        # SECURITY: extract once, pass explicitly — never allow _run to source
        # the access filter from anywhere other than the original query object.
        access_filter = query.mandatory_access_filter
        return self._run(query=query, mandatory_access_filter=access_filter, prior_results=prior_results)

    @abstractmethod
    def _run(
        self,
        query: ResearchQuery,
        mandatory_access_filter: dict,
        prior_results: list[dict],
    ) -> dict:
        """
        Domain-specific retrieval and reasoning logic.

        Parameters
        ----------
        query : ResearchQuery
            The research query.
        mandatory_access_filter : dict
            SECURITY FIELD — pass unmodified to every retrieval call.
            Never merge, override, or discard this value.
        prior_results : list[dict]
            Outputs from upstream sub-agents.

        Returns
        -------
        dict
            Structured result contributed by this sub-agent.
        """
