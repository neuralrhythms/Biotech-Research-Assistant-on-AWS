"""
Internal Knowledge sub-agent for the Biomedical Research Assistant.

Searches the ``internal_knowledge`` Bedrock Knowledge Base for proprietary
research content.  Built with the Strands Agents SDK, served on Amazon Bedrock
AgentCore, and driven by the ``lightweight`` model alias (Nova 2 Lite via
LiteLLM at the internal ALB).

Security contract
-----------------
``mandatory_access_filter`` is forwarded unmodified to every retrieval call.
Internal documents are subject to the same access-tier enforcement as all
external corpora — the filter must not be relaxed.

Environment variables
---------------------
LITELLM_API_BASE
    URL of the internal ALB exposing the LiteLLM ECS service
    (e.g. ``http://internal-alb.example.internal:4000``).
LITELLM_API_KEY
    API key for the LiteLLM gateway (retrieved from Secrets Manager at startup).
INTERNAL_KB_ID
    Bedrock Knowledge Base ID for the ``internal_knowledge`` corpus.
AWS_REGION
    AWS region for the Bedrock Agent Runtime client (defaults to
    ``us-east-1`` if not set).
"""

from __future__ import annotations

import os

import boto3
from strands import Agent, tool
from strands.models import LiteLLMModel
from bedrock_agentcore import BedrockAgentCoreApp

from src.agents.base_sub_agent import SubAgentBase
from src.models import ResearchQuery


# ---------------------------------------------------------------------------
# Strands tool — Bedrock Knowledge Base retrieval
# ---------------------------------------------------------------------------

def _make_internal_knowledge_tool(knowledge_base_id: str, bedrock_client):
    """
    Build the ``internal_knowledge`` Strands tool bound to a specific KB ID
    and boto3 client.

    Returning a closure keeps the tool stateless from Strands' perspective
    while injecting the runtime dependencies.

    Parameters
    ----------
    knowledge_base_id : str
        Bedrock Knowledge Base ID for the internal_knowledge corpus.
    bedrock_client :
        Pre-constructed ``boto3`` Bedrock Agent Runtime client.
    """

    @tool
    def internal_knowledge(
        query: str,
        mandatory_access_filter: dict,
        number_of_results: int = 10,
    ) -> list[dict]:
        """
        Retrieve documents from the internal_knowledge Bedrock Knowledge Base.

        The ``mandatory_access_filter`` is applied on every retrieval call and
        cannot be omitted.  Pass it unmodified from the sub-agent's
        ``_run`` arguments.

        Parameters
        ----------
        query : str
            Search query derived from the user's research question.
        mandatory_access_filter : dict
            SECURITY FIELD — forwarded unmodified to the KB retrieve call.
            Encodes the user's access tier derived from Cognito claims.
        number_of_results : int
            Maximum number of documents to retrieve; default 10.

        Returns
        -------
        list[dict]
            Retrieved document chunks, each containing ``content``,
            ``source_uri``, ``score``, and KB-supplied metadata.
        """
        if not mandatory_access_filter:
            raise ValueError(
                "mandatory_access_filter must not be empty. "
                "All internal_knowledge retrievals require an explicit "
                "access tier filter derived from Cognito claims."
            )

        # Build the KB metadata filter — access_filter entries take
        # precedence over any other criteria (deny-by-default).
        filter_conditions = [
            {"equals": {"key": k, "value": v}}
            for k, v in mandatory_access_filter.items()
        ]
        # Restrict to the internal_knowledge corpus.
        filter_conditions.append(
            {"equals": {"key": "corpus", "value": "internal_knowledge"}}
        )

        kb_filter: dict = (
            {"andAll": filter_conditions}
            if len(filter_conditions) > 1
            else filter_conditions[0]
        )

        response = bedrock_client.retrieve(
            knowledgeBaseId=knowledge_base_id,
            retrievalQuery={"text": query},
            retrievalConfiguration={
                "vectorSearchConfiguration": {
                    "numberOfResults": number_of_results,
                    "filter": kb_filter,
                }
            },
        )

        results = []
        for item in response.get("retrievalResults", []):
            content = item.get("content", {}).get("text", "")
            location = item.get("location", {})
            s3_loc = location.get("s3Location", {})
            metadata = item.get("metadata", {})
            results.append(
                {
                    "content": content,
                    "source_uri": s3_loc.get("uri", ""),
                    "score": item.get("score", 0.0),
                    "metadata": metadata,
                }
            )

        return results

    return internal_knowledge


# ---------------------------------------------------------------------------
# Sub-agent class
# ---------------------------------------------------------------------------

class InternalKnowledgeAgent(SubAgentBase):
    """
    Internal Knowledge sub-agent.

    Uses the Strands Agents SDK Agent backed by the ``lightweight`` LiteLLM
    model alias (Nova 2 Lite).  On every invocation the agent is given the
    ``internal_knowledge`` tool and the query context; it retrieves documents
    from the internal Bedrock Knowledge Base and returns a structured summary.

    Parameters
    ----------
    litellm_api_base : str
        URL of the internal ALB for the LiteLLM ECS service.
    litellm_api_key : str
        API key for the LiteLLM gateway.
    knowledge_base_id : str
        Bedrock Knowledge Base ID for the ``internal_knowledge`` corpus.
    aws_region : str
        AWS region for the Bedrock Agent Runtime client.
    """

    def __init__(
        self,
        litellm_api_base: str,
        litellm_api_key: str,
        knowledge_base_id: str,
        aws_region: str = "us-east-1",
    ) -> None:
        # Bedrock Agent Runtime client used by the tool closure.
        self._bedrock_client = boto3.client(
            "bedrock-agent-runtime", region_name=aws_region
        )

        # Build the KB tool bound to this instance's client and KB ID.
        self._kb_tool = _make_internal_knowledge_tool(
            knowledge_base_id=knowledge_base_id,
            bedrock_client=self._bedrock_client,
        )

        # LiteLLM model pointed at the internal ALB — model alias ``lightweight``
        # resolves to Nova 2 Lite (amazon.nova-2-lite-v1:0) in the LiteLLM
        # config.yaml served by the ECS gateway.
        self._model = LiteLLMModel(
            model_id="lightweight",
            api_base=litellm_api_base,
            api_key=litellm_api_key,
        )

    @property
    def agent_id(self) -> str:
        return "internal_knowledge"

    def _run(
        self,
        query: ResearchQuery,
        mandatory_access_filter: dict,
        prior_results: list[dict],
    ) -> dict:
        """
        Retrieve internal knowledge documents and return a structured result.

        Builds a one-shot Strands Agent with the ``internal_knowledge`` tool
        and a system prompt that instructs the model to search the KB and
        summarise relevant findings.  The agent is not reused across calls;
        a fresh Agent instance is created each invocation (stateless).

        Parameters
        ----------
        query : ResearchQuery
            The research query.
        mandatory_access_filter : dict
            SECURITY: forwarded unmodified to every ``internal_knowledge``
            tool call.  Never merged, overridden, or discarded here.
        prior_results : list[dict]
            Structured outputs from upstream sub-agents in the pipeline.

        Returns
        -------
        dict
            ``{"agent_id": "internal_knowledge", "findings": str,
               "documents": list[dict]}``
        """
        # Build the agent fresh per-invocation (AgentCore manages session state).
        agent = Agent(
            model=self._model,
            tools=[self._kb_tool],
            system_prompt=(
                "You are the Internal Knowledge sub-agent in a biomedical research "
                "pipeline.  Your only task is to retrieve and summarise relevant "
                "content from the company's internal Bedrock Knowledge Base using "
                "the internal_knowledge tool.\n\n"
                "SECURITY REQUIREMENT: You MUST pass mandatory_access_filter "
                "unmodified to every internal_knowledge tool call.  Never alter, "
                "omit, or override this field.\n\n"
                "Return a concise summary of the most relevant internal findings, "
                "citing the source URI of each document used."
            ),
        )

        # Construct the prompt, embedding the security-critical access filter
        # and the prior pipeline context so the agent can build on earlier work.
        prior_summary = (
            "\n".join(
                f"- {r.get('agent_id', 'unknown')}: {r.get('findings', '')}"
                for r in prior_results
            )
            if prior_results
            else "None"
        )

        prompt = (
            f"Research question: {query.text}\n\n"
            f"mandatory_access_filter (pass unmodified to every tool call): "
            f"{mandatory_access_filter}\n\n"
            f"Prior sub-agent findings:\n{prior_summary}\n\n"
            "Search the internal knowledge base and summarise relevant findings."
        )

        response = agent(prompt)

        # Extract document hits from tool call results if available, so the
        # orchestrator and synthesis agent can cite sources.
        documents: list[dict] = []
        for step in getattr(response, "metrics", {}).get("tool_calls", []):
            if step.get("name") == "internal_knowledge":
                result = step.get("result", [])
                if isinstance(result, list):
                    documents.extend(result)

        return {
            "agent_id": self.agent_id,
            "findings": str(response),
            "documents": documents,
        }


# ---------------------------------------------------------------------------
# Bedrock AgentCore registration
# ---------------------------------------------------------------------------

def _build_agent_from_env() -> InternalKnowledgeAgent:
    """
    Construct an InternalKnowledgeAgent from environment variables.

    Called once at AgentCore startup.  Missing required variables raise
    immediately so the deployment fails fast rather than at request time.
    """
    required = {
        "LITELLM_API_BASE": os.environ.get("LITELLM_API_BASE"),
        "LITELLM_API_KEY": os.environ.get("LITELLM_API_KEY"),
        "INTERNAL_KB_ID": os.environ.get("INTERNAL_KB_ID"),
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
        raise EnvironmentError(
            f"Required environment variables not set: {', '.join(missing)}"
        )

    return InternalKnowledgeAgent(
        litellm_api_base=required["LITELLM_API_BASE"],
        litellm_api_key=required["LITELLM_API_KEY"],
        knowledge_base_id=required["INTERNAL_KB_ID"],
        aws_region=os.environ.get("AWS_REGION", "us-east-1"),
    )


# AgentCore app — registers this module as a runnable AgentCore agent.
agentcore_app = BedrockAgentCoreApp()


@agentcore_app.entrypoint
def handle_invocation(payload: dict) -> dict:
    """
    AgentCore entrypoint for the Internal Knowledge sub-agent.

    Receives the JSON payload forwarded by AgentCore, constructs a
    ResearchQuery, and delegates to InternalKnowledgeAgent.invoke.

    Parameters
    ----------
    payload : dict
        AgentCore invocation payload; must contain ``query`` (a dict
        serialisable as ResearchQuery) and ``prior_results`` (list[dict]).

    Returns
    -------
    dict
        Structured result from InternalKnowledgeAgent._run.
    """
    agent = _build_agent_from_env()

    research_query = ResearchQuery(**payload["query"])
    prior_results: list[dict] = payload.get("prior_results", [])

    return agent.invoke(query=research_query, prior_results=prior_results)
