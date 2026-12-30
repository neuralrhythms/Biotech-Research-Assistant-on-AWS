"""
CDK application entry point for the Biomedical Research Assistant.

Stacks are organised into CDK Stages, one per development phase.
Each stage can be deployed or destroyed independently:

    cdk deploy "BiomedPhase1/*"    # Deploy all Phase 1 stacks
    cdk destroy "BiomedPhase2/*"   # Tear down Phase 2 only
    cdk deploy BiomedPhase1/BiomedVectorStoreStack  # Single stack

Stage layout:
  Phase 1 — Enterprise Core (RAG + Agents + MCP + Demo UI)
    BiomedNetworkStack        — shared VPC, subnets, security groups
    BiomedIngestionStack      — S3, EventBridge, Step Functions, Lambda, DynamoDB
    BiomedAccessPolicyStack   — DynamoDB RBAC access policy table
    BiomedVectorStoreStack    — OpenSearch Serverless collection + k-NN indices
    BiomedKnowledgeBaseStack  — Bedrock Knowledge Bases (4 corpora)
    BiomedGatewayStack        — LiteLLM ECS Fargate service + internal ALB
    BiomedMcpStack            — MCP Lambda functions (PubMed, arXiv, etc.)
    BiomedAgentStack          — Bedrock AgentCore agents

  Phase 2 — Access and API Layer
    BiomedApiStack            — API Gateway REST API + Cognito user pool

  Phase 3 — UI Layer
    BiomedUiStack             — React SPA on CloudFront + S3

  Phase 4 — Governance and Observability
    BiomedGovernanceStack     — Guardrails, KMS, CloudTrail, X-Ray, CloudWatch

Account and region are read from CDK_DEFAULT_ACCOUNT / CDK_DEFAULT_REGION
environment variables set by `cdk bootstrap`. No values are hardcoded.
"""

import os
import aws_cdk as cdk

from infrastructure.stacks import (
    NetworkStack,
    IngestionStack,
    VectorStoreStack,
    KnowledgeBaseStack,
    AgentStack,
    GatewayStack,
    DemoStack,
    AccessPolicyStack,
    McpStack,
)

app = cdk.App()

env = cdk.Environment(
    account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
    region=os.environ.get("CDK_DEFAULT_REGION"),
)


# ---------------------------------------------------------------------------
# Phase 1 — Enterprise Core
# Deploy:  cdk deploy "BiomedPhase1/*"
# Destroy: cdk destroy "BiomedPhase1/*"
# ---------------------------------------------------------------------------
class Phase1Stage(cdk.Stage):
    """Enterprise core: ingestion pipeline, vector store, agents, MCP, demo UI."""

    def __init__(self, scope: cdk.App, stage_id: str, **kwargs) -> None:
        super().__init__(scope, stage_id, **kwargs)

        network = NetworkStack(
            self,
            "BiomedNetworkStack",
            env=env,
            description="Shared VPC, subnets, and security groups",
        )

        ingestion = IngestionStack(
            self,
            "BiomedIngestionStack",
            network_stack=network,
            env=env,
            description="Data ingestion pipeline: S3, EventBridge, Step Functions, Lambda, DynamoDB",
        )
        ingestion.add_stack_dependency(network)

        # Standalone — no cross-stack dependencies
        AccessPolicyStack(
            self,
            "BiomedAccessPolicyStack",
            env=env,
            description="DynamoDB RBAC access policy table: Cognito group → allowed access tiers",
        )

        vector_store = VectorStoreStack(
            self,
            "BiomedVectorStoreStack",
            network_stack=network,
            ingestion_stack=ingestion,
            env=env,
            description="OpenSearch Serverless collection and k-NN indices (4 corpora)",
        )
        vector_store.add_stack_dependency(network)
        vector_store.add_stack_dependency(ingestion)

        knowledge_base = KnowledgeBaseStack(
            self,
            "BiomedKnowledgeBaseStack",
            vector_store_stack=vector_store,
            ingestion_stack=ingestion,
            env=env,
            description="Bedrock Knowledge Bases: 4 corpora backed by OpenSearch Serverless",
        )
        knowledge_base.add_stack_dependency(vector_store)
        knowledge_base.add_stack_dependency(ingestion)

        gateway = GatewayStack(
            self,
            "BiomedGatewayStack",
            network_stack=network,
            env=env,
            description="LiteLLM model gateway: ECR, ECS Fargate service, internal ALB",
        )
        gateway.add_stack_dependency(network)

        mcp = McpStack(
            self,
            "BiomedMcpStack",
            network_stack=network,
            env=env,
            description="MCP server Lambda functions: PubMed, arXiv, ClinicalTrials.gov, ChEMBL, Tavily",
        )
        mcp.add_stack_dependency(network)

        agent = AgentStack(
            self,
            "BiomedAgentStack",
            network_stack=network,
            vector_store_stack=vector_store,
            env=env,
            description="Bedrock AgentCore agents: orchestrator + 6 sub-agents",
        )
        agent.add_stack_dependency(knowledge_base)
        agent.add_stack_dependency(gateway)
        agent.add_stack_dependency(mcp)

        # Streamlit demo UI — Phase 1 only; replaced by React SPA in Phase 3
        demo = DemoStack(
            self,
            "BiomedDemoStack",
            network_stack=network,
            agent_stack=agent,
            env=env,
            description="Phase 1 demo: Streamlit UI scaffolding (replaced by React SPA in Phase 3)",
        )
        demo.add_stack_dependency(agent)


# ---------------------------------------------------------------------------
# Phase 2 — Access and API Layer
# Deploy:  cdk deploy "BiomedPhase2/*"
# Destroy: cdk destroy "BiomedPhase2/*"
# ---------------------------------------------------------------------------
class Phase2Stage(cdk.Stage):
    """Authenticated REST API: API Gateway + Cognito + access tier mapping."""

    def __init__(self, scope: cdk.App, stage_id: str, **kwargs) -> None:
        super().__init__(scope, stage_id, **kwargs)
        # BiomedApiStack will be added in Phase 2 implementation tasks
        pass


# ---------------------------------------------------------------------------
# Phase 3 — UI Layer
# Deploy:  cdk deploy "BiomedPhase3/*"
# Destroy: cdk destroy "BiomedPhase3/*"
# ---------------------------------------------------------------------------
class Phase3Stage(cdk.Stage):
    """Production UI: React SPA on CloudFront + S3."""

    def __init__(self, scope: cdk.App, stage_id: str, **kwargs) -> None:
        super().__init__(scope, stage_id, **kwargs)
        # BiomedUiStack will be added in Phase 3 implementation tasks
        pass


# ---------------------------------------------------------------------------
# Phase 4 — Governance and Observability
# Deploy:  cdk deploy "BiomedPhase4/*"
# Destroy: cdk destroy "BiomedPhase4/*"
# ---------------------------------------------------------------------------
class Phase4Stage(cdk.Stage):
    """Production hardening: Guardrails, KMS, IAM, CloudTrail, X-Ray, CloudWatch."""

    def __init__(self, scope: cdk.App, stage_id: str, **kwargs) -> None:
        super().__init__(scope, stage_id, **kwargs)
        # BiomedGovernanceStack will be added in Phase 4 implementation tasks
        pass


# ---------------------------------------------------------------------------
# Instantiate all stages
# ---------------------------------------------------------------------------
Phase1Stage(app, "BiomedPhase1", env=env)
Phase2Stage(app, "BiomedPhase2", env=env)
Phase3Stage(app, "BiomedPhase3", env=env)
Phase4Stage(app, "BiomedPhase4", env=env)

app.synth()
