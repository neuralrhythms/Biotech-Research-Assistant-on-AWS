"""
Agent stack for the Biomedical Research Assistant.

Provisions infrastructure supporting the Strands Agents runtime:
  - IAM execution role used by agents to invoke Bedrock models
  - Supporting IAM policies for Knowledge Base access

Note: Classic AWS::Bedrock::Agent (CfnAgent) is NOT used here — that service
is in maintenance mode and does not support new agent creation. Strands agents
run as Python applications and do not require CloudFormation registration.
Agents are deployed and invoked directly via the Strands SDK and AgentCore
runtime at application startup.

Design ref: Agent Orchestration Layer — Strands Agents SDK + Bedrock AgentCore
"""

import aws_cdk as cdk
from aws_cdk import aws_iam as iam
from constructs import Construct

from .network_stack import NetworkStack
from .vector_store_stack import VectorStoreStack


class AgentStack(cdk.Stack):
    """
    IAM and supporting infrastructure for Strands agents.

    Strands agents (orchestrator + 6 sub-agents) run as Python applications
    and are invoked via the AgentCore SDK. This stack provisions only the
    IAM execution role and policies they require at runtime.

    Attributes
    ----------
    agent_execution_role : iam.Role
        IAM role assumed by Strands agents to invoke Bedrock models and
        query Knowledge Bases. Referenced in agent runtime configuration.

    Parameters
    ----------
    network_stack : NetworkStack
        Shared networking resources.
    vector_store_stack : VectorStoreStack
        Provides Knowledge Base ARNs for IAM policy scoping.
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        network_stack: NetworkStack,
        vector_store_stack: VectorStoreStack,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ------------------------------------------------------------------
        # Shared agent execution role
        #
        # Strands agents assume this role at runtime to:
        #   1. Invoke Bedrock foundation models (via LiteLLM → Bedrock)
        #   2. Query Bedrock Knowledge Bases (retrieve API)
        #   3. Call AOSS collection directly for hybrid retrieval
        # ------------------------------------------------------------------
        self.agent_execution_role = iam.Role(
            self,
            "AgentExecutionRole",
            role_name="biomedical-agent-execution-role",
            assumed_by=iam.CompositePrincipal(
                iam.ServicePrincipal("bedrock.amazonaws.com"),
                iam.ServicePrincipal("lambda.amazonaws.com"),
            ),
            description="Runtime execution role for Biomedical Research Assistant Strands agents",
        )

        # Bedrock model invocation — Nova Pro and Nova 2 Lite
        self.agent_execution_role.add_to_policy(
            iam.PolicyStatement(
                sid="BedrockModelInvoke",
                actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
                resources=[
                    f"arn:aws:bedrock:{self.region}::foundation-model/amazon.nova-pro-v1:0",
                    f"arn:aws:bedrock:{self.region}::foundation-model/amazon.nova-2-lite-v1:0",
                ],
            )
        )

        # Bedrock Knowledge Base retrieval — all KBs in this account/region
        self.agent_execution_role.add_to_policy(
            iam.PolicyStatement(
                sid="BedrockKnowledgeBaseRetrieve",
                actions=[
                    "bedrock:Retrieve",
                    "bedrock:RetrieveAndGenerate",
                ],
                resources=[
                    f"arn:aws:bedrock:{self.region}:{self.account}:knowledge-base/*"
                ],
            )
        )

        # AOSS data plane access for hybrid retrieval
        self.agent_execution_role.add_to_policy(
            iam.PolicyStatement(
                sid="AossDataPlaneAccess",
                actions=[
                    "aoss:APIAccessAll", "aoss:DashboardsAccessAll",
                    "aoss:DashboardsAccessAll",
                ],
                resources=["*"],
            )
        )

        # ------------------------------------------------------------------
        # Outputs — role ARN used in agent runtime configuration
        # ------------------------------------------------------------------
        cdk.CfnOutput(
            self,
            "AgentExecutionRoleArn",
            value=self.agent_execution_role.role_arn,
            export_name="biomedical-agent-execution-role-arn",
            description="IAM role ARN for Strands agent runtime — set as AGENT_EXECUTION_ROLE_ARN env var",
        )

        cdk.CfnOutput(
            self,
            "AgentExecutionRoleName",
            value=self.agent_execution_role.role_name,
            export_name="biomedical-agent-execution-role-name",
            description="IAM role name for Strands agent runtime",
        )
