"""
Demo stack for the Biomedical Research Assistant.

Placeholder stack for the presentation layer resources:
- S3 bucket for the React SPA static assets
- CloudFront distribution
- Amazon Cognito User Pool and App Client
- API Gateway REST API (Cognito JWT authoriser)

Resources will be added in subsequent implementation tasks.
"""

import aws_cdk as cdk
from constructs import Construct

from .network_stack import NetworkStack
from .agent_stack import AgentStack


class DemoStack(cdk.Stack):
    """
    Presentation layer stack (CloudFront/S3, Cognito, API Gateway).

    Depends on NetworkStack and AgentStack. The API Gateway routes
    authenticated requests to the AgentCore orchestrator.

    Parameters
    ----------
    network_stack : NetworkStack
        Shared networking resources.
    agent_stack : AgentStack
        Provides the AgentCore orchestrator endpoint for API Gateway routing.
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        network_stack: NetworkStack,
        agent_stack: AgentStack,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Presentation layer resources are defined in subsequent tasks.
        # This stack establishes the dependency chain on NetworkStack
        # and AgentStack.
        cdk.CfnOutput(
            self,
            "DemoStackReady",
            value="placeholder",
            description="Demo stack placeholder — resources added in later tasks",
        )
