"""
MCP server stack for the Biomedical Research Assistant.

Deploys five MCP servers as AWS Lambda functions (Python 3.12, 512 MB, 60 s).
Each function implements the MCP tools/list and tools/call protocol and is
invoked by sub-agents via the Strands Agents MCP Lambda transport.

MCP servers:
  1. PubMedMcpFn        — NCBI PubMed E-utilities API
  2. ArxivMcpFn         — arXiv preprint API
  3. ClinicalTrialsMcpFn — ClinicalTrials.gov REST API v2
  4. ChemblMcpFn        — ChEMBL REST API (EBI)
  5. TavilyMcpFn        — Tavily web search (API key from Secrets Manager)

Design ref: Sub-Agents — MCP servers.
"""

import aws_cdk as cdk
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as _lambda
from aws_cdk import aws_secretsmanager as secretsmanager
from constructs import Construct

from .network_stack import NetworkStack

# Path to MCP server handler source, relative to the CDK app root.
_MCP_HANDLERS_PATH = "src/mcp_servers"

# Secret name for the Tavily API key stored in Secrets Manager.
_TAVILY_SECRET_NAME = "biomedical/tavily/api-key"

# Common Lambda configuration per design spec: Python 3.12, 512 MB, 60 s.
_COMMON = dict(
    runtime=_lambda.Runtime.PYTHON_3_12,
    memory_size=512,
    timeout=cdk.Duration.seconds(60),
)


class McpStack(cdk.Stack):
    """
    MCP server Lambda functions stack.

    Deploys all five MCP servers and exports their ARNs for use by the
    AgentStack when wiring sub-agent tool bindings.

    Parameters
    ----------
    network_stack : NetworkStack
        Shared networking resources (VPC, security groups) used to place
        Lambda functions in private subnets with outbound HTTPS egress.

    Attributes
    ----------
    fn_pubmed : _lambda.Function
        PubMed E-utilities MCP Lambda.
    fn_arxiv : _lambda.Function
        arXiv MCP Lambda.
    fn_clinical_trials : _lambda.Function
        ClinicalTrials.gov MCP Lambda.
    fn_chembl : _lambda.Function
        ChEMBL MCP Lambda.
    fn_tavily : _lambda.Function
        Tavily web search MCP Lambda.
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        network_stack: NetworkStack,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        vpc = network_stack.vpc
        sg_lambda = network_stack.sg_lambda

        # Subnet selection — private subnets provide outbound internet access
        # via the NAT gateway defined in NetworkStack.
        private_subnets = cdk.aws_ec2.SubnetSelection(
            subnet_type=cdk.aws_ec2.SubnetType.PRIVATE_WITH_EGRESS
        )

        # ------------------------------------------------------------------
        # 1. PubMed E-utilities MCP Lambda
        #
        # Outbound: HTTPS to eutils.ncbi.nlm.nih.gov (no AWS permissions needed)
        # ------------------------------------------------------------------
        self.fn_pubmed = _lambda.Function(
            self,
            "PubMedMcpFn",
            function_name="biomedical-mcp-pubmed",
            handler="pubmed.handler",
            code=_lambda.Code.from_asset(_MCP_HANDLERS_PATH),
            description="MCP server: PubMed E-utilities — search and fetch biomedical literature",
            vpc=vpc,
            vpc_subnets=private_subnets,
            security_groups=[sg_lambda],
            **_COMMON,
        )

        # ------------------------------------------------------------------
        # 2. arXiv MCP Lambda
        #
        # Outbound: HTTPS to export.arxiv.org (no AWS permissions needed)
        # ------------------------------------------------------------------
        self.fn_arxiv = _lambda.Function(
            self,
            "ArxivMcpFn",
            function_name="biomedical-mcp-arxiv",
            handler="arxiv.handler",
            code=_lambda.Code.from_asset(_MCP_HANDLERS_PATH),
            description="MCP server: arXiv — search biomedical and life-sciences preprints",
            vpc=vpc,
            vpc_subnets=private_subnets,
            security_groups=[sg_lambda],
            **_COMMON,
        )

        # ------------------------------------------------------------------
        # 3. ClinicalTrials.gov MCP Lambda
        #
        # Outbound: HTTPS to clinicaltrials.gov (no AWS permissions needed)
        # ------------------------------------------------------------------
        self.fn_clinical_trials = _lambda.Function(
            self,
            "ClinicalTrialsMcpFn",
            function_name="biomedical-mcp-clinical-trials",
            handler="clinical_trials.handler",
            code=_lambda.Code.from_asset(_MCP_HANDLERS_PATH),
            description="MCP server: ClinicalTrials.gov — search and fetch clinical study records",
            vpc=vpc,
            vpc_subnets=private_subnets,
            security_groups=[sg_lambda],
            **_COMMON,
        )

        # ------------------------------------------------------------------
        # 4. ChEMBL MCP Lambda
        #
        # Outbound: HTTPS to www.ebi.ac.uk (no AWS permissions needed)
        # ------------------------------------------------------------------
        self.fn_chembl = _lambda.Function(
            self,
            "ChemblMcpFn",
            function_name="biomedical-mcp-chembl",
            handler="chembl.handler",
            code=_lambda.Code.from_asset(_MCP_HANDLERS_PATH),
            description="MCP server: ChEMBL — compound, target, and bioactivity data (EBI)",
            vpc=vpc,
            vpc_subnets=private_subnets,
            security_groups=[sg_lambda],
            **_COMMON,
        )

        # ------------------------------------------------------------------
        # 5. Tavily web search MCP Lambda
        #
        # Requires Secrets Manager access to retrieve the Tavily API key.
        # The secret is retrieved at Lambda cold-start and cached in-process.
        # ------------------------------------------------------------------

        # Reference the existing Secrets Manager secret by name.
        # The secret must be created out-of-band (not provisioned by CDK) so
        # the actual key value is never stored in source control.
        tavily_secret = secretsmanager.Secret.from_secret_name_v2(
            self,
            "TavilySecret",
            secret_name=_TAVILY_SECRET_NAME,
        )

        self.fn_tavily = _lambda.Function(
            self,
            "TavilyMcpFn",
            function_name="biomedical-mcp-tavily",
            handler="tavily.handler",
            code=_lambda.Code.from_asset(_MCP_HANDLERS_PATH),
            description="MCP server: Tavily — web search for recent biomedical and regulatory content",
            vpc=vpc,
            vpc_subnets=private_subnets,
            security_groups=[sg_lambda],
            environment={
                # Secret name passed as env var; the handler resolves the value
                # via boto3 Secrets Manager client at cold-start.
                "TAVILY_SECRET_NAME": _TAVILY_SECRET_NAME,
            },
            **_COMMON,
        )

        # Grant the Tavily Lambda read access to the secret.
        # This adds secretsmanager:GetSecretValue to the Lambda execution role.
        tavily_secret.grant_read(self.fn_tavily)

        # ------------------------------------------------------------------
        # Grant each MCP Lambda an explicit allow for outbound HTTPS to
        # external APIs via the VPC NAT gateway.
        # No additional IAM permissions required — external API calls are
        # network-level, not IAM-controlled.
        # ------------------------------------------------------------------

        # ------------------------------------------------------------------
        # CloudFormation outputs — ARNs consumed by AgentStack for
        # sub-agent tool binding configuration.
        # ------------------------------------------------------------------
        mcp_functions = [
            ("PubMed", self.fn_pubmed),
            ("Arxiv", self.fn_arxiv),
            ("ClinicalTrials", self.fn_clinical_trials),
            ("Chembl", self.fn_chembl),
            ("Tavily", self.fn_tavily),
        ]

        for name, fn in mcp_functions:
            cdk.CfnOutput(
                self,
                f"{name}McpFunctionArn",
                value=fn.function_arn,
                description=f"ARN of the {name} MCP server Lambda function",
                export_name=f"biomedical-mcp-{name.lower()}-arn",
            )
            cdk.CfnOutput(
                self,
                f"{name}McpFunctionName",
                value=fn.function_name,
                description=f"Name of the {name} MCP server Lambda function",
                export_name=f"biomedical-mcp-{name.lower()}-name",
            )
