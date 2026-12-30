"""
Network stack for the Biomedical Research Assistant.

Provisions shared networking resources used across all other stacks:
- VPC with 2 Availability Zones (public + private subnets)
- Security group for the LiteLLM internal ALB
- Security group for ECS Fargate tasks
- Security group for Lambda functions

All other stacks import the VPC and security groups from this stack via
exported CloudFormation values, keeping dependencies explicit.
"""

import aws_cdk as cdk
from aws_cdk import aws_ec2 as ec2
from constructs import Construct


class NetworkStack(cdk.Stack):
    """
    Shared VPC and security group stack.

    Attributes
    ----------
    vpc : ec2.Vpc
        The shared VPC, accessible by dependent stacks.
    sg_litellm_alb : ec2.SecurityGroup
        Security group for the LiteLLM internal Application Load Balancer.
    sg_ecs_tasks : ec2.SecurityGroup
        Security group for ECS Fargate tasks (all agents + LiteLLM service).
    sg_lambda : ec2.SecurityGroup
        Security group for Lambda functions in the ingestion pipeline.
    """

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ------------------------------------------------------------------
        # VPC — 2 AZs, public + private subnets with NAT Gateway per AZ.
        # max_azs=2 keeps costs predictable while maintaining HA.
        # ------------------------------------------------------------------
        self.vpc = ec2.Vpc(
            self,
            "BiomedVpc",
            max_azs=2,
            nat_gateways=1,  # Single NAT gateway reduces cost; increase for prod HA
            subnet_configuration=[
                ec2.SubnetConfiguration(
                    name="Public",
                    subnet_type=ec2.SubnetType.PUBLIC,
                    cidr_mask=24,
                ),
                ec2.SubnetConfiguration(
                    name="Private",
                    subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS,
                    cidr_mask=24,
                ),
            ],
        )

        # ------------------------------------------------------------------
        # Security group: LiteLLM internal ALB
        # Accepts inbound on port 4000 (OpenAI-compatible) from within the VPC.
        # ------------------------------------------------------------------
        self.sg_litellm_alb = ec2.SecurityGroup(
            self,
            "SgLiteLlmAlb",
            vpc=self.vpc,
            description="LiteLLM internal ALB - allows inbound 4000 from VPC CIDR",
            allow_all_outbound=False,
        )
        self.sg_litellm_alb.add_ingress_rule(
            peer=ec2.Peer.ipv4(self.vpc.vpc_cidr_block),
            connection=ec2.Port.tcp(4000),
            description="Allow LiteLLM traffic from within VPC",
        )

        # ------------------------------------------------------------------
        # Security group: ECS Fargate tasks (agents + LiteLLM service)
        # Tasks need outbound HTTPS to call Bedrock and other AWS APIs.
        # ------------------------------------------------------------------
        self.sg_ecs_tasks = ec2.SecurityGroup(
            self,
            "SgEcsTasks",
            vpc=self.vpc,
            description="ECS Fargate tasks - outbound HTTPS to AWS APIs",
            allow_all_outbound=True,  # Fargate tasks need broad egress to Bedrock/S3
        )

        # Allow ECS tasks to receive traffic on port 4000 from the ALB
        self.sg_ecs_tasks.add_ingress_rule(
            peer=self.sg_litellm_alb,
            connection=ec2.Port.tcp(4000),
            description="Allow traffic from LiteLLM ALB to ECS tasks",
        )

        # ------------------------------------------------------------------
        # Security group: Lambda functions (ingestion pipeline)
        # Lambdas call OpenSearch Serverless and Bedrock over HTTPS.
        # ------------------------------------------------------------------
        self.sg_lambda = ec2.SecurityGroup(
            self,
            "SgLambda",
            vpc=self.vpc,
            description="Lambda ingestion functions - outbound HTTPS to AWS APIs",
            allow_all_outbound=True,
        )

        # ------------------------------------------------------------------
        # CloudFormation exports — allow cross-stack references without
        # tight coupling (dependent stacks import by export name).
        # ------------------------------------------------------------------
        cdk.CfnOutput(self, "VpcId", value=self.vpc.vpc_id, export_name="BiomedVpcId")
        cdk.CfnOutput(
            self,
            "SgLiteLlmAlbId",
            value=self.sg_litellm_alb.security_group_id,
            export_name="BiomedSgLiteLlmAlbId",
        )
        cdk.CfnOutput(
            self,
            "SgEcsTasksId",
            value=self.sg_ecs_tasks.security_group_id,
            export_name="BiomedSgEcsTasksId",
        )
        cdk.CfnOutput(
            self,
            "SgLambdaId",
            value=self.sg_lambda.security_group_id,
            export_name="BiomedSgLambdaId",
        )
