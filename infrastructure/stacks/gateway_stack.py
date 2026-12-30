"""
Gateway stack for the Biomedical Research Assistant.

Provisions the LiteLLM model gateway resources:
- ECR repository for the LiteLLM container image
- DockerImageAsset CDK construct that builds and pushes the LiteLLM image to ECR
  on every `cdk deploy` (Task 6.1)
- ECS Fargate cluster, task definition, and service (Task 6.2)
- Internal Application Load Balancer on port 4000, VPC-only (Task 6.2)
- IAM task role with Bedrock InvokeModel permissions for Nova Pro and Nova 2 Lite
- Auto-scaling: 2–6 tasks, target CPU 60%
- Secrets Manager wiring for LiteLLM API keys

The image is built from src/litellm/Dockerfile and config.yaml.
AWS CDK's docker_image_asset handles the build, tag, and push to ECR automatically.

Design ref: Model Gateway — ECS Fargate deployment topology in design.md
"""

import os

import aws_cdk as cdk
from aws_cdk import aws_ecr_assets as ecr_assets
from aws_cdk import aws_ecs as ecs
from aws_cdk import aws_elasticloadbalancingv2 as elbv2
from aws_cdk import aws_iam as iam
from aws_cdk import aws_logs as logs
from aws_cdk import aws_secretsmanager as secretsmanager
from constructs import Construct

from .network_stack import NetworkStack

# Absolute path to the LiteLLM container build context (Dockerfile + config.yaml).
_LITELLM_IMAGE_DIR = os.path.join(
    os.path.dirname(__file__),  # infrastructure/stacks/
    "..", "..",                 # project root
    "src", "litellm",
)

# LiteLLM container port (OpenAI-compatible API).
_LITELLM_PORT = 4000


class GatewayStack(cdk.Stack):
    """
    LiteLLM ECS Fargate service behind an internal ALB.

    Task 6.1:
      - `litellm_repository` — named ECR repository for versioned releases.
      - `litellm_image_asset` — DockerImageAsset that builds and pushes on deploy.

    Task 6.2:
      - ECS cluster, Fargate task definition (1 vCPU / 2 GB), and service.
      - Internal ALB on port 4000 — private to the VPC, no public exposure.
      - IAM task role granting Bedrock InvokeModel for Nova Pro and Nova 2 Lite.
      - Auto-scaling: 2–6 tasks, CPU target 60%.
      - Secrets Manager secret wired as an environment variable for LiteLLM API keys.

    Attributes
    ----------
    litellm_repository : ecr.Repository
        Named ECR repository that holds tagged LiteLLM releases.
    litellm_image_asset : ecr_assets.DockerImageAsset
        CDK asset that builds and pushes the LiteLLM Docker image on deploy.
    litellm_alb : elbv2.ApplicationLoadBalancer
        Internal ALB; accessible within the VPC on port 4000.
    litellm_alb_dns : str (token)
        DNS name of the internal ALB, exported for use by agents.

    Parameters
    ----------
    network_stack : NetworkStack
        Shared networking resources (VPC, security groups).
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        network_stack: NetworkStack,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        self.vpc = network_stack.vpc
        self.sg_litellm_alb = network_stack.sg_litellm_alb
        self.sg_ecs_tasks = network_stack.sg_ecs_tasks

        # ------------------------------------------------------------------
        # DockerImageAsset — builds src/litellm/Dockerfile and pushes to the
        # CDK-managed ECR repository on every `cdk deploy`.
        #
        # The build context is src/litellm/ which contains:
        #   - Dockerfile
        #   - config.yaml  (copied into the image at /app/config.yaml)
        #
        # CDK hashes the build context; the image is only rebuilt when the
        # Dockerfile or config.yaml changes.
        # ------------------------------------------------------------------
        self.litellm_image_asset = ecr_assets.DockerImageAsset(
            self,
            "LiteLlmImageAsset",
            directory=_LITELLM_IMAGE_DIR,
            build_args={},
            platform=ecr_assets.Platform.LINUX_AMD64,
        )

        # ------------------------------------------------------------------
        # Secrets Manager — LiteLLM API keys.
        # Stored as a JSON secret; individual keys are injected as env vars.
        # The secret value must be populated manually after first deployment
        # (or via a separate secrets bootstrap process).
        # ------------------------------------------------------------------
        self.litellm_api_keys_secret = secretsmanager.Secret(
            self,
            "LiteLlmApiKeysSecret",
            secret_name="biomedical/litellm/api-keys",
            description="LiteLLM master key (plain string value — not JSON)",
            removal_policy=cdk.RemovalPolicy.RETAIN,
        )

        # ------------------------------------------------------------------
        # ECS cluster — shared Fargate cluster for the LiteLLM service.
        # Container Insights enabled for CloudWatch metrics.
        # ------------------------------------------------------------------
        self.cluster = ecs.Cluster(
            self,
            "LiteLlmCluster",
            cluster_name="biomedical-litellm",
            vpc=self.vpc,
            container_insights=True,
        )

        # ------------------------------------------------------------------
        # IAM execution role — allows ECS to pull images from ECR and write
        # logs to CloudWatch. CDK creates this automatically via
        # task_definition.obtain_execution_role(), but we grant the secret
        # read permission here explicitly.
        # ------------------------------------------------------------------

        # IAM task role — runtime permissions for the LiteLLM container.
        # Grants Bedrock InvokeModel for Nova Pro and Nova 2 Lite only
        # (least-privilege: no wildcard model access).
        task_role = iam.Role(
            self,
            "LiteLlmTaskRole",
            role_name="biomedical-litellm-task-role",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            description="Runtime IAM role for LiteLLM ECS tasks; grants Bedrock InvokeModel",
        )

        # Grant InvokeModel only for the two approved Bedrock models.
        task_role.add_to_policy(
            iam.PolicyStatement(
                sid="BedrockInvokeModel",
                effect=iam.Effect.ALLOW,
                actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
                resources=[
                    # Nova Pro
                    f"arn:aws:bedrock:{self.region}::foundation-model/amazon.nova-pro-v1:0",
                    # Nova 2 Lite
                    f"arn:aws:bedrock:{self.region}::foundation-model/amazon.nova-2-lite-v1:0",
                ],
            )
        )

        # Allow the task role to read the API-keys secret at runtime.
        self.litellm_api_keys_secret.grant_read(task_role)

        # ------------------------------------------------------------------
        # CloudWatch log group — structured logs from the LiteLLM container.
        # ------------------------------------------------------------------
        log_group = logs.LogGroup(
            self,
            "LiteLlmLogGroup",
            log_group_name="/ecs/biomedical-litellm",
            retention=logs.RetentionDays.ONE_MONTH,
            removal_policy=cdk.RemovalPolicy.DESTROY,
        )

        # ------------------------------------------------------------------
        # Fargate task definition — 1 vCPU / 2 GB memory as per design spec.
        # ------------------------------------------------------------------
        task_definition = ecs.FargateTaskDefinition(
            self,
            "LiteLlmTaskDef",
            family="biomedical-litellm",
            cpu=1024,       # 1 vCPU
            memory_limit_mib=2048,  # 2 GB
            task_role=task_role,
        )

        # Grant the ECS execution role permission to pull the ECR image asset
        # and to read the secret (needed to inject secret env vars at startup).
        self.litellm_image_asset.repository.grant_pull(task_definition.obtain_execution_role())
        self.litellm_api_keys_secret.grant_read(task_definition.obtain_execution_role())

        # ------------------------------------------------------------------
        # Container definition — LiteLLM image with port mapping and secrets.
        # LITELLM_MASTER_KEY is injected from Secrets Manager so it never
        # appears in plaintext in the task definition or environment.
        # ------------------------------------------------------------------
        container = task_definition.add_container(
            "LiteLlmContainer",
            container_name="litellm",
            image=ecs.ContainerImage.from_docker_image_asset(self.litellm_image_asset),
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="litellm",
                log_group=log_group,
            ),
            # Inject the master key from Secrets Manager as an environment variable.
            secrets={
                "LITELLM_MASTER_KEY": ecs.Secret.from_secrets_manager(
                    self.litellm_api_keys_secret,
                ),
            },
            environment={
                # LiteLLM picks up config.yaml baked into the image at /app/config.yaml.
                "LITELLM_CONFIG_PATH": "/app/config.yaml",
            },

        )

        container.add_port_mappings(
            ecs.PortMapping(
                container_port=_LITELLM_PORT,
                protocol=ecs.Protocol.TCP,
                name="litellm-api",
            )
        )

        # ------------------------------------------------------------------
        # Internal Application Load Balancer — VPC-only, no public exposure.
        # Uses the ALB security group provisioned in NetworkStack.
        # ------------------------------------------------------------------
        self.litellm_alb = elbv2.ApplicationLoadBalancer(
            self,
            "LiteLlmAlb",
            load_balancer_name="biomedical-litellm-alb",
            vpc=self.vpc,
            internet_facing=False,          # internal — no public IP
            vpc_subnets={"subnet_type": cdk.aws_ec2.SubnetType.PRIVATE_WITH_EGRESS},
            security_group=self.sg_litellm_alb,
        )

        # HTTP listener on port 4000 (OpenAI-compatible endpoint).
        listener = self.litellm_alb.add_listener(
            "LiteLlmListener",
            port=_LITELLM_PORT,
            protocol=elbv2.ApplicationProtocol.HTTP,  # TLS terminated at agents; internal VPC traffic
            open=False,  # Security group controls inbound — do not open to 0.0.0.0/0
        )

        # ------------------------------------------------------------------
        # ECS Fargate service — minimum 2 tasks for HA, deployed across
        # private subnets in both AZs.
        # ------------------------------------------------------------------
        self.fargate_service = ecs.FargateService(
            self,
            "LiteLlmService",
            service_name="biomedical-litellm",
            cluster=self.cluster,
            task_definition=task_definition,
            desired_count=1,                # start with 1 task; scale up after healthy
            security_groups=[self.sg_ecs_tasks],
            vpc_subnets={"subnet_type": cdk.aws_ec2.SubnetType.PRIVATE_WITH_EGRESS},
            assign_public_ip=False,
            # Rolling update — replace tasks one at a time to avoid downtime.
            circuit_breaker=ecs.DeploymentCircuitBreaker(rollback=True),
            enable_execute_command=False,   # ECS Exec disabled in production
        )

        # Register the service as a target behind the ALB listener.
        listener.add_targets(
            "LiteLlmTargets",
            target_group_name="biomedical-litellm-tg",
            port=_LITELLM_PORT,
            protocol=elbv2.ApplicationProtocol.HTTP,
            targets=[self.fargate_service],
            health_check=elbv2.HealthCheck(
                path="/health/liveliness",
                port=str(_LITELLM_PORT),
                interval=cdk.Duration.seconds(30),
                timeout=cdk.Duration.seconds(10),
                healthy_http_codes="200-299",
                healthy_threshold_count=2,
                unhealthy_threshold_count=5,  # allow more time before marking unhealthy
            ),
            deregistration_delay=cdk.Duration.seconds(30),
        )

        # ------------------------------------------------------------------
        # Auto-scaling — 2–6 tasks, scale out when average CPU exceeds 60%.
        # ------------------------------------------------------------------
        scaling = self.fargate_service.auto_scale_task_count(
            min_capacity=2,
            max_capacity=6,
        )
        scaling.scale_on_cpu_utilization(
            "CpuScaling",
            target_utilization_percent=60,
            # Scale-out quickly; scale-in conservatively to avoid flapping.
            scale_in_cooldown=cdk.Duration.seconds(300),
            scale_out_cooldown=cdk.Duration.seconds(60),
        )

        # ------------------------------------------------------------------
        # Outputs
        # ------------------------------------------------------------------
        cdk.CfnOutput(
            self,
            "LiteLlmImageUri",
            value=self.litellm_image_asset.image_uri,
            export_name="BiomedLiteLlmImageUri",
            description="ECR URI of the built LiteLLM image (used by ECS task definition)",
        )
        cdk.CfnOutput(
            self,
            "LiteLlmAlbDns",
            value=self.litellm_alb.load_balancer_dns_name,
            export_name="BiomedLiteLlmAlbDns",
            description="Internal ALB DNS name; agents call http://<dns>:4000",
        )
        cdk.CfnOutput(
            self,
            "LiteLlmApiKeysSecretArn",
            value=self.litellm_api_keys_secret.secret_arn,
            export_name="BiomedLiteLlmApiKeysSecretArn",
            description="Secrets Manager ARN for LiteLLM API keys",
        )
