"""
Ingestion stack for the Biomedical Research Assistant.

Provisions all data ingestion pipeline resources:
  - S3 bucket for raw document storage (versioned, encrypted, lifecycle-managed)
  - DynamoDB table for document metadata (PK: doc#<id>, SK: meta#<version>)
  - Five Lambda functions — one per pipeline state:
      1. validate_classify  — reads S3 metadata, tags access_tier
      2. extract_chunk      — calls Bedrock Data Automation
      3. embed              — generates Nova Multimodal Embeddings
      4. index_opensearch   — bulk-indexes chunks into OpenSearch Serverless
      5. write_metadata     — writes DynamoDB metadata record
  - Step Functions Express Workflow state machine wiring all five states
    with per-state Catch → FailState
  - EventBridge scheduled rules (02:00 UTC) targeting the state machine for
    PubMed, arXiv, and ClinicalTrials nightly feed sync

Design ref: Data Ingestion Layer, Section 5a (access tier tagging).
"""

import aws_cdk as cdk
from aws_cdk import (
    aws_s3 as s3,
    aws_dynamodb as dynamodb,
    aws_events as events,
    aws_events_targets as targets,
    aws_iam as iam,
    aws_lambda as _lambda,
    aws_stepfunctions as sfn,
    aws_stepfunctions_tasks as sfn_tasks,
)
from constructs import Construct

from .network_stack import NetworkStack

# Path to Lambda handler source relative to the CDK app root.
_HANDLERS_PATH = "src/ingestion/handlers"


class IngestionStack(cdk.Stack):
    """
    Data ingestion pipeline stack.

    Depends on NetworkStack for VPC/security-group placement of Lambda functions.

    Attributes
    ----------
    raw_documents_bucket : s3.Bucket
        S3 bucket receiving raw inbound documents.
    document_metadata_table : dynamodb.Table
        DynamoDB table storing per-document operational metadata.
    ingestion_state_machine : sfn.StateMachine
        Step Functions Express Workflow orchestrating the five-state pipeline.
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
        self.sg_lambda = network_stack.sg_lambda

        # ------------------------------------------------------------------
        # S3 — raw document bucket
        # ------------------------------------------------------------------
        self.raw_documents_bucket = s3.Bucket(
            self,
            "RawDocumentsBucket",
            bucket_name=None,          # CDK-generated unique name
            versioned=True,
            encryption=s3.BucketEncryption.S3_MANAGED,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            removal_policy=cdk.RemovalPolicy.RETAIN,
            lifecycle_rules=[
                s3.LifecycleRule(
                    id="TransitionToIA",
                    enabled=True,
                    transitions=[
                        s3.Transition(
                            storage_class=s3.StorageClass.INFREQUENT_ACCESS,
                            transition_after=cdk.Duration.days(90),
                        )
                    ],
                )
            ],
        )

        # ------------------------------------------------------------------
        # DynamoDB — document metadata table
        #
        # Schema (design doc: Data Ingestion Layer + § 5a):
        #   PK: doc#<document_id>  (String)
        #   SK: meta#<version>     (String)
        #
        # Non-key attributes: source, corpus, ingest_timestamp, chunk_count,
        #                      status, s3_uri, access_tier
        # ------------------------------------------------------------------
        self.document_metadata_table = dynamodb.Table(
            self,
            "DocumentMetadataTable",
            table_name="DocumentMetadata",
            partition_key=dynamodb.Attribute(
                name="PK",
                type=dynamodb.AttributeType.STRING,
            ),
            sort_key=dynamodb.Attribute(
                name="SK",
                type=dynamodb.AttributeType.STRING,
            ),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            point_in_time_recovery=True,
            encryption=dynamodb.TableEncryption.AWS_MANAGED,
            removal_policy=cdk.RemovalPolicy.RETAIN,
        )

        # ------------------------------------------------------------------
        # Shared Lambda configuration
        # ------------------------------------------------------------------
        common_lambda_props = dict(
            runtime=_lambda.Runtime.PYTHON_3_12,
            memory_size=128,
            timeout=cdk.Duration.minutes(5),
            vpc=self.vpc,
            vpc_subnets=cdk.aws_ec2.SubnetSelection(
                subnet_type=cdk.aws_ec2.SubnetType.PRIVATE_WITH_EGRESS
            ),
            security_groups=[self.sg_lambda],
            environment={
                "DOCUMENT_METADATA_TABLE": self.document_metadata_table.table_name,
                "RAW_BUCKET": self.raw_documents_bucket.bucket_name,
                # OPENSEARCH_ENDPOINT is injected at deploy time via CfnParameter.
                # BDA_PROFILE_ARN removed — extract_chunk uses pdfplumber for MVP.
                # Swap back to BDA when a production profile ARN is available.
                "OPENSEARCH_ENDPOINT": cdk.CfnParameter(
                    self,
                    "OpenSearchEndpoint",
                    type="String",
                    description="Amazon OpenSearch Serverless collection endpoint URL",
                    default="https://855b71fxnc4115s4flgd.us-east-1.aoss.amazonaws.com",
                ).value_as_string,
            },
        )

        # ------------------------------------------------------------------
        # Lambda 1 — validate_classify
        # Needs: S3 GetObject / HeadObject on the raw bucket
        # ------------------------------------------------------------------
        _validate_role = iam.Role(self, "ValidateClassifyRole",
            role_name="biomed-ingest-validate-role",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaVPCAccessExecutionRole"),
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole"),
            ],
        )
        self.fn_validate_classify = _lambda.Function(
            self,
            "ValidateClassifyFn",
            role=_validate_role,
            handler="validate_classify.handler",
            code=_lambda.Code.from_asset(_HANDLERS_PATH),
            description="State 1: Validate document and read access_tier from S3 metadata",
            **{**common_lambda_props},
        )
        self.raw_documents_bucket.grant_read(self.fn_validate_classify)

        # ------------------------------------------------------------------
        # Lambda 2 — extract_chunk
        # Needs: S3 read + write (BDA output + chunks), Bedrock Data Automation
        # ------------------------------------------------------------------
        _extract_role = iam.Role(self, "ExtractChunkRole",
            role_name="biomed-ingest-extract-role",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaVPCAccessExecutionRole"),
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole"),
            ],
        )
        self.fn_extract_chunk = _lambda.Function(
            self,
            "ExtractChunkFn",
            role=_extract_role,
            handler="extract_chunk.handler",
            # Bundle with pip install to include pdfplumber dependency.
            # BDA (bedrock-data-automation-runtime) is not used in this MVP build;
            # pdfplumber replaces it for text extraction. See extract_chunk.py.
            code=_lambda.Code.from_asset(_HANDLERS_PATH),
            description="State 2: Extract text (pdfplumber MVP) and chunk into 1500-char segments",
            **{**common_lambda_props, "memory_size": 512, "timeout": cdk.Duration.minutes(10)},
        )
        self.raw_documents_bucket.grant_read_write(self.fn_extract_chunk)

        # ------------------------------------------------------------------
        # Lambda 3 — embed
        # Needs: S3 read + write (chunks → embeddings), Bedrock InvokeModel
        # ------------------------------------------------------------------
        _embed_role = iam.Role(self, "EmbedRole",
            role_name="biomed-ingest-embed-role",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaVPCAccessExecutionRole"),
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole"),
            ],
        )
        self.fn_embed = _lambda.Function(
            self,
            "EmbedFn",
            role=_embed_role,
            handler="embed.handler",
            code=_lambda.Code.from_asset(_HANDLERS_PATH),
            description="State 3: Generate Titan embeddings for each chunk",
            **{**common_lambda_props},
        )
        self.raw_documents_bucket.grant_read_write(self.fn_embed)
        self.fn_embed.add_to_role_policy(
            iam.PolicyStatement(
                sid="BedrockEmbeddings",
                actions=["bedrock:InvokeModel"],
                resources=[
                    # Nova Multimodal Embeddings model ARN pattern
                    "arn:aws:bedrock:*::foundation-model/amazon.titan-embed-text-v2:0"
                ],
            )
        )

        # ------------------------------------------------------------------
        # Lambda 4 — index_opensearch
        # Needs: S3 read (embeddings), OpenSearch Serverless aoss:APIAccessAll
        # ------------------------------------------------------------------
        _index_role = iam.Role(self, "IndexOpenSearchRole",
            role_name="biomed-ingest-index-role",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaVPCAccessExecutionRole"),
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole"),
            ],
        )
        self.fn_index_opensearch = _lambda.Function(
            self,
            "IndexOpenSearchFn",
            role=_index_role,
            handler="index_opensearch.handler",
            code=_lambda.Code.from_asset(_HANDLERS_PATH),
            description="State 4: Bulk-index embedded chunks into OpenSearch Serverless",
            **{**common_lambda_props},
        )
        self.raw_documents_bucket.grant_read(self.fn_index_opensearch)
        self.fn_index_opensearch.add_to_role_policy(
            iam.PolicyStatement(
                sid="OpenSearchServerlessAccess",
                actions=["aoss:APIAccessAll", "aoss:DashboardsAccessAll"],
                resources=["*"],  # Collection ARN bound via data access policy at deploy
            )
        )

        # ------------------------------------------------------------------
        # Lambda 5 — write_metadata
        # Needs: DynamoDB PutItem on DocumentMetadataTable
        # ------------------------------------------------------------------
        _write_role = iam.Role(self, "WriteMetadataRole",
            role_name="biomed-ingest-write-role",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaVPCAccessExecutionRole"),
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole"),
            ],
        )
        self.fn_write_metadata = _lambda.Function(
            self,
            "WriteMetadataFn",
            role=_write_role,
            handler="write_metadata.handler",
            code=_lambda.Code.from_asset(_HANDLERS_PATH),
            description="State 5: Write ingestion metadata record to DynamoDB",
            **{**common_lambda_props},
        )
        self.document_metadata_table.grant_write_data(self.fn_write_metadata)

        # ------------------------------------------------------------------
        # Step Functions — ingestion state machine
        #
        # Flow: validate_classify → extract_chunk → embed
        #       → index_opensearch → write_metadata
        # Each state has a Catch that transitions to a shared FailState on
        # any unhandled error (States.ALL).
        # ------------------------------------------------------------------

        # Terminal failure state
        fail_state = sfn.Fail(
            self,
            "IngestionFailed",
            error="IngestionPipelineError",
            cause="A pipeline state raised an unhandled exception",
        )

        def _lambda_invoke(construct_id: str, fn: _lambda.Function, comment: str) -> sfn_tasks.LambdaInvoke:
            """Return a LambdaInvoke task that passes its entire output payload forward."""
            return sfn_tasks.LambdaInvoke(
                self,
                construct_id,
                lambda_function=fn,
                # Pass the Lambda return value directly as the next state input.
                # output_path="$.Payload" unwraps the LambdaInvoke envelope so
                # the next state receives the Lambda's return dict at root ($).
                output_path="$.Payload",
                comment=comment,
            ).add_catch(fail_state, errors=["States.ALL"], result_path="$.error")

        step_validate = _lambda_invoke(
            "ValidateClassify",
            self.fn_validate_classify,
            "State 1: Validate document, read access_tier from S3 metadata",
        )
        step_extract = _lambda_invoke(
            "ExtractChunk",
            self.fn_extract_chunk,
            "State 2: Extract text via Bedrock Data Automation and chunk",
        )
        step_embed = _lambda_invoke(
            "Embed",
            self.fn_embed,
            "State 3: Generate Nova Multimodal Embeddings for each chunk",
        )
        step_index = _lambda_invoke(
            "IndexOpenSearch",
            self.fn_index_opensearch,
            "State 4: Bulk-index embedded chunks into OpenSearch Serverless",
        )
        step_write_metadata = _lambda_invoke(
            "WriteMetadata",
            self.fn_write_metadata,
            "State 5: Write ingestion metadata record to DynamoDB",
        )

        # Chain the states in pipeline order.
        pipeline_definition = (
            step_validate
            .next(step_extract)
            .next(step_embed)
            .next(step_index)
            .next(step_write_metadata)
        )

        self.ingestion_state_machine = sfn.StateMachine(
            self,
            "IngestionStateMachine",
            definition_body=sfn.DefinitionBody.from_chainable(pipeline_definition),
            # Express Workflow: high-throughput, up to 5-minute executions,
            # event-driven invocations from EventBridge.
            state_machine_type=sfn.StateMachineType.EXPRESS,
            timeout=cdk.Duration.minutes(30),
            tracing_enabled=True,
            logs=sfn.LogOptions(
                destination=cdk.aws_logs.LogGroup(
                    self,
                    "IngestionSfnLogGroup",
                    retention=cdk.aws_logs.RetentionDays.ONE_MONTH,
                    removal_policy=cdk.RemovalPolicy.DESTROY,
                ),
                level=sfn.LogLevel.ERROR,
                include_execution_data=False,
            ),
        )

        # ------------------------------------------------------------------
        # IAM — allow EventBridge to start the Express state machine
        # Express Workflows require StartExecution (not StartSyncExecution
        # for async invocation from EventBridge).
        # ------------------------------------------------------------------
        eventbridge_sfn_role = iam.Role(
            self,
            "EventBridgeSfnRole",
            assumed_by=iam.ServicePrincipal("scheduler.amazonaws.com"),
            description="Allows EventBridge Scheduler to start the ingestion state machine",
        )
        eventbridge_sfn_role.add_to_policy(
            iam.PolicyStatement(
                actions=["states:StartExecution"],
                resources=[self.ingestion_state_machine.state_machine_arn],
            )
        )

        # ------------------------------------------------------------------
        # EventBridge scheduled rules — nightly 02:00 UTC feed sync
        # ------------------------------------------------------------------
        nightly_schedule = events.Schedule.cron(hour="2", minute="0")

        feeds = [
            {
                "id": "PubMedSyncRule",
                "source": "pubmed",
                "description": "Nightly PubMed literature feed sync at 02:00 UTC",
                "detail": {"feed": "pubmed"},
            },
            {
                "id": "ArxivSyncRule",
                "source": "arxiv",
                "description": "Nightly arXiv preprint feed sync at 02:00 UTC",
                "detail": {"feed": "arxiv"},
            },
            {
                "id": "ClinicalTrialsSyncRule",
                "source": "clinicaltrials",
                "description": "Nightly ClinicalTrials.gov feed sync at 02:00 UTC",
                "detail": {"feed": "clinicaltrials"},
            },
        ]

        self.sync_rules: list[events.Rule] = []

        for feed in feeds:
            rule = events.Rule(
                self,
                feed["id"],
                schedule=nightly_schedule,
                description=feed["description"],
                targets=[
                    targets.SfnStateMachine(
                        self.ingestion_state_machine,
                        input=events.RuleTargetInput.from_object(feed["detail"]),
                        role=eventbridge_sfn_role,
                    )
                ],
            )
            self.sync_rules.append(rule)

        # ------------------------------------------------------------------
        # Outputs
        # ------------------------------------------------------------------
        cdk.CfnOutput(
            self,
            "IngestionStateMachineArn",
            value=self.ingestion_state_machine.state_machine_arn,
            description="ARN of the ingestion Step Functions Express state machine",
            export_name="BiomedIngestionStateMachineArn",
        )

        cdk.CfnOutput(
            self,
            "DocumentMetadataTableName",
            value=self.document_metadata_table.table_name,
            description="DynamoDB table for document ingestion metadata",
            export_name="BiomedDocumentMetadataTableName",
        )

        cdk.CfnOutput(
            self,
            "DocumentMetadataTableArn",
            value=self.document_metadata_table.table_arn,
            description="ARN of the document metadata DynamoDB table",
            export_name="BiomedDocumentMetadataTableArn",
        )

        cdk.CfnOutput(
            self,
            "RawDocumentsBucketName",
            value=self.raw_documents_bucket.bucket_name,
            description="S3 bucket for raw ingestion documents",
            export_name="BiomedRawDocumentsBucketName",
        )

        cdk.CfnOutput(
            self,
            "RawDocumentsBucketArn",
            value=self.raw_documents_bucket.bucket_arn,
            description="ARN of the raw documents S3 bucket",
            export_name="BiomedRawDocumentsBucketArn",
        )
