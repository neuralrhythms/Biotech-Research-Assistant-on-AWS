"""
Knowledge Base stack for the Biomedical Research Assistant.

Provisions four Amazon Bedrock Knowledge Bases — one per corpus — each backed
by the shared OpenSearch Serverless collection and the ingestion S3 bucket:

  | Knowledge Base     | OpenSearch Index   | S3 Prefix           |
  |--------------------|--------------------|---------------------|
  | pubmed_literature  | pubmed_literature  | pubmed_literature/  |
  | clinical_trials    | clinical_trials    | clinical_trials/    |
  | regulatory_docs    | regulatory_docs    | regulatory_docs/    |
  | internal_knowledge | internal_knowledge | internal_knowledge/ |

Each Knowledge Base uses `amazon.titan-embed-text-v2:0` as the
embedding model (1024-dimensional vectors, matching the ingestion pipeline).

Depends on:
  - VectorStoreStack  — provides the AOSS collection ARN and endpoint
  - IngestionStack    — provides the raw documents S3 bucket

Design ref: RAG / Knowledge Layer — Amazon Bedrock Knowledge Bases (task 5.2)
"""

import json
import aws_cdk as cdk
from aws_cdk import (
    aws_bedrock as bedrock,
    aws_iam as iam,
    aws_opensearchserverless as aoss,
)
from constructs import Construct

from .vector_store_stack import VectorStoreStack
from .ingestion_stack import IngestionStack

# Embedding model used by all four Knowledge Bases (matches ingestion pipeline)
_EMBEDDING_MODEL_ARN = (
    "arn:aws:bedrock:{region}::foundation-model/"
    "amazon.titan-embed-text-v2:0"
)

# Nova Multimodal Embeddings dimension
_EMBEDDING_DIMENSION = 1024

# Collection name must match the value in VectorStoreStack
_COLLECTION_NAME = "biomed-vectors"

# Corpus definitions: (kb_id_suffix, index_name, s3_prefix, description)
_CORPORA = [
    (
        "PubMed",
        "pubmed_literature",
        "pubmed_literature/",
        "PubMed literature corpus",
    ),
    (
        "ClinicalTrials",
        "clinical_trials",
        "clinical_trials/",
        "ClinicalTrials.gov corpus",
    ),
    (
        "RegulatoryDocs",
        "regulatory_docs",
        "regulatory_docs/",
        "Regulatory documents corpus",
    ),
    (
        "InternalKnowledge",
        "internal_knowledge",
        "internal_knowledge/",
        "Internal knowledge corpus",
    ),
]


class KnowledgeBaseStack(cdk.Stack):
    """
    Bedrock Knowledge Base stack.

    Creates one ``CfnKnowledgeBase`` + ``CfnDataSource`` pair per corpus and
    a shared IAM execution role that grants the Knowledge Bases permission to:
      - Read objects from the ingestion S3 bucket
      - Call Bedrock InvokeModel for the Nova Multimodal Embeddings model
      - Read/write the OpenSearch Serverless collection via the AOSS API

    Parameters
    ----------
    vector_store_stack : VectorStoreStack
        Provides the AOSS collection ARN and endpoint used as the KB storage
        backend.
    ingestion_stack : IngestionStack
        Provides the raw documents S3 bucket (data source for each KB).
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        vector_store_stack: VectorStoreStack,
        ingestion_stack: IngestionStack,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        region = cdk.Aws.REGION
        account = cdk.Aws.ACCOUNT_ID

        # Resolve the embedding model ARN with the deployment region token
        embedding_model_arn = (
            f"arn:aws:bedrock:{region}::foundation-model/"
            "amazon.titan-embed-text-v2:0"
        )

        # S3 bucket reference from ingestion stack
        raw_bucket = ingestion_stack.raw_documents_bucket

        # AOSS collection ARN from vector store stack
        collection_arn = vector_store_stack.collection.attr_arn
        collection_endpoint = vector_store_stack.collection.attr_collection_endpoint

        # ------------------------------------------------------------------
        # Shared IAM execution role for all four Knowledge Bases
        #
        # Bedrock Knowledge Base service requires a role it can assume.
        # The role needs:
        #   1. S3 GetObject / ListBucket on the raw documents bucket
        #   2. bedrock:InvokeModel on the Nova Multimodal Embeddings model
        #   3. aoss:APIAccessAll on the AOSS collection (for index read/write)
        # ------------------------------------------------------------------
        self.kb_execution_role = iam.Role(
            self,
            "KnowledgeBaseExecutionRole",
            role_name="BiomedKnowledgeBaseExecutionRole",
            assumed_by=iam.ServicePrincipal(
                "bedrock.amazonaws.com",
                conditions={
                    # Restrict assumption to this account to prevent confused-deputy
                    "StringEquals": {"aws:SourceAccount": account},
                    "ArnLike": {
                        "aws:SourceArn": f"arn:aws:bedrock:{region}:{account}:knowledge-base/*"
                    },
                },
            ),
            description="Execution role shared by all Biomedical Research Assistant Knowledge Bases",
        )

        # S3 read permissions — scoped to the raw documents bucket
        self.kb_execution_role.add_to_policy(
            iam.PolicyStatement(
                sid="S3ReadRawDocuments",
                actions=["s3:GetObject", "s3:ListBucket"],
                resources=[
                    raw_bucket.bucket_arn,
                    f"{raw_bucket.bucket_arn}/*",
                ],
            )
        )

        # Bedrock embedding model invocation
        self.kb_execution_role.add_to_policy(
            iam.PolicyStatement(
                sid="BedrockEmbeddingModel",
                actions=["bedrock:InvokeModel"],
                resources=[
                    f"arn:aws:bedrock:{region}::foundation-model/"
                    "amazon.titan-embed-text-v2:0"
                ],
            )
        )

        # OpenSearch Serverless — collection-level and index-level access
        self.kb_execution_role.add_to_policy(
            iam.PolicyStatement(
                sid="AossCollectionAccess",
                actions=["aoss:APIAccessAll"],
                resources=[collection_arn],
            )
        )

        # ------------------------------------------------------------------
        # AOSS data access policy update
        #
        # Note: KB execution role is pre-registered in the AOSS data access policy
        # via scripts/create_aoss_indices.py before stack deployment.
        # CDK-managed AOSS access policies are avoided due to CloudFormation
        # token resolution issues with AOSS principal evaluation.

        # ------------------------------------------------------------------
        # Create one Knowledge Base + Data Source per corpus
        # ------------------------------------------------------------------
        self.knowledge_bases: dict[str, bedrock.CfnKnowledgeBase] = {}
        self.data_sources: dict[str, bedrock.CfnDataSource] = {}

        for kb_suffix, index_name, s3_prefix, description in _CORPORA:
            # ----------------------------------------------------------------
            # CfnKnowledgeBase — OpenSearch Serverless storage configuration
            # ----------------------------------------------------------------
            kb = bedrock.CfnKnowledgeBase(
                self,
                f"KnowledgeBase{kb_suffix}",
                name=f"biomed-{index_name.replace('_', '-')}",
                description=description,
                role_arn=self.kb_execution_role.role_arn,
                knowledge_base_configuration=bedrock.CfnKnowledgeBase.KnowledgeBaseConfigurationProperty(
                    type="VECTOR",
                    vector_knowledge_base_configuration=bedrock.CfnKnowledgeBase.VectorKnowledgeBaseConfigurationProperty(
                        embedding_model_arn=embedding_model_arn,
                        # Specify embedding model configuration for 1024-dim vectors
                        embedding_model_configuration=bedrock.CfnKnowledgeBase.EmbeddingModelConfigurationProperty(
                            bedrock_embedding_model_configuration=bedrock.CfnKnowledgeBase.BedrockEmbeddingModelConfigurationProperty(
                                dimensions=_EMBEDDING_DIMENSION,
                            )
                        ),
                    ),
                ),
                storage_configuration=bedrock.CfnKnowledgeBase.StorageConfigurationProperty(
                    type="OPENSEARCH_SERVERLESS",
                    opensearch_serverless_configuration=bedrock.CfnKnowledgeBase.OpenSearchServerlessConfigurationProperty(
                        collection_arn=collection_arn,
                        vector_index_name=index_name,
                        # Field mappings align with the index mapping in VectorStoreStack
                        field_mapping=bedrock.CfnKnowledgeBase.OpenSearchServerlessFieldMappingProperty(
                            vector_field="embedding",
                            text_field="text",
                            metadata_field="document_id",
                        ),
                    ),
                ),
            )

            # Explicitly depend on the DefaultPolicy (which attaches aoss:APIAccessAll)
            # so CloudFormation attaches the IAM policy BEFORE creating the Knowledge Base.
            # Without this, CFN creates the KB and IAM policy in parallel and the KB
            # fails with 403 because the role has no permissions yet.
            default_policy = self.kb_execution_role.node.find_child("DefaultPolicy")
            if default_policy:
                kb.add_dependency(default_policy.node.default_child)


            # ----------------------------------------------------------------
            # CfnDataSource — S3 source with corpus-specific prefix filter
            # ----------------------------------------------------------------
            ds = bedrock.CfnDataSource(
                self,
                f"DataSource{kb_suffix}",
                name=f"biomed-{index_name.replace('_', '-')}-s3",
                knowledge_base_id=kb.ref,
                data_source_configuration=bedrock.CfnDataSource.DataSourceConfigurationProperty(
                    type="S3",
                    s3_configuration=bedrock.CfnDataSource.S3DataSourceConfigurationProperty(
                        bucket_arn=raw_bucket.bucket_arn,
                        # Restrict this data source to the corpus-specific S3 prefix
                        inclusion_prefixes=[s3_prefix],
                    ),
                ),
                # Automatically chunk documents during sync
                vector_ingestion_configuration=bedrock.CfnDataSource.VectorIngestionConfigurationProperty(
                    chunking_configuration=bedrock.CfnDataSource.ChunkingConfigurationProperty(
                        chunking_strategy="FIXED_SIZE",
                        fixed_size_chunking_configuration=bedrock.CfnDataSource.FixedSizeChunkingConfigurationProperty(
                            max_tokens=512,
                            overlap_percentage=20,
                        ),
                    )
                ),
            )

            self.knowledge_bases[index_name] = kb
            self.data_sources[index_name] = ds

        # ------------------------------------------------------------------
        # CloudFormation outputs — KB IDs and ARNs for downstream stacks
        # ------------------------------------------------------------------
        for index_name, kb in self.knowledge_bases.items():
            safe_name = index_name.replace("_", "")  # e.g. pubmedliterature

            cdk.CfnOutput(
                self,
                f"KnowledgeBase{safe_name.title().replace(' ', '')}Id",
                value=kb.ref,
                description=f"Knowledge Base ID for {index_name}",
                export_name=f"Biomed{safe_name.title()}KbId",
            )

            cdk.CfnOutput(
                self,
                f"KnowledgeBase{safe_name.title().replace(' ', '')}Arn",
                value=kb.attr_knowledge_base_arn,
                description=f"Knowledge Base ARN for {index_name}",
                export_name=f"Biomed{safe_name.title()}KbArn",
            )
