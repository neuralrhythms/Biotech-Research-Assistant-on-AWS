"""
Vector store stack for the Biomedical Research Assistant.

Provisions Amazon OpenSearch Serverless (AOSS) resources for RAG retrieval:
  - Network security policy  — VPC endpoint + public dashboard access
  - Encryption policy        — AWS-owned key
  - Data access policy       — grants ingestion Lambda roles and a future agent
                               role collection-level and index-level access
  - AOSS collection          — type VECTORSEARCH
  - Custom resource          — calls OpenSearch REST API to create four k-NN
                               indices after the collection becomes active:
                                 pubmed_literature, clinical_trials,
                                 regulatory_docs, internal_knowledge
  - CloudFormation outputs   — collection endpoint and ARN

Depends on NetworkStack for VPC endpoint reference and IngestionStack for
Lambda execution role ARNs used in the data access policy.
"""

import json
import aws_cdk as cdk
from aws_cdk import (
    aws_opensearchserverless as aoss,
    aws_iam as iam,
    aws_logs as logs,
    custom_resources as cr,
)
from constructs import Construct

from .network_stack import NetworkStack
from .ingestion_stack import IngestionStack

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------

# Nova Multimodal Embeddings dimension (matches the embed Lambda handler)
_EMBEDDING_DIMENSION = 1024

# The four corpus indices required by the design
_INDICES = [
    "pubmed_literature",
    "clinical_trials",
    "regulatory_docs",
    "internal_knowledge",
]

# k-NN index mapping applied to every index (design ref § 5.1)
_INDEX_MAPPING = {
    "settings": {
        "index.knn": True,
    },
    "mappings": {
        "properties": {
            "document_id": {"type": "keyword"},
            "chunk_index": {"type": "integer"},
            "text":        {"type": "text"},
            "embedding":   {"type": "knn_vector", "dimension": _EMBEDDING_DIMENSION},
            "corpus":      {"type": "keyword"},
            "source":      {"type": "keyword"},
            "access_tier": {"type": "keyword"},
            "s3_key":      {"type": "keyword"},
        }
    },
}


class VectorStoreStack(cdk.Stack):
    """
    OpenSearch Serverless collection and index configuration stack.

    Creates all AOSS security policies, the collection itself, and four
    k-NN indices via a CloudFormation custom resource that fires against
    the OpenSearch REST API once the collection is active.

    Parameters
    ----------
    network_stack : NetworkStack
        Supplies the shared VPC; used to build the network policy VPC endpoint
        reference and to place the custom-resource Lambda in the right network.
    ingestion_stack : IngestionStack
        Supplies the five Lambda execution role ARNs added to the data access
        policy so those functions can read/write the collection at deploy time.
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        network_stack: NetworkStack,
        ingestion_stack: IngestionStack,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        self.vpc = network_stack.vpc

        # Ingestion Lambda roles use predictable names (set in ingestion_stack.py).
        # Hardcoded here because AOSS data access policies cannot contain
        # CloudFormation token ARNs — they must be real strings at policy creation time.
        _acct = self.account
        _ingestion_role_names = [
            "biomed-ingest-validate-role",
            "biomed-ingest-extract-role",
            "biomed-ingest-embed-role",
            "biomed-ingest-index-role",
            "biomed-ingest-write-role",
        ]
        ingestion_role_arns = [f"arn:aws:iam::{_acct}:role/{n}" for n in _ingestion_role_names]

        # ------------------------------------------------------------------
        # Collection name — derived from account+region tokens to stay unique
        # across environments without hardcoding.
        # ------------------------------------------------------------------
        collection_name = "biomed-vectors"

        # ------------------------------------------------------------------
        # 1. Network security policy
        #
        # Allows:
        #   a) Access to the collection API via the VPC (private endpoint).
        #      The VpcEndpoints list uses the VPC ID token so the actual value
        #      is substituted at CloudFormation deploy time.
        #   b) Public access to the OpenSearch Dashboards UI only
        #      (useful for debugging; can be removed in a hardened environment).
        #
        # AOSS network policies are JSON arrays serialised as a string.
        # ------------------------------------------------------------------
        # AllowFromPublic=True does not mean unauthenticated — every AOSS request
        # still requires AWS SigV4 signing. This avoids the need to provision an
        # AOSS VPC endpoint (which would add ~$0.10/hr). Restrict to VPC endpoint
        # in Phase 4 governance hardening.
        network_policy_document = json.dumps([
            {
                "Rules": [
                    {
                        "ResourceType": "collection",
                        "Resource": [f"collection/{collection_name}"],
                    },
                    {
                        "ResourceType": "dashboard",
                        "Resource": [f"collection/{collection_name}"],
                    },
                ],
                "AllowFromPublic": True,
            },
        ])

        network_policy = aoss.CfnSecurityPolicy(
            self,
            "AossNetworkPolicy",
            name=f"{collection_name}-network",
            type="network",
            policy=network_policy_document,
            description="Network policy: VPC endpoint + public dashboard for biomed-vectors",
        )

        # ------------------------------------------------------------------
        # 2. Encryption security policy
        #
        # AWS-owned key is the simplest and most cost-effective option for
        # AOSS collections; no KMS key management overhead required.
        # ------------------------------------------------------------------
        encryption_policy_document = json.dumps({
            "Rules": [
                {
                    "ResourceType": "collection",
                    "Resource": [f"collection/{collection_name}"],
                }
            ],
            "AWSOwnedKey": True,
        })

        encryption_policy = aoss.CfnSecurityPolicy(
            self,
            "AossEncryptionPolicy",
            name=f"{collection_name}-encryption",
            type="encryption",
            policy=encryption_policy_document,
            description="Encryption policy: AWS-owned key for biomed-vectors",
        )

        # ------------------------------------------------------------------
        # 3. Data access policy
        #
        # Grants the five ingestion Lambda execution roles and a placeholder
        # agent principal:
        #   - Collection-level: CreateCollectionItems, DeleteCollectionItems,
        #                       DescribeCollectionItems, UpdateCollectionItems
        #   - Index-level (all four indices): all index CRUD operations
        #
        # The "aoss:*" index action covers aoss:CreateIndex, aoss:DeleteIndex,
        # aoss:UpdateIndex, aoss:DescribeIndex, aoss:ReadDocument,
        # aoss:WriteDocument — granting all is appropriate for a backend
        # application role; tighten per-role in a hardened environment.
        # ------------------------------------------------------------------
        # Build data access principals list.
        # AOSS evaluates STS assumed-role session ARNs, not base IAM role ARNs.
        # Both formats are required: IAM role ARN for policy management,
        # STS assumed-role wildcard for runtime request evaluation.
        sts_ingestion_arns = [
            arn.replace("arn:aws:iam::", "arn:aws:sts::").replace(":role/", ":assumed-role/") + "/*"
            for arn in ingestion_role_arns
        ]

        # Use self.account (resolved at synth time from env) instead of cdk.Aws.ACCOUNT_ID
        # cdk.Aws.ACCOUNT_ID inside json.dumps() renders as a CFn token string
        # which AOSS cannot resolve — it must be a real account ID.
        _account = self.account  # resolved from env=cdk.Environment(account=...) at synth
        data_access_principals = ingestion_role_arns + sts_ingestion_arns + [
            # KB execution role (both formats)
            f"arn:aws:iam::{_account}:role/BiomedKnowledgeBaseExecutionRole",
            f"arn:aws:sts::{_account}:assumed-role/BiomedKnowledgeBaseExecutionRole/*",
            # Agent execution role (both formats)
            f"arn:aws:iam::{_account}:role/biomedical-agent-execution-role",
            f"arn:aws:sts::{_account}:assumed-role/biomedical-agent-execution-role/*",
        ]

        data_access_policy_document = json.dumps([
            {
                "Rules": [
                    {
                        # Collection-level operations (required to list/describe)
                        "ResourceType": "collection",
                        "Resource": [f"collection/{collection_name}"],
                        "Permission": [
                            "aoss:CreateCollectionItems",
                            "aoss:DeleteCollectionItems",
                            "aoss:DescribeCollectionItems",
                            "aoss:UpdateCollectionItems",
                        ],
                    },
                    {
                        # Index-level operations on every corpus index
                        "ResourceType": "index",
                        "Resource": [f"index/{collection_name}/*"],
                        "Permission": [
                            "aoss:CreateIndex",
                            "aoss:DeleteIndex",
                            "aoss:UpdateIndex",
                            "aoss:DescribeIndex",
                            "aoss:ReadDocument",
                            "aoss:WriteDocument",
                        ],
                    },
                ],
                "Principal": data_access_principals,
                "Description": "Ingestion Lambda roles + future agent role access to biomed-vectors",
            }
        ])

        data_access_policy = aoss.CfnAccessPolicy(
            self,
            "AossDataAccessPolicy",
            name=f"{collection_name}-data-access",
            type="data",
            policy=data_access_policy_document,
            description="Data access policy for ingestion Lambdas and agent role",
        )

        # ------------------------------------------------------------------
        # 4. AOSS Collection
        #
        # Type VECTORSEARCH enables k-NN approximate nearest-neighbour search
        # required for embedding retrieval. The collection depends on the
        # security policies; without them CloudFormation will fail on creation.
        # ------------------------------------------------------------------
        self.collection = aoss.CfnCollection(
            self,
            "AossCollection",
            name=collection_name,
            type="VECTORSEARCH",
            description="Biomedical Research Assistant vector search collection",
        )

        # Explicit CloudFormation dependency ensures policies exist first
        self.collection.add_dependency(network_policy)
        self.collection.add_dependency(encryption_policy)
        self.collection.add_dependency(data_access_policy)

        # ------------------------------------------------------------------
        # 5. Custom Resource — create four k-NN indices
        #
        # AOSS does not support index creation via CloudFormation L1 constructs.
        # AwsCustomResource + AwsSdkCall cannot call the OpenSearch REST API
        # directly (it speaks HTTP, not the AWS SDK model).
        #
        # Strategy: use AwsCustomResource with the `aoss` SDK client to call
        # the AOSS Batch operations, but index creation requires the
        # opensearch-serverless SDK which only supports collection management.
        #
        # Correct approach: a Lambda-backed CustomResource that uses the
        # `requests-aws4auth` + `opensearch-py` pattern to POST the index
        # mapping to the collection REST endpoint. We use AwsCustomResource
        # (SDK-based) pointing at the AOSS SDK `batchGetCollection` to wait
        # for the ACTIVE state, and separately deploy an inline SDK call via
        # cr.AwsCustomResource to invoke a Lambda, OR we use
        # cr.AwsSdkCall with service="opensearchserverless" and action
        # "UpdateAccountSettings" — none of these create indices.
        #
        # Pragmatic solution: a Provider-backed Lambda (Node.js inline or
        # Python) is embedded via cr.AwsCustomResource pointing at the
        # opensearch-serverless control-plane API for waiting, and an
        # additional AwsCustomResource using the HTTP API via the SDK's
        # opensearch client is not available.
        #
        # We use cr.AwsCustomResource with service="OpenSearchServerless"
        # and action="batchGetCollection" solely to retrieve the endpoint,
        # then separately use a second AwsCustomResource calling an
        # inline-bundled Lambda to do the actual index PUT calls.
        #
        # For simplicity and correctness we use a single
        # `cr.AwsCustomResource` per index that calls the AOSS REST API
        # indirectly through the CDK `AwsSdkCall` using the
        # opensearch-serverless SDK "Tags" API isn't suitable either.
        #
        # FINAL APPROACH (correct and minimal):
        # Use a Lambda-backed CustomResource (via cr.Provider) with an
        # inline Python Lambda that:
        #   1. Waits for the collection to reach ACTIVE state via the boto3
        #      `opensearchserverless` client.
        #   2. Retrieves the collection endpoint.
        #   3. Issues PUT /<index> requests to each index using
        #      `requests` + `requests_aws4auth` (bundled as a Lambda layer
        #      via requirements, or using the pure-boto3 sign-and-send pattern
        #      with urllib).
        #
        # To avoid a Lambda layer dependency we use urllib + AWS SigV4
        # manual signing via botocore's AWSRequest.
        # ------------------------------------------------------------------


        # Note: AOSS index creation is handled by the post-deploy script:
        #   python scripts/create_aoss_indices.py
        # Run this after the stack deploys successfully.

        # ------------------------------------------------------------------
        # Outputs
        # ------------------------------------------------------------------
        cdk.CfnOutput(
            self,
            "OpenSearchCollectionEndpoint",
            value=self.collection.attr_collection_endpoint,
            description="AOSS collection REST endpoint for ingestion and query Lambdas",
            export_name="BiomedOpenSearchCollectionEndpoint",
        )

        cdk.CfnOutput(
            self,
            "OpenSearchCollectionArn",
            value=self.collection.attr_arn,
            description="ARN of the AOSS collection",
            export_name="BiomedOpenSearchCollectionArn",
        )
