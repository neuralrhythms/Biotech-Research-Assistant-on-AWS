"""
Access policy stack for the Biomedical Research Assistant.

Provisions the DynamoDB access policy table used for document-level RBAC:

  Table name : AccessPolicy
  PK         : group#<cognito_group_name>  (String)
  SK         : policy#v1                   (String)
  Attributes : allowed_tiers (StringSet), description (String), last_updated (String)

A Custom Resource seeds the initial group-to-tier policy records so the
table is immediately usable after `cdk deploy` without a separate bootstrap
script.

Design ref: Section 5a — DynamoDB Access Policy Table.
"""

import json
from datetime import datetime, timezone

import aws_cdk as cdk
from aws_cdk import (
    aws_dynamodb as dynamodb,
    aws_iam as iam,
    aws_lambda as _lambda,
    custom_resources as cr,
)
from constructs import Construct


# ---------------------------------------------------------------------------
# Seed data — Cognito group → allowed access tiers
# Source: design.md § 5a and task 5.7 specification.
# ---------------------------------------------------------------------------
_SEED_POLICIES = [
    {
        "group": "researchers",
        "allowed_tiers": ["scientific"],
        "description": "Biomedical researchers: scientific literature access only",
    },
    {
        "group": "regulatory-affairs",
        "allowed_tiers": ["regulatory"],
        "description": "Regulatory affairs team: regulatory corpus access only",
    },
    {
        "group": "clinical-team",
        "allowed_tiers": ["clinical"],
        "description": "Clinical team: clinical trials corpus access only",
    },
    {
        "group": "management",
        "allowed_tiers": ["management"],
        "description": "Management: management-tier corpus access only",
    },
    {
        "group": "admins",
        "allowed_tiers": ["scientific", "regulatory", "clinical", "management"],
        "description": "Administrators: unrestricted access across all tiers",
    },
]

# ISO-8601 timestamp written to `last_updated` during seeding.
_SEED_TIMESTAMP = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AccessPolicyStack(cdk.Stack):
    """
    DynamoDB access policy table stack.

    Provisions the group-to-tier policy table and seeds the five initial
    Cognito group records via a CloudFormation Custom Resource.

    Attributes
    ----------
    access_policy_table : dynamodb.Table
        DynamoDB table that maps Cognito group names to allowed access tiers.
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ------------------------------------------------------------------
        # DynamoDB — access policy table
        #
        # Schema (design doc § 5a):
        #   PK : group#<cognito_group_name>  (String)
        #   SK : policy#v1                   (String)
        #
        # Non-key attributes:
        #   allowed_tiers  — StringSet of tier names
        #   description    — human-readable note
        #   last_updated   — ISO-8601 timestamp of last policy change
        # ------------------------------------------------------------------
        self.access_policy_table = dynamodb.Table(
            self,
            "AccessPolicyTable",
            table_name="AccessPolicy",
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
            # RETAIN so policy records survive a stack deletion.
            removal_policy=cdk.RemovalPolicy.RETAIN,
        )

        # ------------------------------------------------------------------
        # Seed Lambda — inline handler that BatchWrites the initial records.
        # Runs on Create and Update CloudFormation events only; Delete is a
        # no-op (table is RETAIN, records stay).
        # ------------------------------------------------------------------
        seed_handler_code = _build_seed_handler(_SEED_POLICIES, _SEED_TIMESTAMP)

        seed_fn = _lambda.Function(
            self,
            "AccessPolicySeedFn",
            runtime=_lambda.Runtime.PYTHON_3_12,
            handler="index.handler",
            code=_lambda.Code.from_inline(seed_handler_code),
            timeout=cdk.Duration.minutes(2),
            description="Seeds initial group access-policy records into AccessPolicy DynamoDB table",
            environment={
                "TABLE_NAME": self.access_policy_table.table_name,
            },
        )

        # Grant the seed Lambda write access to the policy table.
        self.access_policy_table.grant_write_data(seed_fn)

        # ------------------------------------------------------------------
        # Custom Resource — triggers seed_fn on deploy.
        # A change in `seed_records_hash` forces re-execution when the seed
        # data changes in future.
        # ------------------------------------------------------------------
        seed_provider = cr.Provider(
            self,
            "AccessPolicySeedProvider",
            on_event_handler=seed_fn,
        )

        cdk.CustomResource(
            self,
            "AccessPolicySeedResource",
            service_token=seed_provider.service_token,
            properties={
                # Changing this hash forces re-seed on `cdk deploy`.
                "seed_records_hash": _hash_seed(_SEED_POLICIES),
            },
            removal_policy=cdk.RemovalPolicy.DESTROY,
        )

        # ------------------------------------------------------------------
        # Outputs
        # ------------------------------------------------------------------
        cdk.CfnOutput(
            self,
            "AccessPolicyTableName",
            value=self.access_policy_table.table_name,
            description="DynamoDB table mapping Cognito groups to allowed access tiers",
            export_name="BiomedAccessPolicyTableName",
        )

        cdk.CfnOutput(
            self,
            "AccessPolicyTableArn",
            value=self.access_policy_table.table_arn,
            description="ARN of the access policy DynamoDB table",
            export_name="BiomedAccessPolicyTableArn",
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hash_seed(policies: list[dict]) -> str:
    """Return a stable short hash of the seed data for Custom Resource tracking."""
    import hashlib
    payload = json.dumps(policies, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _build_seed_handler(policies: list[dict], timestamp: str) -> str:
    """
    Return the inline Python source for the seed Lambda handler.

    The handler is generated here so the seed data lives in CDK Python rather
    than a separate asset file, keeping this stack self-contained.
    """
    # Serialise seed records to a Python literal that the generated handler
    # embeds directly — avoids any runtime dependency on external data files.
    seed_items = []
    for p in policies:
        tiers_repr = repr(p["allowed_tiers"])
        seed_items.append(
            {
                "PK": {"S": f"group#{p['group']}"},
                "SK": {"S": "policy#v1"},
                "allowed_tiers": {"SS": p["allowed_tiers"]},
                "description": {"S": p["description"]},
                "last_updated": {"S": timestamp},
            }
        )

    seed_items_json = json.dumps(seed_items, indent=4)

    return f"""
import json
import os
import boto3

SEED_ITEMS = {seed_items_json}

def handler(event, context):
    \"\"\"
    CloudFormation Custom Resource handler.

    On Create/Update: batch-writes seed policy records to the AccessPolicy table.
    On Delete: no-op (table uses RETAIN removal policy).
    \"\"\"
    request_type = event.get("RequestType", "")
    if request_type == "Delete":
        return {{"PhysicalResourceId": event.get("PhysicalResourceId", "AccessPolicySeed")}}

    table_name = os.environ["TABLE_NAME"]
    client = boto3.client("dynamodb")

    # BatchWriteItem accepts up to 25 items per call; seed set fits in one batch.
    request_items = [
        {{"PutRequest": {{"Item": item}}}}
        for item in SEED_ITEMS
    ]

    client.batch_write_item(
        RequestItems={{table_name: request_items}}
    )

    print(f"Seeded {{len(SEED_ITEMS)}} policy records into {{table_name}}")
    return {{"PhysicalResourceId": "AccessPolicySeed"}}
"""
