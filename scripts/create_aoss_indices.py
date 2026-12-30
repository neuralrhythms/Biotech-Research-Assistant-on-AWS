import os
"""
Post-deploy script: creates k-NN indices in the OpenSearch Serverless collection.

Run after BiomedPhase1-BiomedVectorStoreStack is deployed:
    pip install opensearch-py requests-aws4auth
    python scripts/create_aoss_indices.py

Requires:
- AWS credentials with aoss:APIAccessAll + aoss:DashboardsAccessAll
- Principal must be in the AOSS data access policy
- For IAM users: assumes the biomed-aoss-admin role (must have aoss permissions)
"""

import boto3
import json
import sys
import time
from opensearchpy import OpenSearch, RequestsHttpConnection, AWSV4SignerAuth

REGION = "us-east-1"
COLLECTION_NAME = "biomed-vectors"
ADMIN_ROLE_ARN = f"arn:aws:iam::{os.environ.get('AWS_ACCOUNT_ID', '')}:role/biomed-aoss-admin"
INDICES = ["pubmed_literature", "clinical_trials", "regulatory_docs", "internal_knowledge"]
EMBEDDING_DIMENSION = 1024

# Bedrock Knowledge Bases requires FAISS engine for kNN vector indices.
INDEX_MAPPING = {
    "settings": {"index.knn": True},
    "mappings": {
        "properties": {
            "document_id": {"type": "keyword"},
            "chunk_index":  {"type": "integer"},
            "text":         {"type": "text"},
            "embedding": {
                "type": "knn_vector",
                "dimension": EMBEDDING_DIMENSION,
                "method": {
                    "engine": "faiss",
                    "name": "hnsw",
                    "space_type": "l2",
                }
            },
            "corpus":       {"type": "keyword"},
            "source":       {"type": "keyword"},
            "access_tier":  {"type": "keyword"},
            "s3_key":       {"type": "keyword"},
        }
    },
}


def get_session() -> boto3.Session:
    """Return a session with role credentials if caller is an IAM user."""
    sts = boto3.client("sts", region_name=REGION)
    arn = sts.get_caller_identity()["Arn"]
    print(f"Caller: {arn}")
    if ":user/" in arn:
        print(f"IAM user — assuming {ADMIN_ROLE_ARN}...")
        assumed = sts.assume_role(RoleArn=ADMIN_ROLE_ARN, RoleSessionName="aoss-index-creator")
        c = assumed["Credentials"]
        return boto3.Session(
            aws_access_key_id=c["AccessKeyId"],
            aws_secret_access_key=c["SecretAccessKey"],
            aws_session_token=c["SessionToken"],
        )
    return boto3.Session()


def get_collection_endpoint() -> str:
    aoss = boto3.client("opensearchserverless", region_name=REGION)
    for i in range(30):
        resp = aoss.batch_get_collection(names=[COLLECTION_NAME])
        items = resp.get("collectionDetails", [])
        if items and items[0].get("status") == "ACTIVE":
            return items[0]["collectionEndpoint"].replace("https://", "")
        print(f"  Waiting for ACTIVE state ({i+1}/30)...")
        time.sleep(10)
    print("Collection did not become ACTIVE. Deploy the stack first.")
    sys.exit(1)


def main():
    print("=== AOSS Index Creator ===")
    session = get_session()
    credentials = session.get_credentials()
    auth = AWSV4SignerAuth(credentials, REGION, "aoss")

    print("\nGetting collection endpoint...")
    endpoint = get_collection_endpoint()
    print(f"  {endpoint}")

    client = OpenSearch(
        hosts=[{"host": endpoint, "port": 443}],
        http_auth=auth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        pool_maxsize=20,
    )

    print("\nCreating indices...")
    for index in INDICES:
        if client.indices.exists(index=index):
            print(f"  ⏭  {index}: already exists")
        else:
            resp = client.indices.create(index=index, body=INDEX_MAPPING)
            print(f"  ✅ {index}: {resp.get('acknowledged')}")

    print("\nDone.")


if __name__ == "__main__":
    main()
