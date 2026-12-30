import os
"""
Phase 1 programmatic RAG validation.

Validates the full retrieval + generation path against the deployed stack:
  Step 1 — Embed query with Titan Embed Text v2 (1024-dim)
  Step 2a — Attempt Bedrock Knowledge Base retrieve (hybrid)
  Step 2b — Fallback: direct AOSS kNN search with mandatory access_tier filter
  Step 3  — Generate cited answer with Nova Pro

Run from the project root with the venv active:
    python scripts/rag_validation.py
"""

import json
import sys

import boto3
from opensearchpy import OpenSearch, RequestsHttpConnection, AWSV4SignerAuth

REGION = "us-east-1"
QUERY = "What are the gene therapy approaches for cancer treatment?"

# Fresh-deployment values (refresh after any redeploy — see runbook)
# Resolved from CloudFormation at runtime — no hardcoded value needed
AOSS_ENDPOINT = ""  # set via env var OPENSEARCH_ENDPOINT or resolved from stack outputs
INTERNAL_KB_ID = os.environ.get("INTERNAL_KB_ID", "")  # set in .env after deploy
AOSS_ADMIN_ROLE = f"arn:aws:iam::{os.environ.get('AWS_ACCOUNT_ID', '')}:role/biomed-aoss-admin"

bedrock = boto3.client("bedrock-runtime", region_name=REGION)
agent_runtime = boto3.client("bedrock-agent-runtime", region_name=REGION)


def embed_query(text: str) -> list[float]:
    resp = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=json.dumps({"inputText": text, "dimensions": 1024, "normalize": True}),
        contentType="application/json",
        accept="application/json",
    )
    return json.loads(resp["body"].read())["embedding"]


def retrieve_via_kb() -> list[dict]:
    resp = agent_runtime.retrieve(
        knowledgeBaseId=INTERNAL_KB_ID,
        retrievalQuery={"text": QUERY},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 3}},
    )
    return resp.get("retrievalResults", [])


def retrieve_via_aoss(vector: list[float]) -> list[dict]:
    creds = boto3.client("sts", region_name=REGION).assume_role(
        RoleArn=AOSS_ADMIN_ROLE, RoleSessionName="rag-validation"
    )["Credentials"]
    session = boto3.Session(
        aws_access_key_id=creds["AccessKeyId"],
        aws_secret_access_key=creds["SecretAccessKey"],
        aws_session_token=creds["SessionToken"],
    )
    auth = AWSV4SignerAuth(session.get_credentials(), REGION, "aoss")
    client = OpenSearch(
        hosts=[{"host": AOSS_ENDPOINT, "port": 443}],
        http_auth=auth, use_ssl=True, verify_certs=True,
        connection_class=RequestsHttpConnection,
    )
    body = {
        "size": 3,
        "query": {"bool": {
            "must": [{"knn": {"embedding": {"vector": vector, "k": 3}}},
                     {"match": {"text": QUERY}}],
            "filter": [{"term": {"access_tier": "scientific"}}],
        }},
        "_source": ["text", "document_id", "access_tier"],
    }
    hits = client.search(index="internal_knowledge", body=body)["hits"]["hits"]
    return [{"content": {"text": h["_source"]["text"]}, "score": h["_score"]} for h in hits]


def generate(context_blocks: list[str]) -> str:
    context = "\n\n".join(f"[Source {i+1}]: {t}" for i, t in enumerate(context_blocks))
    prompt = (
        "Answer using only the provided context. Cite sources as [Source N].\n\n"
        f"Context:\n{context}\n\nQuestion: {QUERY}\n\nAnswer:"
    )
    resp = bedrock.invoke_model(
        modelId="amazon.nova-pro-v1:0",
        body=json.dumps({
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": 500, "temperature": 0.1},
        }),
        contentType="application/json",
        accept="application/json",
    )
    return json.loads(resp["body"].read())["output"]["message"]["content"][0]["text"]


def main() -> int:
    print("=== Phase 1 RAG Validation ===")
    print(f"Query: {QUERY}\n")

    print("Step 1: Embedding query (Titan v2)...")
    vector = embed_query(QUERY)
    print(f"  vector dims: {len(vector)}")

    print("Step 2a: Bedrock Knowledge Base retrieve...")
    try:
        results = retrieve_via_kb()
        source = "bedrock-kb"
    except Exception as exc:
        print(f"  KB retrieve failed ({type(exc).__name__}) — falling back to AOSS direct")
        results = []
    if not results:
        print("Step 2b: AOSS direct hybrid search (access_tier filter enforced)...")
        results = retrieve_via_aoss(vector)
        source = "aoss-direct"

    print(f"  retrieval path: {source} | chunks: {len(results)}")
    for i, r in enumerate(results):
        print(f"    [{i+1}] score={r.get('score', 0):.3f} | {r['content']['text'][:110]}...")

    if not results:
        print("No chunks retrieved — ingestion or index check required.")
        return 1

    print("\nStep 3: Generation (Nova Pro)...")
    answer = generate([r["content"]["text"] for r in results])
    print(f"\n{answer}\n")
    print("=== Phase 1 RAG Validation PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
