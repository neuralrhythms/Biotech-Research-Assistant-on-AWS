"""
Phase 1 evidence script — single-run proof that the core RAG pipeline works.

Interactive mode (default): prompts for questions on the terminal, runs the
embed -> retrieve -> generate loop for each, and stops on a blank line.
Stage 1 (ingestion state) runs once up front.

Non-interactive single-question mode:
    python scripts/phase1_evidence.py "What are the gene therapy approaches for cancer treatment?"

Run from the project root with the venv active.
"""

import json
import os
import sys

import boto3
from opensearchpy import OpenSearch, RequestsHttpConnection, AWSV4SignerAuth

REGION = "us-east-1"
DEFAULT_QUESTION = "What are the gene therapy approaches for cancer treatment?"
DOC_ID = "test-doc-001"

ACCOUNT = os.environ.get("AWS_ACCOUNT_ID", "")
AOSS_ADMIN_ROLE = f"arn:aws:iam::{ACCOUNT}:role/biomed-aoss-admin"  # ACCOUNT from env

results: list[tuple[str, bool, str]] = []


def record(stage: str, ok: bool, detail: str) -> None:
    results.append((stage, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {detail}")


# ---------------------------------------------------------------------------
# Deployment values (resolved from CloudFormation outputs)
# ---------------------------------------------------------------------------
cf = boto3.client("cloudformation", region_name=REGION)


def stack_output(stack: str, key: str) -> str:
    outs = cf.describe_stacks(StackName=stack)["Stacks"][0]["Outputs"]
    return next(o["OutputValue"] for o in outs if o["OutputKey"] == key)


def aoss_endpoint() -> str:
    return stack_output(
        "BiomedPhase1-BiomedVectorStoreStack", "OpenSearchCollectionEndpoint"
    ).replace("https://", "")


_os_client_cache = None


def _os_client() -> OpenSearch:
    global _os_client_cache
    if _os_client_cache is None:
        creds = boto3.client("sts", region_name=REGION).assume_role(
            RoleArn=AOSS_ADMIN_ROLE, RoleSessionName="phase1-evidence"
        )["Credentials"]
        session = boto3.Session(
            aws_access_key_id=creds["AccessKeyId"],
            aws_secret_access_key=creds["SecretAccessKey"],
            aws_session_token=creds["SessionToken"],
        )
        auth = AWSV4SignerAuth(session.get_credentials(), REGION, "aoss")
        _os_client_cache = OpenSearch(
            hosts=[{"host": aoss_endpoint(), "port": 443}],
            http_auth=auth, use_ssl=True, verify_certs=True,
            connection_class=RequestsHttpConnection,
        )
    return _os_client_cache


_bedrock_cache = None


def _bedrock():
    global _bedrock_cache
    if _bedrock_cache is None:
        _bedrock_cache = boto3.client("bedrock-runtime", region_name=REGION)
    return _bedrock_cache


# ---------------------------------------------------------------------------
# Stage 1 — ingestion state (runs once)
# ---------------------------------------------------------------------------
def stage1() -> None:
    print("\nStage 1 — Ingestion state (DynamoDB + AOSS)")
    dynamo = boto3.client("dynamodb", region_name=REGION)
    item = dynamo.get_item(
        TableName="DocumentMetadata",
        Key={"PK": {"S": f"doc#{DOC_ID}"}, "SK": {"S": "meta#v1"}},
    ).get("Item", {})
    ok_meta = (
        item.get("status", {}).get("S") == "ingested"
        and item.get("access_tier", {}).get("S") == "scientific"
    )
    record(
        "ingestion-metadata",
        ok_meta,
        f"DynamoDB record doc#{DOC_ID}: status={item.get('status', {}).get('S', 'MISSING')} "
        f"access_tier={item.get('access_tier', {}).get('S', 'MISSING')} "
        f"chunks={item.get('chunk_count', {}).get('N', '?')}",
    )
    doc_count = _os_client().cat.indices(index="internal_knowledge", format="json")[0][
        "docs.count"
    ]
    record(
        "ingestion-index",
        int(doc_count) > 0,
        f"AOSS index internal_knowledge contains {doc_count} indexed chunks",
    )


# ---------------------------------------------------------------------------
# Per-question loop — embed, retrieve, generate
# ---------------------------------------------------------------------------
def embed_query(query: str) -> list[float]:
    resp = _bedrock().invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=json.dumps({"inputText": query, "dimensions": 1024, "normalize": True}),
        contentType="application/json", accept="application/json",
    )
    return json.loads(resp["body"].read())["embedding"]


def retrieve_chunks(query: str, vector: list[float]) -> list[str]:
    body = {
        "size": 3,
        "query": {"bool": {
            "must": [{"knn": {"embedding": {"vector": vector, "k": 3}}},
                     {"match": {"text": query}}],
            "filter": [{"term": {"access_tier": "scientific"}}],
        }},
        "_source": ["text", "access_tier"],
    }
    hits = _os_client().search(index="internal_knowledge", body=body)["hits"]["hits"]
    tiers_ok = all(h["_source"].get("access_tier") == "scientific" for h in hits)
    record("retrieval-count", len(hits) > 0,
           f"Retrieved {len(hits)} relevant chunks (top score {hits[0]['_score']:.3f})"
           if hits else "Retrieved 0 chunks")
    record("retrieval-rbac", tiers_ok,
           "All retrieved chunks carry access_tier=scientific (RBAC filter held)")
    return [h["_source"]["text"] for h in hits]


def generate_answer(query: str, chunks: list[str]) -> str:
    context = "\n\n".join(f"[Source {i+1}]: {t}" for i, t in enumerate(chunks))
    prompt = (
        "Answer using only the provided context. Cite sources as [Source N]. "
        "Answer in at most 120 words.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    )
    resp = _bedrock().invoke_model(
        modelId="amazon.nova-pro-v1:0",
        body=json.dumps({
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": 1000, "temperature": 0.1},
        }),
        contentType="application/json", accept="application/json",
    )
    return json.loads(resp["body"].read())["output"]["message"]["content"][0]["text"]


def run_question(query: str) -> None:
    print("\n" + "-" * 64)
    print(" Question :", query)
    print("-" * 64)
    print("Stage 2 — Query embedding (Titan Embed Text v2)")
    vector = embed_query(query)
    record("embedding", len(vector) == 1024, f"Query embedded to {len(vector)} dimensions")

    print("\nStage 3 — Hybrid retrieval with RBAC filter (AOSS)")
    chunks = retrieve_chunks(query, vector)

    print("\nStage 4 — Cited generation (Nova Pro)")
    answer = generate_answer(query, chunks)
    record("generation-citations", "[Source" in answer,
           "Answer cites retrieved sources inline")
    print("\n  Answer   :", answer.strip()[:600])


def read_questions() -> list[str]:
    """CLI arg if given, else interactive prompts until a blank line."""
    args = [a for a in sys.argv[1:] if a]
    if args:
        return args
    print("Enter questions one per line. Press Enter on an empty line to finish.")
    print(f"(Press Enter immediately to use the default: {DEFAULT_QUESTION}\n")
    questions: list[str] = []
    while True:
        try:
            line = input("question> ").strip()
        except EOFError:
            break
        if not line:
            if not questions:
                questions.append(DEFAULT_QUESTION)
            break
        questions.append(line)
    return questions


def main() -> int:
    print("=" * 64)
    print(" BIOMEDICAL RESEARCH ASSISTANT — PHASE 1 CORE RAG EVIDENCE")
    print(" Deployment: us-east-1 | collection:", aoss_endpoint().split(".")[0])
    print("=" * 64)

    stage1()

    questions = read_questions()
    for q in questions:
        run_question(q)

    print("\n" + "=" * 64)
    print(" SUMMARY")
    print("=" * 64)
    for stage, ok, detail in results:
        print(f"  {'PASS' if ok else 'FAIL':4s} | {stage:22s} | {detail[:70]}")
    all_ok = all(ok for _, ok, _ in results)
    print("=" * 64)
    print(f" PHASE 1 CORE RAG PIPELINE: {'PASSED' if all_ok else 'FAILED'} "
          f"({len(questions)} question(s) answered)")
    print("=" * 64)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
