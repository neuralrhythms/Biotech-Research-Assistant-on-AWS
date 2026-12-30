"""
State 4 — Index into OpenSearch Serverless.

Reads embedded chunks from S3 and bulk-indexes them into the appropriate
Amazon OpenSearch Serverless index using opensearch-py with AWSV4SignerAuth.

Expected input event keys (from embed):
    s3_bucket          (str): Shared S3 bucket.
    document_id        (str): Document UUID.
    embeddings_s3_key  (str): S3 key of the JSON file produced by embed.
    corpus             (str): Target corpus / index name.
    source             (str): Source identifier.
    access_tier        (str): Access tier tag.
    s3_key             (str): Original document S3 key.

Returns a dict extending the input event with indexed_chunk_count.
"""

import json
import logging
import os

import boto3
from botocore.exceptions import ClientError
from opensearchpy import OpenSearch, RequestsHttpConnection, AWSV4SignerAuth

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

s3_client = boto3.client("s3")

_OPENSEARCH_ENDPOINT = os.environ.get("OPENSEARCH_ENDPOINT", "").replace("https://", "")
_AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")


def _get_os_client() -> OpenSearch:
    """Build an OpenSearch client with AOSS SigV4 auth."""
    session = boto3.Session()
    credentials = session.get_credentials()
    auth = AWSV4SignerAuth(credentials, _AWS_REGION, "aoss")
    return OpenSearch(
        hosts=[{"host": _OPENSEARCH_ENDPOINT, "port": 443}],
        http_auth=auth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        pool_maxsize=10,
    )


def _bulk_index(client: OpenSearch, index: str, documents: list[dict]) -> int:
    """
    Bulk-index documents into the specified OpenSearch index.

    Parameters
    ----------
    client    : OpenSearch  Authenticated OpenSearch client.
    index     : str         Target index name.
    documents : list[dict]  Documents to index (each has an ``_id`` field).

    Returns
    -------
    int  Number of successfully indexed documents.

    Raises
    ------
    RuntimeError  On bulk API errors.
    """
    bulk_body = []
    for doc in documents:
        doc.pop("_id", None)  # AOSS does not support explicit _id in bulk ops
        bulk_body.append({"index": {"_index": index}})
        bulk_body.append(doc)

    response = client.bulk(body=bulk_body)

    if response.get("errors"):
        errors = [
            item["index"]
            for item in response.get("items", [])
            if item.get("index", {}).get("error")
        ]
        raise RuntimeError(f"OpenSearch bulk index item errors: {errors[:5]}")

    successful = sum(
        1
        for item in response.get("items", [])
        if item.get("index", {}).get("result") in ("created", "updated")
    )
    return successful


def handler(event: dict, context) -> dict:
    """
    Index all embedded chunks into OpenSearch Serverless.

    Parameters
    ----------
    event : dict
        Step Functions input from embed.
    context : LambdaContext
        Lambda execution context.

    Returns
    -------
    dict
        Extends the input event with indexed_chunk_count.
    """
    logger.info("index_opensearch invoked | document_id=%s", event.get("document_id"))

    bucket: str = event["s3_bucket"]
    document_id: str = event["document_id"]
    embeddings_key: str = event["embeddings_s3_key"]
    corpus: str = event["corpus"]
    source: str = event["source"]
    access_tier: str = event["access_tier"]
    s3_key: str = event["s3_key"]

    # Read embedded chunks from S3
    try:
        obj = s3_client.get_object(Bucket=bucket, Key=embeddings_key)
        embeddings_data = json.loads(obj["Body"].read())
    except ClientError as exc:
        logger.error("S3 GetObject failed | key=%s error=%s", embeddings_key, exc)
        raise

    embedded_chunks: list[dict] = embeddings_data["embedded_chunks"]

    # Build OpenSearch documents
    os_documents = [
        {
            "_id": f"{document_id}_{chunk['index']}",
            "document_id": document_id,
            "chunk_index": chunk["index"],
            "text": chunk["text"],
            "embedding": chunk["embedding"],
            "corpus": corpus,
            "source": source,
            "access_tier": access_tier,  # mandatory RBAC field (design § 5a)
            "s3_key": s3_key,
        }
        for chunk in embedded_chunks
    ]

    logger.info(
        "Indexing %d documents into '%s' | document_id=%s",
        len(os_documents), corpus, document_id,
    )

    client = _get_os_client()
    indexed_count = _bulk_index(client, corpus, os_documents)

    logger.info(
        "index_opensearch complete | document_id=%s indexed=%d",
        document_id, indexed_count,
    )

    return {**event, "indexed_chunk_count": indexed_count}
