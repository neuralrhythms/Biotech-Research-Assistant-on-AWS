"""
State 3 — Generate Embeddings.

Reads the chunks written by extract_chunk from S3 and calls Amazon Bedrock to
generate Nova Multimodal Embeddings (``amazon.titan-embed-text-v2:0``)
for each chunk. The resulting embeddings are written back to S3 under an
``embeddings/`` prefix for the index_opensearch state to consume.

Expected input event keys (from extract_chunk):
    s3_bucket      (str): Shared S3 bucket.
    document_id    (str): Document UUID.
    chunks_s3_key  (str): S3 key of the JSON file produced by extract_chunk.
    access_tier    (str): Passed through unchanged.
    corpus         (str): Passed through unchanged.
    source         (str): Passed through unchanged.
    chunk_count    (int): Total number of chunks (for validation).

Returns a dict extending the input with embeddings_s3_key.
"""

import json
import logging
import os
import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

s3_client = boto3.client("s3")
bedrock_runtime = boto3.client(
    "bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1")
)

_EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"


def _embed_text(text: str) -> list[float]:
    """
    Invoke the Nova Multimodal Embeddings model for a single text chunk.

    Parameters
    ----------
    text : str
        Text to embed.

    Returns
    -------
    list[float]
        Dense embedding vector.

    Raises
    ------
    ClientError
        On Bedrock invocation failure.
    """
    body = json.dumps({"inputText": text})

    response = bedrock_runtime.invoke_model(
        modelId=_EMBEDDING_MODEL_ID,
        contentType="application/json",
        accept="application/json",
        body=body,
    )
    response_body = json.loads(response["body"].read())
    # Nova Multimodal Embeddings returns {"embedding": [...]}
    return response_body["embedding"]


def handler(event: dict, context) -> dict:
    """
    Generate embeddings for all chunks of a document.

    Parameters
    ----------
    event : dict
        Step Functions input from extract_chunk.
    context : LambdaContext
        Lambda execution context (unused directly).

    Returns
    -------
    dict
        Extends the input event with embeddings_s3_key.

    Raises
    ------
    ClientError
        On S3 read/write or Bedrock invocation failure.
    KeyError
        If chunks data is malformed.
    """
    logger.info("embed invoked | document_id=%s", event.get("document_id"))

    bucket: str = event["s3_bucket"]
    document_id: str = event["document_id"]
    chunks_key: str = event["chunks_s3_key"]

    # --- Read chunks from S3 ------------------------------------------------
    try:
        obj = s3_client.get_object(Bucket=bucket, Key=chunks_key)
        chunks_data = json.loads(obj["Body"].read())
    except ClientError as exc:
        logger.error(
            "Failed to read chunks | document_id=%s key=%s error=%s",
            document_id,
            chunks_key,
            exc,
        )
        raise

    chunks: list[dict] = chunks_data["chunks"]
    logger.info(
        "Embedding %d chunks | document_id=%s", len(chunks), document_id
    )

    # --- Generate embeddings for each chunk ---------------------------------
    embedded_chunks: list[dict] = []
    for chunk in chunks:
        try:
            vector = _embed_text(chunk["text"])
        except ClientError as exc:
            logger.error(
                "Bedrock embed failed | document_id=%s chunk_index=%d error=%s",
                document_id,
                chunk["index"],
                exc,
            )
            raise

        embedded_chunks.append(
            {
                "index": chunk["index"],
                "text": chunk["text"],
                "embedding": vector,
            }
        )

    logger.info(
        "All chunks embedded | document_id=%s total=%d", document_id, len(embedded_chunks)
    )

    # --- Write embeddings to S3 ---------------------------------------------
    embeddings_key = f"embeddings/{document_id}/embeddings.json"
    embeddings_payload = {
        "document_id": document_id,
        "chunk_count": len(embedded_chunks),
        "embedded_chunks": embedded_chunks,
    }

    try:
        s3_client.put_object(
            Bucket=bucket,
            Key=embeddings_key,
            Body=json.dumps(embeddings_payload),
            ContentType="application/json",
        )
    except ClientError as exc:
        logger.error(
            "Failed to write embeddings to S3 | document_id=%s key=%s error=%s",
            document_id,
            embeddings_key,
            exc,
        )
        raise

    result = {
        **event,
        "embeddings_s3_key": embeddings_key,
    }
    logger.info("embed complete | document_id=%s embeddings_s3_key=%s", document_id, embeddings_key)
    return result
