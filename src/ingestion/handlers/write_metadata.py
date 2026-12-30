"""
State 5 — Write DynamoDB Metadata.

Final state of the ingestion pipeline. Writes the operational metadata record
for the processed document to the ``DocumentMetadata`` DynamoDB table using
the schema defined in the design document (Data Ingestion Layer).

Schema:
    PK: ``doc#<document_id>``
    SK: ``meta#v1``
    Attributes: source, corpus, ingest_timestamp, chunk_count, status,
                s3_uri, access_tier (§ 5a security attribute)

Expected input event keys (from index_opensearch):
    document_id         (str): Document UUID.
    source              (str): Source identifier.
    corpus              (str): Target corpus name.
    chunk_count         (int): Total number of chunks ingested.
    s3_bucket           (str): S3 bucket name.
    s3_key              (str): Original S3 object key.
    access_tier         (str): Access control tier tag.
    indexed_chunk_count (int): Number of chunks successfully indexed.

Returns a dict with document_id and status (always ``"ingested"`` on success).
"""

import logging
import os
from datetime import datetime, timezone
import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

dynamodb = boto3.resource("dynamodb", region_name=os.environ.get("AWS_REGION", "us-east-1"))

_TABLE_NAME = os.environ.get("DOCUMENT_METADATA_TABLE", "DocumentMetadata")


def handler(event: dict, context) -> dict:
    """
    Write the final ingestion metadata record to DynamoDB.

    Parameters
    ----------
    event : dict
        Step Functions input from index_opensearch.
    context : LambdaContext
        Lambda execution context (unused directly).

    Returns
    -------
    dict
        Contains document_id, status, and ingest_timestamp.

    Raises
    ------
    ClientError
        On DynamoDB write failure — triggers Step Functions error catch.
    """
    logger.info("write_metadata invoked | document_id=%s", event.get("document_id"))

    document_id: str = event["document_id"]
    source: str = event["source"]
    corpus: str = event["corpus"]
    chunk_count: int = event["chunk_count"]
    s3_bucket: str = event["s3_bucket"]
    s3_key: str = event["s3_key"]
    access_tier: str = event["access_tier"]

    ingest_timestamp = datetime.now(timezone.utc).isoformat()
    s3_uri = f"s3://{s3_bucket}/{s3_key}"

    table = dynamodb.Table(_TABLE_NAME)

    item = {
        # Primary key (design doc: Data Ingestion Layer — DynamoDB schema)
        "PK": f"doc#{document_id}",
        "SK": "meta#v1",
        # Operational metadata
        "source": source,
        "corpus": corpus,
        "ingest_timestamp": ingest_timestamp,
        "chunk_count": chunk_count,
        "status": "ingested",
        "s3_uri": s3_uri,
        # Security attribute (design doc § 5a): written at ingestion, read
        # at retrieval time to enforce mandatory access_tier pre-filter.
        "access_tier": access_tier,
    }

    try:
        table.put_item(Item=item)
    except ClientError as exc:
        logger.error(
            "DynamoDB put_item failed | document_id=%s error=%s", document_id, exc
        )
        raise

    logger.info(
        "write_metadata complete | document_id=%s ingest_timestamp=%s",
        document_id,
        ingest_timestamp,
    )

    return {
        "document_id": document_id,
        "status": "ingested",
        "ingest_timestamp": ingest_timestamp,
    }
