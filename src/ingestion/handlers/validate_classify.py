"""
State 1 — Validate and Classify.

Reads S3 object metadata to extract the ``x-amz-meta-access-tier`` attribute,
validates the document type, determines the target corpus, and passes those
values downstream. Documents missing ``access_tier`` are tagged as
``"unclassified"`` per the deny-by-default policy (design doc § 5a).

Expected input event keys:
    s3_bucket (str): Source S3 bucket name.
    s3_key    (str): S3 object key.
    document_id (str): Caller-assigned document UUID.

Returns a dict consumed by the next state (extract_chunk).
"""

import logging
import os
import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

s3_client = boto3.client("s3")

# Supported corpus classifications derived from key prefixes / content type.
_CORPUS_BY_PREFIX: dict[str, str] = {
    "pubmed/": "pubmed_literature",
    "clinical_trials/": "clinical_trials",
    "regulatory/": "regulatory_docs",
    "internal/": "internal_knowledge",
}

# Supported document MIME types.
_ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "text/xml",
    "application/xml",
    "application/json",
}


def _classify_corpus(s3_key: str) -> str:
    """Return the corpus name inferred from the S3 key prefix."""
    for prefix, corpus in _CORPUS_BY_PREFIX.items():
        if s3_key.startswith(prefix):
            return corpus
    # Default: treat as internal knowledge when prefix is unrecognised.
    return "internal_knowledge"


def handler(event: dict, context) -> dict:
    """
    Validate and classify an S3 document.

    Parameters
    ----------
    event : dict
        Step Functions input containing s3_bucket, s3_key, document_id.
    context : LambdaContext
        Lambda execution context (unused directly).

    Returns
    -------
    dict
        Passes s3_bucket, s3_key, document_id, access_tier, corpus, source
        to the next state.

    Raises
    ------
    ValueError
        If a required event key is missing or the content type is unsupported.
    ClientError
        On S3 access failure — triggers Step Functions error catch.
    """
    logger.info("validate_classify invoked | event=%s", event)

    # --- Input validation ---------------------------------------------------
    for required in ("s3_bucket", "s3_key", "document_id"):
        if not event.get(required):
            raise ValueError(f"Missing required event key: {required}")

    bucket: str = event["s3_bucket"]
    key: str = event["s3_key"]
    document_id: str = event["document_id"]

    # --- Read S3 object metadata --------------------------------------------
    try:
        head = s3_client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        logger.error("S3 head_object failed | bucket=%s key=%s error=%s", bucket, key, exc)
        raise

    content_type: str = head.get("ContentType", "").split(";")[0].strip().lower()
    user_metadata: dict = {
        k.lower(): v for k, v in head.get("Metadata", {}).items()
    }

    # --- Content-type gate --------------------------------------------------
    if content_type and content_type not in _ALLOWED_CONTENT_TYPES:
        raise ValueError(
            f"Unsupported content type '{content_type}' for key '{key}'. "
            f"Allowed: {_ALLOWED_CONTENT_TYPES}"
        )

    # --- Access tier (§ 5a deny-by-default) ---------------------------------
    # Read from the S3 user-defined metadata key set by the Data Engineering
    # team's CMS-to-S3 pipeline. Absent → "unclassified" (excluded from all
    # retrieval by default).
    access_tier: str = user_metadata.get("access-tier", "unclassified")
    logger.info(
        "access_tier resolved | document_id=%s access_tier=%s", document_id, access_tier
    )

    # --- Corpus classification -----------------------------------------------
    corpus: str = _classify_corpus(key)

    # Infer source name from corpus for DynamoDB metadata.
    source: str = corpus.replace("_", "-")

    result = {
        "s3_bucket": bucket,
        "s3_key": key,
        "document_id": document_id,
        "access_tier": access_tier,
        "corpus": corpus,
        "source": source,
        "content_type": content_type,
    }
    logger.info("validate_classify complete | result=%s", result)
    return result
