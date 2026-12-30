"""
State 2 — Extract and Chunk.

Extracts text from an S3 document using pdfplumber (PDF) or plain text reading,
then splits into overlapping fixed-size chunks written back to S3.

NOTE: Amazon Bedrock Data Automation (BDA) is the production-grade extraction
path defined in the design (§ Data Ingestion Layer). It is replaced here with
pdfplumber for Phase 1 MVP validation. BDA handles complex layouts (tables,
figures, form fields) which pdfplumber cannot — swap back once BDA project and
profile ARN are configured.

Expected input event keys (passed from validate_classify):
    s3_bucket   (str): Source S3 bucket.
    s3_key      (str): Original document S3 key.
    document_id (str): Document UUID.
    access_tier (str): Access tier tag.
    corpus      (str): Target corpus name.
    source      (str): Source identifier.
    content_type (str): MIME type of the document.

Returns a dict extending the input with chunks_s3_key and chunk_count.
"""

import io
import json
import logging
import os

import boto3
import pdfplumber
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

s3_client = boto3.client("s3")

# Maximum characters per chunk — keeps token count under embedding model context limit.
_CHUNK_SIZE = 1_500
_CHUNK_OVERLAP = 150


def _extract_text(content: bytes, content_type: str, s3_key: str) -> str:
    """
    Extract plain text from document bytes.

    Uses pdfplumber for PDFs and falls back to UTF-8 decode for text formats.
    """
    if content_type == "application/pdf" or s3_key.lower().endswith(".pdf"):
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        return "\n\n".join(p for p in pages if p.strip())
    # Plain text / XML / JSON — decode directly
    return content.decode("utf-8", errors="replace")


def _split_into_chunks(text: str, chunk_size: int = _CHUNK_SIZE, overlap: int = _CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping fixed-size character chunks.

    Parameters
    ----------
    text : str
        Full document text.
    chunk_size : int
        Maximum characters per chunk.
    overlap : int
        Characters shared between consecutive chunks.

    Returns
    -------
    list[str]
        Ordered list of non-empty text chunks.
    """
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def handler(event: dict, context) -> dict:
    """
    Extract document text and chunk it.

    Parameters
    ----------
    event : dict
        Step Functions input from validate_classify.
    context : LambdaContext
        Lambda execution context.

    Returns
    -------
    dict
        Input event extended with chunks_s3_key and chunk_count.

    Raises
    ------
    ClientError
        On S3 failure — triggers Step Functions error catch.
    RuntimeError
        When no text can be extracted from the document.
    """
    logger.info("extract_chunk invoked | document_id=%s", event.get("document_id"))

    bucket: str = event["s3_bucket"]
    key: str = event["s3_key"]
    document_id: str = event["document_id"]
    content_type: str = event.get("content_type", "")

    # --- Download document from S3 ------------------------------------------
    try:
        obj = s3_client.get_object(Bucket=bucket, Key=key)
        content: bytes = obj["Body"].read()
    except ClientError as exc:
        logger.error("S3 GetObject failed | bucket=%s key=%s error=%s", bucket, key, exc)
        raise

    # --- Extract text -------------------------------------------------------
    extracted_text = _extract_text(content, content_type, key)
    if not extracted_text.strip():
        raise RuntimeError(f"No extractable text found in document_id={document_id} key={key}")

    logger.info(
        "Text extracted | document_id=%s chars=%d", document_id, len(extracted_text)
    )

    # --- Chunk the text -----------------------------------------------------
    chunks = _split_into_chunks(extracted_text)
    if not chunks:
        raise RuntimeError(f"Chunking produced no output for document_id={document_id}")

    logger.info("Chunking complete | document_id=%s chunk_count=%d", document_id, len(chunks))

    # --- Persist chunks to S3 -----------------------------------------------
    chunks_key = f"chunks/{document_id}/chunks.json"
    chunks_payload = {
        "document_id": document_id,
        "chunk_count": len(chunks),
        "chunks": [{"index": i, "text": chunk} for i, chunk in enumerate(chunks)],
    }

    try:
        s3_client.put_object(
            Bucket=bucket,
            Key=chunks_key,
            Body=json.dumps(chunks_payload),
            ContentType="application/json",
        )
    except ClientError as exc:
        logger.error(
            "S3 PutObject failed for chunks | document_id=%s key=%s error=%s",
            document_id,
            chunks_key,
            exc,
        )
        raise

    result = {
        **event,
        "chunks_s3_key": chunks_key,
        "chunk_count": len(chunks),
    }
    logger.info("extract_chunk complete | result=%s", {k: v for k, v in result.items() if k != "chunks"})
    return result
