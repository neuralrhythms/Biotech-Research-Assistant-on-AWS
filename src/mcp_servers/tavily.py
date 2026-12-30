"""
Tavily web search MCP server.

Implements the MCP tools/list and tools/call protocol over a Lambda function
handler.  Sub-agents use this server to perform web searches via the Tavily
Search API.

The Tavily API key is retrieved at cold-start from AWS Secrets Manager using
the secret name defined by the TAVILY_SECRET_NAME environment variable
(default: ``biomedical/tavily/api-key``).  The key is cached in the module
scope to avoid Secrets Manager calls on every invocation.

External API: https://api.tavily.com/search
"""

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_TAVILY_API_URL = "https://api.tavily.com/search"
_SECRET_NAME = os.environ.get("TAVILY_SECRET_NAME", "biomedical/tavily/api-key")
_AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")

# Module-level cache — populated once per Lambda container lifetime.
_tavily_api_key: str | None = None

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------
_TOOLS = [
    {
        "name": "tavily_search",
        "description": (
            "Perform a web search using the Tavily Search API. "
            "Returns a list of relevant web pages with title, URL, and content snippet. "
            "Useful for finding recent news, regulatory announcements, or general "
            "biomedical information not available in specialised databases."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Web search query",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default 5, max 10)",
                    "default": 5,
                },
                "search_depth": {
                    "type": "string",
                    "description": (
                        "Search depth: 'basic' (fast, lower cost) or 'advanced' "
                        "(deeper, higher quality). Default is 'basic'."
                    ),
                    "enum": ["basic", "advanced"],
                    "default": "basic",
                },
                "include_domains": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional list of domains to restrict results to, "
                        "e.g. ['nih.gov', 'fda.gov', 'pubmed.ncbi.nlm.nih.gov']"
                    ),
                    "default": [],
                },
            },
            "required": ["query"],
        },
    },
]


# ---------------------------------------------------------------------------
# Secrets Manager helper
# ---------------------------------------------------------------------------

def _get_api_key() -> str:
    """
    Retrieve the Tavily API key from AWS Secrets Manager.

    Uses the boto3 client via a raw HTTPS call to avoid boto3 as a Lambda
    dependency (boto3 is provided by the Lambda runtime for Python 3.12).
    Returns the secret string value.
    """
    # Import boto3 here — it is provided by the Lambda Python 3.12 runtime.
    import boto3  # type: ignore[import]  # noqa: PLC0415

    client = boto3.client("secretsmanager", region_name=_AWS_REGION)
    response = client.get_secret_value(SecretId=_SECRET_NAME)
    secret = response.get("SecretString", "")

    # The secret may be stored as a plain string or as a JSON object with an
    # "api_key" field — handle both.
    try:
        parsed = json.loads(secret)
        return parsed.get("api_key", secret)
    except (json.JSONDecodeError, TypeError):
        return secret


def _ensure_api_key() -> str:
    """Return the cached API key, fetching it from Secrets Manager if needed."""
    global _tavily_api_key  # noqa: PLW0603
    if not _tavily_api_key:
        _tavily_api_key = _get_api_key()
    return _tavily_api_key


# ---------------------------------------------------------------------------
# API helper
# ---------------------------------------------------------------------------

def _search(
    query: str,
    max_results: int,
    search_depth: str,
    include_domains: list[str],
) -> list[dict]:
    """
    Call the Tavily Search API and return a list of result dicts.

    Each result contains: title, url, content (snippet), score.
    """
    max_results = min(int(max_results), 10)
    api_key = _ensure_api_key()

    payload: dict[str, Any] = {
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
        "search_depth": search_depth or "basic",
        "include_answer": False,
        "include_raw_content": False,
    }
    if include_domains:
        payload["include_domains"] = include_domains

    request_body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        _TAVILY_API_URL,
        data=request_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310
        data = json.loads(resp.read().decode("utf-8"))

    results = []
    for item in data.get("results", []):
        results.append(
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content", "")[:500],
                "score": item.get("score", None),
            }
        )
    return results


# ---------------------------------------------------------------------------
# MCP dispatch
# ---------------------------------------------------------------------------

def _handle_tools_list() -> dict:
    return {"tools": _TOOLS}


def _handle_tools_call(tool_name: str, arguments: dict) -> dict:
    if tool_name == "tavily_search":
        results = _search(
            query=arguments.get("query", ""),
            max_results=arguments.get("max_results", 5),
            search_depth=arguments.get("search_depth", "basic"),
            include_domains=arguments.get("include_domains", []),
        )
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"results": results}, ensure_ascii=False),
                }
            ]
        }

    return {
        "isError": True,
        "content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}],
    }


# ---------------------------------------------------------------------------
# Lambda handler
# ---------------------------------------------------------------------------

def handler(event: dict, context: Any) -> dict:
    """
    Lambda entry point for the Tavily web search MCP server.

    Retrieves the Tavily API key from Secrets Manager on first invocation
    (cached for subsequent calls within the same container).  Accepts MCP
    protocol requests (tools/list or tools/call) and returns an MCP-compatible
    JSON response.
    """
    if isinstance(event.get("body"), str):
        mcp_request = json.loads(event["body"])
    elif isinstance(event.get("body"), dict):
        mcp_request = event["body"]
    else:
        mcp_request = event

    method = mcp_request.get("method", "")
    params = mcp_request.get("params", {})

    try:
        if method == "tools/list":
            result = _handle_tools_list()
        elif method == "tools/call":
            result = _handle_tools_call(
                params.get("name", ""), params.get("arguments", {})
            )
        else:
            result = {
                "isError": True,
                "content": [{"type": "text", "text": f"Unsupported method: {method}"}],
            }
    except urllib.error.URLError as exc:
        result = {
            "isError": True,
            "content": [{"type": "text", "text": f"Tavily API error: {exc}"}],
        }
    except Exception as exc:  # noqa: BLE001
        result = {
            "isError": True,
            "content": [{"type": "text", "text": f"Internal error: {exc}"}],
        }

    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(result),
    }
