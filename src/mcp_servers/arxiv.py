"""
arXiv MCP server.

Implements the MCP tools/list and tools/call protocol over a Lambda function
handler.  Sub-agents invoke this function to search and fetch arXiv preprints.

External API: https://export.arxiv.org/api/query (Atom/XML)
"""

import json
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

_ARXIV_API = "https://export.arxiv.org/api/query"

# XML namespaces used by the arXiv Atom feed
_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------
_TOOLS = [
    {
        "name": "arxiv_search",
        "description": (
            "Search arXiv preprints using a free-text query. "
            "Returns up to `max_results` preprint summaries including title, authors, "
            "abstract, arXiv ID, and URL."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Search query. Supports arXiv search syntax, e.g. "
                        "ti:CRISPR OR abs:genomics. Plain text also works."
                    ),
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default 10, max 50)",
                    "default": 10,
                },
                "category": {
                    "type": "string",
                    "description": (
                        "Optional arXiv category filter, e.g. 'q-bio', 'cs.AI', 'stat.ML'. "
                        "Leave empty to search all categories."
                    ),
                    "default": "",
                },
            },
            "required": ["query"],
        },
    },
]


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _build_query(query: str, category: str) -> str:
    """Combine the free-text query with an optional category filter."""
    if category:
        return f"cat:{category} AND all:{urllib.parse.quote(query)}"
    return f"all:{urllib.parse.quote(query)}"


def _search(query: str, max_results: int, category: str) -> list[dict]:
    """
    Query the arXiv API and parse the Atom XML response.

    Returns a list of preprint dicts with keys: arxiv_id, title, authors,
    abstract, published, url.
    """
    max_results = min(int(max_results), 50)
    search_query = _build_query(query, category)
    url = (
        f"{_ARXIV_API}?search_query={search_query}"
        f"&start=0&max_results={max_results}"
        f"&sortBy=relevance&sortOrder=descending"
    )

    with urllib.request.urlopen(url, timeout=20) as resp:  # noqa: S310
        xml_bytes = resp.read()

    root = ET.fromstring(xml_bytes)
    entries = root.findall("atom:entry", _NS)

    results = []
    for entry in entries:
        # arXiv ID lives in the last path segment of the <id> URL
        raw_id = entry.findtext("atom:id", default="", namespaces=_NS)
        arxiv_id = raw_id.split("/abs/")[-1] if "/abs/" in raw_id else raw_id

        title = entry.findtext("atom:title", default="", namespaces=_NS).strip()
        abstract = entry.findtext("atom:summary", default="", namespaces=_NS).strip()
        published = entry.findtext("atom:published", default="", namespaces=_NS)

        authors = [
            a.findtext("atom:name", default="", namespaces=_NS)
            for a in entry.findall("atom:author", _NS)
        ]

        results.append(
            {
                "arxiv_id": arxiv_id,
                "title": title,
                "authors": authors,
                "abstract": abstract[:500] + "…" if len(abstract) > 500 else abstract,
                "published": published,
                "url": f"https://arxiv.org/abs/{arxiv_id}",
            }
        )
    return results


# ---------------------------------------------------------------------------
# MCP dispatch
# ---------------------------------------------------------------------------

def _handle_tools_list() -> dict:
    return {"tools": _TOOLS}


def _handle_tools_call(tool_name: str, arguments: dict) -> dict:
    if tool_name == "arxiv_search":
        query = arguments.get("query", "")
        max_results = arguments.get("max_results", 10)
        category = arguments.get("category", "")
        papers = _search(query, max_results, category)
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"papers": papers}, ensure_ascii=False),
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
    Lambda entry point for the arXiv MCP server.

    Accepts MCP protocol requests (tools/list or tools/call) and returns
    an MCP-compatible JSON response.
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
            "content": [{"type": "text", "text": f"arXiv API error: {exc}"}],
        }
    except ET.ParseError as exc:
        result = {
            "isError": True,
            "content": [{"type": "text", "text": f"arXiv response parse error: {exc}"}],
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
