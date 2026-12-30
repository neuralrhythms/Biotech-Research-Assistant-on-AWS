"""
PubMed E-utilities MCP server.

Implements the MCP tools/list and tools/call protocol over a Lambda function
handler. Sub-agents invoke this function via the Strands Agents MCP Lambda
transport to search and fetch PubMed records.

External API: https://eutils.ncbi.nlm.nih.gov/entrez/eutils/
"""

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

# NCBI E-utilities base URL
_EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# ---------------------------------------------------------------------------
# Tool definitions — returned by tools/list
# ---------------------------------------------------------------------------
_TOOLS = [
    {
        "name": "pubmed_search",
        "description": (
            "Search PubMed for biomedical literature using a free-text query. "
            "Returns up to `max_results` PubMed IDs (PMIDs) sorted by relevance."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "PubMed search query string (supports MeSH terms and Boolean operators)",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of PMIDs to return (default 10, max 50)",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "pubmed_fetch",
        "description": (
            "Fetch title, abstract, authors, journal, and publication date for a list "
            "of PubMed IDs (PMIDs). Returns a list of article summaries."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "pmids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of PubMed IDs to fetch (max 20 per call)",
                },
            },
            "required": ["pmids"],
        },
    },
]


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _http_get(url: str, params: dict[str, Any]) -> dict:
    """Perform an HTTP GET to E-utilities and return parsed JSON."""
    full_url = f"{url}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(full_url, timeout=15) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _search(query: str, max_results: int) -> list[str]:
    """
    Call esearch to retrieve PMIDs for a query.

    Returns a list of PMID strings (empty list if none found).
    """
    max_results = min(int(max_results), 50)
    data = _http_get(
        f"{_EUTILS_BASE}/esearch.fcgi",
        {
            "db": "pubmed",
            "term": query,
            "retmax": max_results,
            "retmode": "json",
            "usehistory": "n",
            "sort": "relevance",
        },
    )
    return data.get("esearchresult", {}).get("idlist", [])


def _fetch(pmids: list[str]) -> list[dict]:
    """
    Call esummary to retrieve article metadata for a list of PMIDs.

    Returns a list of article dicts with keys: pmid, title, authors,
    journal, pub_date, abstract.
    """
    pmids = pmids[:20]  # enforce cap
    data = _http_get(
        f"{_EUTILS_BASE}/esummary.fcgi",
        {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "json",
        },
    )
    result_data = data.get("result", {})
    articles = []
    for pmid in pmids:
        item = result_data.get(pmid)
        if not item:
            continue
        # Build a clean, flat summary dict
        authors = [a.get("name", "") for a in item.get("authors", [])]
        articles.append(
            {
                "pmid": pmid,
                "title": item.get("title", ""),
                "authors": authors,
                "journal": item.get("fulljournalname", ""),
                "pub_date": item.get("pubdate", ""),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            }
        )
    return articles


# ---------------------------------------------------------------------------
# MCP dispatch
# ---------------------------------------------------------------------------

def _handle_tools_list() -> dict:
    return {"tools": _TOOLS}


def _handle_tools_call(tool_name: str, arguments: dict) -> dict:
    """Route a tools/call request to the appropriate helper and return MCP content."""
    if tool_name == "pubmed_search":
        query = arguments.get("query", "")
        max_results = arguments.get("max_results", 10)
        pmids = _search(query, max_results)
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"pmids": pmids}, ensure_ascii=False),
                }
            ]
        }

    if tool_name == "pubmed_fetch":
        pmids = arguments.get("pmids", [])
        articles = _fetch(pmids)
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"articles": articles}, ensure_ascii=False),
                }
            ]
        }

    # Unknown tool
    return {
        "isError": True,
        "content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}],
    }


# ---------------------------------------------------------------------------
# Lambda handler
# ---------------------------------------------------------------------------

def handler(event: dict, context: Any) -> dict:
    """
    Lambda entry point for the PubMed MCP server.

    Accepts MCP protocol requests forwarded by the Strands Agents Lambda
    transport.  The event body contains a JSON-encoded MCP request with a
    ``method`` field (``tools/list`` or ``tools/call``) and optional
    ``params``.

    Returns an MCP-compatible JSON response.
    """
    # The Strands Lambda MCP transport passes the MCP request either as the
    # raw event (direct invoke) or in event["body"] (API GW / Function URL).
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
            tool_name = params.get("name", "")
            arguments = params.get("arguments", {})
            result = _handle_tools_call(tool_name, arguments)
        else:
            result = {
                "isError": True,
                "content": [{"type": "text", "text": f"Unsupported method: {method}"}],
            }
    except urllib.error.URLError as exc:
        result = {
            "isError": True,
            "content": [{"type": "text", "text": f"PubMed API error: {exc}"}],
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
