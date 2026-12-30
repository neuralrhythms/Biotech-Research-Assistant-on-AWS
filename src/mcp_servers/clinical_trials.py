"""
ClinicalTrials.gov MCP server.

Implements the MCP tools/list and tools/call protocol over a Lambda function
handler.  Sub-agents use this server to search and retrieve clinical trial
study records from the ClinicalTrials.gov REST API v2.

External API: https://clinicaltrials.gov/api/v2/
"""

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_API_BASE = "https://clinicaltrials.gov/api/v2"

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------
_TOOLS = [
    {
        "name": "clinicaltrials_search",
        "description": (
            "Search ClinicalTrials.gov for clinical studies using a free-text query. "
            "Returns study NCT IDs, titles, status, phase, conditions, and interventions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Free-text search query (condition, drug, intervention, keyword)",
                },
                "status": {
                    "type": "string",
                    "description": (
                        "Filter by recruitment status. One of: RECRUITING, COMPLETED, "
                        "NOT_YET_RECRUITING, ACTIVE_NOT_RECRUITING, TERMINATED, WITHDRAWN, UNKNOWN. "
                        "Leave empty to return all statuses."
                    ),
                    "default": "",
                },
                "phase": {
                    "type": "string",
                    "description": (
                        "Filter by trial phase. One of: PHASE1, PHASE2, PHASE3, PHASE4, NA. "
                        "Leave empty to return all phases."
                    ),
                    "default": "",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of studies to return (default 10, max 50)",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "clinicaltrials_fetch",
        "description": (
            "Fetch detailed information for a specific clinical trial by its NCT ID. "
            "Returns full protocol, eligibility criteria, primary outcomes, and contact info."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "nct_id": {
                    "type": "string",
                    "description": "NCT identifier, e.g. NCT04280705",
                },
            },
            "required": ["nct_id"],
        },
    },
]


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _http_get_json(url: str) -> dict:
    """Perform an HTTP GET and return parsed JSON."""
    with urllib.request.urlopen(url, timeout=20) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _search(query: str, status: str, phase: str, max_results: int) -> list[dict]:
    """
    Search ClinicalTrials.gov using the v2 /studies endpoint.

    Returns a simplified list of study summary dicts.
    """
    max_results = min(int(max_results), 50)

    params: dict[str, Any] = {
        "query.term": query,
        "pageSize": max_results,
        "format": "json",
        "fields": "NCTId,BriefTitle,OverallStatus,Phase,Condition,InterventionName,BriefSummary",
    }
    if status:
        params["filter.overallStatus"] = status
    if phase:
        params["filter.phase"] = phase

    url = f"{_API_BASE}/studies?{urllib.parse.urlencode(params)}"
    data = _http_get_json(url)

    studies = []
    for study in data.get("studies", []):
        proto = study.get("protocolSection", {})
        id_module = proto.get("identificationModule", {})
        status_module = proto.get("statusModule", {})
        design_module = proto.get("designModule", {})
        conditions_module = proto.get("conditionsModule", {})
        arms_module = proto.get("armsInterventionsModule", {})
        desc_module = proto.get("descriptionModule", {})

        nct_id = id_module.get("nctId", "")
        studies.append(
            {
                "nct_id": nct_id,
                "title": id_module.get("briefTitle", ""),
                "status": status_module.get("overallStatus", ""),
                "phase": design_module.get("phases", []),
                "conditions": conditions_module.get("conditions", []),
                "interventions": [
                    i.get("interventionName", "")
                    for i in arms_module.get("interventions", [])
                ],
                "summary": desc_module.get("briefSummary", "")[:400],
                "url": f"https://clinicaltrials.gov/study/{nct_id}",
            }
        )
    return studies


def _fetch_study(nct_id: str) -> dict:
    """
    Fetch full protocol details for a single NCT ID via the v2 /studies/{nctId} endpoint.
    """
    url = f"{_API_BASE}/studies/{nct_id.upper()}?format=json"
    data = _http_get_json(url)
    proto = data.get("protocolSection", {})

    id_module = proto.get("identificationModule", {})
    status_module = proto.get("statusModule", {})
    design_module = proto.get("designModule", {})
    eligibility_module = proto.get("eligibilityModule", {})
    outcomes_module = proto.get("outcomesModule", {})
    desc_module = proto.get("descriptionModule", {})

    return {
        "nct_id": nct_id.upper(),
        "title": id_module.get("briefTitle", ""),
        "official_title": id_module.get("officialTitle", ""),
        "status": status_module.get("overallStatus", ""),
        "start_date": status_module.get("startDateStruct", {}).get("date", ""),
        "completion_date": status_module.get("primaryCompletionDateStruct", {}).get("date", ""),
        "phase": design_module.get("phases", []),
        "enrollment": design_module.get("enrollmentInfo", {}).get("count", None),
        "eligibility_criteria": eligibility_module.get("eligibilityCriteria", "")[:600],
        "primary_outcomes": [
            o.get("measure", "") for o in outcomes_module.get("primaryOutcomes", [])
        ],
        "brief_summary": desc_module.get("briefSummary", ""),
        "url": f"https://clinicaltrials.gov/study/{nct_id.upper()}",
    }


# ---------------------------------------------------------------------------
# MCP dispatch
# ---------------------------------------------------------------------------

def _handle_tools_list() -> dict:
    return {"tools": _TOOLS}


def _handle_tools_call(tool_name: str, arguments: dict) -> dict:
    if tool_name == "clinicaltrials_search":
        studies = _search(
            query=arguments.get("query", ""),
            status=arguments.get("status", ""),
            phase=arguments.get("phase", ""),
            max_results=arguments.get("max_results", 10),
        )
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"studies": studies}, ensure_ascii=False),
                }
            ]
        }

    if tool_name == "clinicaltrials_fetch":
        study = _fetch_study(arguments.get("nct_id", ""))
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"study": study}, ensure_ascii=False),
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
    Lambda entry point for the ClinicalTrials.gov MCP server.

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
            "content": [{"type": "text", "text": f"ClinicalTrials API error: {exc}"}],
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
