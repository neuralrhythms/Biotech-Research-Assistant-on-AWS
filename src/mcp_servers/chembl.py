"""
ChEMBL MCP server.

Implements the MCP tools/list and tools/call protocol over a Lambda function
handler.  Sub-agents use this server to search and retrieve compound,
target, and bioactivity data from the ChEMBL REST API.

External API: https://www.ebi.ac.uk/chembl/api/data/
"""

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_API_BASE = "https://www.ebi.ac.uk/chembl/api/data"

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------
_TOOLS = [
    {
        "name": "chembl_compound_search",
        "description": (
            "Search ChEMBL for small-molecule compounds by name, synonym, or SMILES. "
            "Returns ChEMBL ID, preferred name, molecular formula, and drug-likeness properties."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Compound name, synonym, or partial name to search",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of compounds to return (default 10, max 25)",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "chembl_target_search",
        "description": (
            "Search ChEMBL for biological targets (proteins, receptors, enzymes) by name. "
            "Returns ChEMBL target ID, preferred name, organism, and target type."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Target name or gene symbol to search",
                },
                "organism": {
                    "type": "string",
                    "description": "Optional organism filter, e.g. 'Homo sapiens'",
                    "default": "",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of targets to return (default 10, max 25)",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "chembl_bioactivities",
        "description": (
            "Retrieve bioactivity data for a compound by its ChEMBL ID. "
            "Returns assay type, target name, activity value, and units."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "chembl_id": {
                    "type": "string",
                    "description": "ChEMBL compound ID, e.g. CHEMBL25",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of bioactivity records (default 20, max 50)",
                    "default": 20,
                },
            },
            "required": ["chembl_id"],
        },
    },
]


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _api_get(resource: str, params: dict[str, Any]) -> dict:
    """
    GET from the ChEMBL REST API.

    ChEMBL returns JSON when ``format=json`` is included in params.
    """
    params = {**params, "format": "json"}
    url = f"{_API_BASE}/{resource}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=20) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _compound_search(query: str, max_results: int) -> list[dict]:
    """Search for compounds by preferred name or synonym."""
    max_results = min(int(max_results), 25)
    data = _api_get(
        "molecule",
        {
            "pref_name__icontains": query,
            "limit": max_results,
            "only": "molecule_chembl_id,pref_name,molecule_formulas,molecule_properties",
        },
    )
    compounds = []
    for mol in data.get("molecules", []):
        props = mol.get("molecule_properties") or {}
        formulas = mol.get("molecule_formulas") or {}
        compounds.append(
            {
                "chembl_id": mol.get("molecule_chembl_id", ""),
                "name": mol.get("pref_name", ""),
                "molecular_formula": formulas.get("molecular_formula", ""),
                "mw_freebase": props.get("mw_freebase", None),
                "alogp": props.get("alogp", None),
                "hba": props.get("hba", None),
                "hbd": props.get("hbd", None),
                "url": f"https://www.ebi.ac.uk/chembl/compound_report_card/{mol.get('molecule_chembl_id', '')}",
            }
        )
    return compounds


def _target_search(query: str, organism: str, max_results: int) -> list[dict]:
    """Search for biological targets by preferred name."""
    max_results = min(int(max_results), 25)
    params: dict[str, Any] = {
        "pref_name__icontains": query,
        "limit": max_results,
        "only": "target_chembl_id,pref_name,organism,target_type",
    }
    if organism:
        params["organism__icontains"] = organism
    data = _api_get("target", params)
    targets = []
    for t in data.get("targets", []):
        targets.append(
            {
                "chembl_id": t.get("target_chembl_id", ""),
                "name": t.get("pref_name", ""),
                "organism": t.get("organism", ""),
                "target_type": t.get("target_type", ""),
                "url": f"https://www.ebi.ac.uk/chembl/target_report_card/{t.get('target_chembl_id', '')}",
            }
        )
    return targets


def _bioactivities(chembl_id: str, max_results: int) -> list[dict]:
    """Retrieve bioactivity records for a compound ChEMBL ID."""
    max_results = min(int(max_results), 50)
    data = _api_get(
        "activity",
        {
            "molecule_chembl_id": chembl_id.upper(),
            "limit": max_results,
            "only": (
                "activity_id,assay_type,target_pref_name,standard_type,"
                "standard_value,standard_units,document_chembl_id"
            ),
        },
    )
    records = []
    for act in data.get("activities", []):
        records.append(
            {
                "activity_id": act.get("activity_id", ""),
                "assay_type": act.get("assay_type", ""),
                "target": act.get("target_pref_name", ""),
                "activity_type": act.get("standard_type", ""),
                "value": act.get("standard_value", None),
                "units": act.get("standard_units", ""),
                "document_chembl_id": act.get("document_chembl_id", ""),
            }
        )
    return records


# ---------------------------------------------------------------------------
# MCP dispatch
# ---------------------------------------------------------------------------

def _handle_tools_list() -> dict:
    return {"tools": _TOOLS}


def _handle_tools_call(tool_name: str, arguments: dict) -> dict:
    if tool_name == "chembl_compound_search":
        compounds = _compound_search(
            arguments.get("query", ""),
            arguments.get("max_results", 10),
        )
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"compounds": compounds}, ensure_ascii=False),
                }
            ]
        }

    if tool_name == "chembl_target_search":
        targets = _target_search(
            arguments.get("query", ""),
            arguments.get("organism", ""),
            arguments.get("max_results", 10),
        )
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"targets": targets}, ensure_ascii=False),
                }
            ]
        }

    if tool_name == "chembl_bioactivities":
        records = _bioactivities(
            arguments.get("chembl_id", ""),
            arguments.get("max_results", 20),
        )
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"bioactivities": records}, ensure_ascii=False),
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
    Lambda entry point for the ChEMBL MCP server.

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
            "content": [{"type": "text", "text": f"ChEMBL API error: {exc}"}],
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
