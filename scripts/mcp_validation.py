"""
Phase 1 programmatic MCP + tool-calling validation.

Phase A — MCP protocol checks (all five servers):
    tools/list    -> tool schemas present
    tools/call    -> live external-API result per server

Phase B — Model-driven tool calling (agent loop, no LiteLLM/VPC needed):
    Nova Pro (Converse API) is given the pubmed_search tool spec,
    chooses arguments itself, the chosen call is executed against the
    PubMed MCP Lambda, the result is returned to the model, and the
    final grounded answer is printed.

Run from the project root with the venv active:
    python scripts/mcp_validation.py
"""

import json
import sys

import boto3

REGION = "us-east-1"

MCP_LAMBDAS = {
    "pubmed": "biomedical-mcp-pubmed",
    "arxiv": "biomedical-mcp-arxiv",
    "clinical_trials": "biomedical-mcp-clinical-trials",
    "chembl": "biomedical-mcp-chembl",
    "tavily": "biomedical-mcp-tavily",
}

# One live tool call per server (name, arguments)
LIVE_CALLS = {
    "pubmed": ("pubmed_search", {"query": "KRAS inhibitor lung cancer", "max_results": 3}),
    "arxiv": ("arxiv_search", {"query": "gene therapy cancer", "max_results": 3}),
    "clinical_trials": ("clinicaltrials_search", {"query": "KRAS inhibitor", "max_results": 3}),
    "chembl": ("chembl_compound_search", {"query": "aspirin", "max_results": 3}),
    "tavily": ("tavily_search", {"query": "gene therapy cancer treatment"}),
}

lambda_client = boto3.client("lambda", region_name=REGION)
bedrock = boto3.client("bedrock-runtime", region_name=REGION)


def invoke_mcp(fn_name: str, request: dict) -> dict:
    """Invoke an MCP Lambda and return the parsed result body."""
    resp = lambda_client.invoke(
        FunctionName=fn_name,
        Payload=json.dumps(request).encode("utf-8"),
    )
    payload = json.loads(resp["Payload"].read())
    return json.loads(payload["body"])


def phase_a() -> bool:
    ok = True
    print("=== Phase A: MCP protocol checks ===")
    for key, fn in MCP_LAMBDAS.items():
        listing = invoke_mcp(fn, {"method": "tools/list"})
        tools = [t["name"] for t in listing.get("tools", [])]
        print(f"  {key:16s} tools/list -> {tools or 'NONE'}")
        if not tools:
            ok = False
            continue
        tool_name, args = LIVE_CALLS[key]
        result = invoke_mcp(fn, {"method": "tools/call",
                                 "params": {"name": tool_name, "arguments": args}})
        text = result.get("content", [{}])[0].get("text", "")
        if result.get("isError"):
            print(f"    {tool_name} -> ERROR: {text[:140]}")
            if key == "tavily":
                print("    (Tavily requires secret biomedical/tavily/api-key — treat as skip)")
            else:
                ok = False
        else:
            preview = text.replace("\n", " ")[:140]
            print(f"    {tool_name} -> OK | {preview}...")
    return ok


def phase_b() -> bool:
    print("\n=== Phase B: model-driven tool calling (Nova Pro + PubMed MCP) ===")
    tool_spec = {
        "toolSpec": {
            "name": "pubmed_search",
            "description": "Search PubMed for biomedical literature; returns PMIDs.",
            "inputSchema": {"json": {
                "type": "object",
                "properties": {"query": {"type": "string"},
                               "max_results": {"type": "integer"}},
                "required": ["query"],
            }},
        }
    }
    messages = [{"role": "user", "content": [{"text":
        "Find recent PubMed literature on KRAS inhibitors in lung cancer. "
        "Use the pubmed_search tool, then summarise what the results support."}]}]

    resp = bedrock.converse(
        modelId="amazon.nova-pro-v1:0",
        messages=messages,
        toolConfig={"tools": [tool_spec]},
        inferenceConfig={"maxTokens": 400, "temperature": 0.1},
    )
    out = resp["output"]["message"]
    stop = resp.get("stopReason")

    tool_use = next((b.get("toolUse") for b in out["content"] if "toolUse" in b), None)
    if stop != "tool_use" or not tool_use:
        print(f"  model did not request the tool (stopReason={stop}) — FAIL")
        return False

    model_args = tool_use["input"]
    print(f"  model chose tool={tool_use['name']} args={model_args}")

    mcp_result = invoke_mcp(MCP_LAMBDAS["pubmed"], {"method": "tools/call",
        "params": {"name": tool_use["name"], "arguments": model_args}})
    tool_text = mcp_result.get("content", [{}])[0].get("text", "")
    print(f"  MCP returned: {tool_text.replace(chr(10), ' ')[:140]}...")

    messages.append({"role": "assistant", "content": out["content"]})
    messages.append({"role": "user", "content": [{"toolResult": {
        "toolUseId": tool_use["toolUseId"],
        "content": [{"text": tool_text}],
    }}]})

    final = bedrock.converse(
        modelId="amazon.nova-pro-v1:0",
        messages=messages,
        toolConfig={"tools": [tool_spec]},
        inferenceConfig={"maxTokens": 500, "temperature": 0.1},
    )
    answer = "".join(b.get("text", "") for b in final["output"]["message"]["content"])
    print(f"  final answer:\n{answer[:600]}")
    return True


def main() -> int:
    a = phase_a()
    b = phase_b()
    print("\n=== MCP validation:", "PASSED" if (a and b) else "PARTIAL — see failures above", "===")
    return 0 if (a and b) else 1


if __name__ == "__main__":
    sys.exit(main())
