"""
MCP server modules for the Biomedical Research Assistant.

Each module exposes a standard MCP tool interface (tools/list + tools/call)
over SSE transport, deployed as an individual AWS Lambda function.

Servers:
  - pubmed   : NCBI PubMed E-utilities API
  - arxiv    : arXiv preprint API
  - clinical_trials : ClinicalTrials.gov REST API v2
  - chembl   : ChEMBL REST API (EBI)
  - tavily   : Tavily web search (API key from Secrets Manager)
"""
