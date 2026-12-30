# 🧬 Biomedical Research Assistant on AWS

> A hybrid **RAG + Agentic AI** platform that enables biomedical researchers in life sciences and biotechnology to query, synthesise, and extract insights from internal document repositories and verified external biomedical sources — with full source attribution, document-level access control, and reproducible research trails.

---

## Overview

Researchers spend significant time navigating fragmented biomedical knowledge — internal study documents, PubMed literature, clinical trial databases, regulatory submissions, and compound data. This platform unifies those sources behind a single natural-language interface, grounded in cited evidence and enforcing role-based access at the document level.

Built entirely on **AWS-native services** with an open-source agent framework, the architecture is modular, auditable, and extensible.

---

## Architecture

```
Researcher Query
      │
      ▼
┌─────────────────────────────────────────┐
│         Agent Orchestration Layer        │
│  Strands Agents SDK · Bedrock AgentCore  │
│  Orchestrator → Sub-agents → Synthesis   │
└───────────┬─────────────────────────────┘
            │
      ┌─────▼──────┐        ┌──────────────────┐
      │  LiteLLM   │        │   MCP Servers     │
      │  Gateway   │        │  PubMed · arXiv   │
      │  (Fargate) │        │  ClinicalTrials   │
      └─────┬──────┘        │  ChEMBL · Tavily  │
            │               └──────────────────┘
      ┌─────▼──────────────────────────────┐
      │        RAG / Knowledge Layer        │
      │  OpenSearch Serverless (FAISS kNN   │
      │  + BM25 hybrid · access_tier RBAC)  │
      │  Bedrock Knowledge Bases (4 corpora)│
      └─────────────────────────────────────┘
            │
      ┌─────▼──────────────────────────────┐
      │        Data Ingestion Layer         │
      │  S3 → Step Functions → Titan Embed  │
      │  → OpenSearch · DynamoDB Metadata   │
      └─────────────────────────────────────┘
```

> See [`docs/Phase1-diagram.md`](docs/Phase1-diagram.md) for detailed Mermaid diagrams covering the ingestion pipeline, query-response sequence, RBAC enforcement flow, and full technology stack.

---

### RAG + Agentic AI Pipeline

![Biomedical RAG Pipeline](docs/visuals/Biomedical_RAG.png)

---

### LiteLLM Model Gateway

![LiteLLM Gateway Architecture](docs/visuals/LiteLLM_Gtw.png)

---

## Key Capabilities

| Capability | Description |
|---|---|
| **Biomedical literature synthesis** | Search and summarise PubMed, arXiv, and internal research documents |
| **Clinical trial retrieval** | Query ClinicalTrials.gov for relevant studies by condition and intervention |
| **Information extraction (NER)** | Extract genes, drugs, diseases, pathways, and variants from unstructured text |
| **Regulatory compliance** | Retrieve FDA/EMA guidelines and policy documents from curated corpora |
| **Document-level RBAC** | Mandatory `access_tier` filter enforced at retrieval — before any content reaches the LLM |
| **Full source attribution** | Every response cites the source document, trial ID, or paper it is grounded in |

---

## Technology Stack

| Layer | Services / Tools |
|---|---|
| **Agent Orchestration** | [Strands Agents SDK](https://github.com/strands-agents/sdk-python) · Amazon Bedrock AgentCore |
| **Foundation Models** | Amazon Nova Pro (orchestration, synthesis) · Nova 2 Lite (sub-agents) |
| **Model Gateway** | LiteLLM (ECS Fargate · internal ALB) — model-provider decoupled |
| **Vector Store** | Amazon OpenSearch Serverless · FAISS kNN + BM25 hybrid · 4 corpora |
| **Embeddings** | Amazon Titan Embed Text v2 (1024-dim) |
| **Knowledge Bases** | Amazon Bedrock Knowledge Bases (4 corpora) |
| **External Sources** | PubMed E-utilities · arXiv · ClinicalTrials.gov · ChEMBL · Tavily |
| **Ingestion Pipeline** | Amazon S3 · AWS Step Functions · AWS Lambda · Amazon DynamoDB |
| **Infrastructure** | AWS CDK (Python) · 4-phase Stage deployment |
| **Demo UI** | Streamlit (Phase 1) → React SPA on CloudFront/S3 (Phase 3) |

---

## Project Structure

```
├── app.py                        # CDK entry point — 4 Phase Stages
├── infrastructure/
│   └── stacks/                   # One CDK stack per architectural layer
│       ├── network_stack.py
│       ├── ingestion_stack.py
│       ├── vector_store_stack.py
│       ├── knowledge_base_stack.py
│       ├── gateway_stack.py
│       ├── mcp_stack.py
│       ├── agent_stack.py
│       └── access_policy_stack.py
├── src/
│   ├── agents/                   # Strands sub-agents (orchestrator + 6 specialists)
│   ├── ingestion/handlers/       # Step Functions Lambda handlers
│   ├── mcp_servers/              # MCP protocol servers (PubMed, arXiv, etc.)
│   ├── retrieval/                # Hybrid retrieval module
│   ├── litellm/                  # LiteLLM config and Dockerfile
│   ├── demo/                     # Streamlit demo UI
│   └── models.py                 # ResearchQuery · ResearchResponse · Citation
├── scripts/
│   ├── create_aoss_indices.py    # Post-deploy AOSS index creation
│   ├── phase1_evidence.py        # Phase 1 RAG validation script
│   ├── rag_validation.py         # Retrieval + generation validation
│   └── mcp_validation.py         # MCP + tool-calling validation
└── docs/
    ├── architecture.md           # Full architecture document with ADRs
    ├── Phase1-diagram.md         # Mermaid diagrams
    └── runbook.md                # Deployment, validation, and issue log
```

---

## Phased Implementation

| Phase | Scope | Status |
|---|---|---|
| **Phase 1** | Enterprise core — RAG pipeline, all agents, MCP servers, Streamlit demo | ✅ Complete |
| **Phase 2** | Access and API layer — API Gateway, Cognito, authenticated REST API | 🔜 Planned |
| **Phase 3** | Production UI — React SPA on CloudFront + S3 | 🔜 Planned |
| **Phase 4** | Governance — Bedrock Guardrails, KMS, CloudTrail, X-Ray, CloudWatch | 🔜 Planned |

---

## Getting Started

### Prerequisites

- AWS account with Bedrock model access enabled for `amazon.nova-pro-v1:0` and `amazon.nova-2-lite-v1:0`
- Python 3.11+
- AWS CDK v2
- Docker (for LiteLLM container build)

### Setup

```bash
# Clone the repository
git clone https://github.com/neuralrhythms/Biotech-Research-Assistant-on-AWS.git
cd Biotech-Research-Assistant-on-AWS

# Create virtual environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your AWS account ID and post-deploy resource values
```

### Deploy Phase 1

```bash
# Bootstrap CDK (once per account/region)
cdk bootstrap aws://<ACCOUNT_ID>/us-east-1

# Deploy all Phase 1 stacks
cdk deploy "BiomedPhase1/*" --require-approval never

# Seed the LiteLLM secret
aws secretsmanager put-secret-value \
  --secret-id biomedical/litellm/api-keys \
  --secret-string "your-master-key"

# Create AOSS indices (run after VectorStoreStack deploys)
python scripts/create_aoss_indices.py

# Validate the core RAG pipeline
export AWS_ACCOUNT_ID=<your-account-id>
python scripts/phase1_evidence.py "What are the gene therapy approaches for cancer treatment?"
```

> See [`docs/runbook.md`](docs/runbook.md) for the full deployment checklist, known issues log, and re-deployment guide.

---

## Phase 1 Validation Evidence

The core RAG pipeline was validated programmatically across all 6 pipeline stages:

```
Stage 1 — Ingestion state (DynamoDB + AOSS)
  [PASS] DynamoDB record doc#test-doc-001: status=ingested access_tier=scientific chunks=39
  [PASS] AOSS index internal_knowledge contains 39 indexed chunks

Stage 2 — Query embedding (Titan Embed Text v2)
  [PASS] Query embedded to 1024 dimensions

Stage 3 — Hybrid retrieval with RBAC filter (AOSS)
  [PASS] Retrieved 3 relevant chunks (top score 9.182)
  [PASS] All retrieved chunks carry access_tier=scientific (RBAC filter held)

Stage 4 — Cited generation (Nova Pro)
  [PASS] Answer cites retrieved sources inline

PHASE 1 CORE RAG PIPELINE: PASSED
```

---

## Document-Level RBAC

A core design principle: **no document outside a user's entitlement can enter the LLM context**, regardless of query intent.

Every document is tagged at ingestion with an `access_tier` metadata attribute (`scientific`, `clinical`, `regulatory`, `management`). Every retrieval call applies a mandatory pre-filter derived from the user's identity — enforced in OpenSearch before results are ranked or returned.

```
User query → extract Cognito groups → resolve allowed_tiers
  → mandatory_access_filter: { access_tier: { $in: ["scientific"] } }
    → applied on every OpenSearch kNN + BM25 query
      → only entitled documents enter the LLM context
```

---

## Contributing

This project follows a **design-first development approach**. All architectural decisions are documented in [`docs/architecture.md`](docs/architecture.md) with ADRs before implementation begins.

---

## License

MIT — see [LICENSE](LICENSE) for full terms.

> ⚠️ **Medical Disclaimer:** This software is not a medical device and does not provide medical advice. It is intended for educational and research purposes only. See the [LICENSE](LICENSE) file for the full Medical and Clinical Disclaimer.
