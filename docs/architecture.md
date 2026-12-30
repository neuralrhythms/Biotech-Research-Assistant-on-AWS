# Biomedical Research Assistant — Architecture

## 1. Overview

The Biomedical Research Assistant is a multi-agent AI platform that enables biomedical researchers to submit natural-language research queries and receive synthesised, source-attributed responses drawn from scientific literature, clinical trial registries, regulatory documents, and internal organisational knowledge.

**Target users:** Biomedical researchers, medical affairs teams, regulatory scientists, and clinical development professionals who require rapid, citable synthesis across heterogeneous data sources.

**Business context:** Research and development cycles in life sciences require navigating vast, fragmented information landscapes — PubMed, clinical trial registries, FDA/EMA guidelines, and proprietary internal documents. This platform automates that synthesis while enforcing mandatory source attribution on every output, reducing manual review time and audit risk.

---

## 2. Use Cases

### 2.1 Biomedical Literature Synthesis
Researchers submit a clinical or scientific question. The platform queries PubMed, arXiv, and internal literature corpora, extracts relevant passages, and returns a structured narrative with per-claim citations (PMID, DOI, internal document ID).

### 2.2 Information Extraction and Named Entity Recognition (NER)
Free-text biomedical content (abstracts, reports, notes) is processed by the NER/Extraction sub-agent to identify and structure entities: genes, diseases, drugs, pathways, and genomic variants. Output is a typed, validated entity list ready for downstream analytical pipelines.

### 2.3 Regulatory and Policy Compliance Retrieval
Regulatory affairs queries are routed to the Regulatory sub-agent, which retrieves relevant FDA, EMA, and ICH guidelines from the regulatory corpus and cross-references compound data via ChEMBL. Responses include the governing document, section reference, and relevance score.

---

## 3. High-Level Architecture

### 3.1 Layer Diagram

```
┌──────────────────────────────────────────────────────────┐
│                    Presentation Layer                     │
│        CloudFront → S3 (React SPA)                       │
│        Amazon Cognito  ←→  API Gateway (REST)            │
└────────────────────────┬─────────────────────────────────┘
                         │  HTTPS (authenticated)
┌────────────────────────▼─────────────────────────────────┐
│                 Agent Orchestration Layer                 │
│   Amazon Bedrock AgentCore (managed runtime)             │
│   Strands Agents SDK — agent logic and MCP tool use      │
│   Orchestrator: Nova Pro (via LiteLLM)                   │
│   Sequential sub-agent chaining via MCP                  │
│   ↓ Internal ALB → LiteLLM Service (ECS) → Bedrock      │
└──┬──────┬────────┬──────────┬───────────┬────────────────┘
   │      │        │          │           │
   ▼      ▼        ▼          ▼           ▼
 Lit   Clinical  NER/Ext   Regulatory  Internal
Agent  Trials    Agent     Agent       Knowledge
       Agent                           Agent
   │      │        │          │           │
   └──────┴────────┴──────────┴───────────┘
                         │
              ┌──────────▼──────────┐
              │  Synthesis / Report │
              │       Agent         │
              └──────────┬──────────┘
                         │
┌────────────────────────▼─────────────────────────────────┐
│                  RAG / Knowledge Layer                    │
│  Bedrock Knowledge Bases → OpenSearch Serverless         │
│  Hybrid: vector k-NN + BM25 + metadata filter            │
│  Nova Multimodal Embeddings  |  Bedrock Rerank           │
└──────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────┐
│                  Data Ingestion Layer                     │
│  EventBridge → Step Functions → Lambda                   │
│  Bedrock Data Automation  |  S3  |  DynamoDB             │
└──────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────┐
│                   Governance Layer                        │
│  CloudTrail  |  CloudWatch Logs  |  X-Ray                │
│  Bedrock Guardrails  |  KMS  |  IAM                      │
└──────────────────────────────────────────────────────────┘
```

### 3.2 Data Flow Narrative

A researcher authenticates via Amazon Cognito, which issues a JWT. The browser sends the query to API Gateway with that token. API Gateway validates the JWT and forwards the request to the Bedrock AgentCore-hosted orchestrator. The orchestrator (Nova Pro via LiteLLM) plans a sequential sub-agent chain, invokes each relevant sub-agent in dependency order, and accumulates structured results. Each sub-agent retrieves context from Bedrock Knowledge Bases (backed by OpenSearch Serverless) and/or external sources via MCP servers. The Synthesis agent composes the final cited report and returns it through API Gateway to the browser.

Data ingestion is fully decoupled: documents land in S3 (from scheduled EventBridge sync jobs or manual upload), pass through a Step Functions state machine, are chunked and embedded via Bedrock Data Automation and Nova Multimodal Embeddings, indexed into OpenSearch Serverless, and have their metadata recorded in DynamoDB.

### 3.3 Query Flow (End-to-End)

```
Browser
  │
  ▼  Cognito JWT
API Gateway
  │
  ▼
Bedrock AgentCore — Orchestrator (Nova Pro via LiteLLM)
  │
  ├─► Literature Sub-Agent  ──► PubMed MCP / arXiv MCP / Knowledge Base
  ├─► Clinical Trials Agent ──► ClinicalTrials.gov MCP / Knowledge Base
  ├─► NER/Extraction Agent  ──► Structured extraction (no external call)
  ├─► Regulatory Agent      ──► Knowledge Base / ChEMBL MCP
  └─► Internal Knowledge    ──► Knowledge Base (internal corpus)
                │
                ▼
         Synthesis Agent
                │
                ▼
         ResearchResponse (summary + sections + citations)
                │
                ▼
         API Gateway → Browser
```

### 3.4 Ingestion Pipeline

```
S3 (curated data zone)
  │  EventBridge trigger (schedule or upload event)
  ▼
Step Functions state machine
  ├── State 1: Validate & classify document (Lambda)
  ├── State 2: Extract & chunk (Bedrock Data Automation via Lambda)
  ├── State 3: Embed chunks (Nova Multimodal Embeddings via Lambda → Bedrock)
  ├── State 4: Index into OpenSearch Serverless (Lambda)
  └── State 5: Write metadata record to DynamoDB (Lambda)
```

---

## 4. Technology Stack

| Layer | Component | Technology |
|---|---|---|
| **Presentation** | Static hosting | Amazon S3 + CloudFront |
| | Authentication | Amazon Cognito (user pools, JWT) |
| | API | Amazon API Gateway (REST) |
| | Frontend (Phase 3) | React SPA |
| | Demo UI (Phase 1) | Streamlit (throwaway) |
| **Agent Orchestration** | Agent runtime | Amazon Bedrock AgentCore |
| | Agent SDK | Strands Agents SDK (Python) |
| | Orchestrator model | Amazon Nova Pro (`amazon.nova-pro-v1:0`) |
| | Sub-agent models | Nova Pro / Nova 2 Lite (`amazon.nova-2-lite-v1:0`) |
| | MCP tool servers | PubMed, arXiv, ClinicalTrials.gov, ChEMBL, Tavily |
| **Model Gateway** | Gateway service | LiteLLM (standalone ECS Fargate service) |
| | Load balancer | Internal Application Load Balancer (VPC-only) |
| | Model provider | Amazon Bedrock |
| **RAG / Knowledge** | Knowledge base manager | Amazon Bedrock Knowledge Bases |
| | Vector store | Amazon OpenSearch Serverless (k-NN index) |
| | Keyword search | OpenSearch Serverless BM25 index |
| | Embeddings | Amazon Nova Multimodal Embeddings (`amazon.nova-2-multimodal-embeddings-v1:0`) |
| | Reranking | Amazon Bedrock Rerank |
| **Data Ingestion** | Orchestration | AWS Step Functions |
| | Scheduling | Amazon EventBridge (scheduled rules) |
| | Document processing | Amazon Bedrock Data Automation |
| | Compute | AWS Lambda |
| | Object storage | Amazon S3 |
| | Metadata store | Amazon DynamoDB |
| **Governance** | Audit | AWS CloudTrail |
| | Tracing | AWS X-Ray |
| | Metrics & logs | Amazon CloudWatch |
| | Content safety | Amazon Bedrock Guardrails |
| | Encryption | AWS KMS |
| | Access control | AWS IAM (least-privilege per-service roles) |
| | Secrets | AWS Secrets Manager |
| **Infrastructure** | IaC | AWS CDK (Python) |
| | Container registry | Amazon ECR (LiteLLM image) |
| | CI/CD | AWS CodePipeline + AWS CodeBuild |

---

## 5. Architecture Decision Records (ADRs)

---

### ADR-001: Strands Agents SDK over Bedrock Agents Native

**Status:** Accepted

**Context:** AWS provides two agent frameworks: the managed Bedrock Agents service (declarative, console-configured) and the Strands Agents SDK (code-first Python library for building agents on any runtime, including AgentCore).

**Decision:** Use Strands Agents SDK for all agent logic.

**Rationale:**
- Code-first: agent behaviour, tool wiring, and routing logic are version-controlled Python, not console configuration
- Full control over sequential chaining, context accumulation, and retry logic
- SDK is designed to run on AgentCore — the two are complementary, not competing
- Easier to test agent logic in isolation without infrastructure dependencies

**Consequences:** Agent code requires Python packaging and deployment via AgentCore registration. Console-based Bedrock Agents configuration is not used.

---

### ADR-002: LiteLLM as Model Gateway

**Status:** Accepted

**Context:** Seven agents need to call Bedrock models. Direct per-agent Bedrock SDK calls would scatter model configuration, rate-limiting, and observability across every agent codebase.

**Decision:** Deploy LiteLLM as a standalone ECS Fargate service behind an internal ALB. All agents call the ALB endpoint using the OpenAI-compatible API.

**Rationale:**
- Single config file (`litellm_config.yaml`) controls all model routing — a model swap affects one line, not seven codebases
- Centralised rate limiting (RPM/TPM per model) and cost attribution per sub-agent identity
- All Bedrock calls logged in one place (CloudWatch + X-Ray via OpenTelemetry)
- Adding a future model provider (e.g. SageMaker/MedGemma) is a one-line config addition

**Consequences:** LiteLLM ECS service is an additional operational component. Its availability is on the critical path for all agent calls; it is auto-scaled (2–6 tasks) to mitigate this.

---

### ADR-003: Bedrock AgentCore as Managed Agent Runtime

**Status:** Accepted

**Context:** The original design proposed self-managed Fargate tasks per sub-agent, requiring ECS task definitions, DynamoDB session state, manual auto-scaling, and per-container observability wiring.

**Decision:** Deploy all Strands agents on Amazon Bedrock AgentCore.

**Rationale:**

| Concern | Self-managed Fargate | AgentCore |
|---|---|---|
| Session state | DynamoDB (custom) | Built-in |
| Scaling | Manual ECS auto-scaling | Managed invocation scaling |
| Observability | Per-container wiring | Native CloudWatch/X-Ray |
| Deployment unit | ECR image per agent | Strands code registration |

AgentCore eliminates undifferentiated heavy lifting while remaining fully compatible with the Strands SDK.

**Consequences:** Dependency on AgentCore service availability and its regional rollout. No change to Strands agent code — AgentCore is the runtime, not a framework change.

---

### ADR-004: Hybrid Retrieval (Vector + BM25 + Metadata Filter)

**Status:** Accepted

**Context:** Biomedical queries mix semantic intent ("mechanism of resistance") with precise identifiers (gene symbols, drug names, NCT IDs). Vector-only search performs poorly on exact identifiers; keyword-only search misses semantic similarity.

**Decision:** Use hybrid retrieval: vector k-NN + BM25 keyword search, merged via Reciprocal Rank Fusion, then reranked with Bedrock Rerank. Metadata filters (corpus, date, document type) applied at query time.

**Rationale:**
- Vector search covers semantic similarity for concept-level queries
- BM25 covers exact term matching critical for gene/drug/identifier lookups
- RRF merge is parameter-free and robust across query types
- Metadata filters prevent cross-corpus contamination (e.g. regulatory docs appearing in literature results)

**Consequences:** OpenSearch Serverless index must maintain both a k-NN vector field and a BM25 text field per document. Bedrock Knowledge Bases manages this natively.

---

### ADR-005: AWS CDK (Python) over Terraform

**Status:** Accepted

**Context:** Infrastructure-as-code tool selection for all AWS resources.

**Decision:** Use AWS CDK with Python.

**Rationale:**
- Native AWS construct library with first-class support for AgentCore, Bedrock Knowledge Bases, and OpenSearch Serverless
- Python aligns with the agent codebase — one language across infrastructure and application
- CDK constructs abstract common patterns (VPC, ALB, Fargate service) without boilerplate HCL
- AWS-managed L2/L3 constructs reduce configuration surface compared to Terraform provider resources

**Consequences:** CDK requires a Node.js runtime for synthesis (even though stacks are written in Python). Team must be comfortable with CDK's construct model and CloudFormation deployment.

---

### ADR-006: Streamlit for Phase 1 Demo UI

**Status:** Accepted (Phase 1 only — throwaway)

**Context:** Phase 1 requires a functional UI to validate the end-to-end agent pipeline before the production React SPA is built in Phase 3.

**Decision:** Build a Streamlit app (local execution) for Phase 1 that calls the AgentCore invoke API directly and renders `ResearchResponse` with citations.

**Rationale:**
- Streamlit requires minimal frontend development investment
- Sufficient to validate agent outputs, citation rendering, and response structure
- No hosting infrastructure needed (runs locally during Phase 1)
- Explicitly scoped as throwaway — no code from this UI carries forward to Phase 3

**Consequences:** Streamlit app is discarded at Phase 3. No shared components, state management, or styling are built for it. The API contract (`ResearchQuery`/`ResearchResponse`) is the only artefact that carries forward.

---

### ADR-007: SageMaker + MedGemma Deferred to Future Phase

**Status:** Deferred

**Context:** MedGemma is a specialised biomedical foundation model (Google) deployable on SageMaker. It may offer accuracy advantages for clinical NER and literature synthesis tasks.

**Decision:** Defer MedGemma/SageMaker integration to a future phase.

**Rationale:**
- Current Nova Pro/Nova 2 Lite models via Bedrock are sufficient for Phase 1–4 scope
- LiteLLM's `model_list` makes adding a SageMaker endpoint a single config entry — no agent code changes required
- Deferring avoids SageMaker endpoint management complexity during initial build phases
- Integration can be validated against existing correctness properties when introduced

**Consequences:** When MedGemma is introduced, the change is isolated to `litellm_config.yaml`. No sub-agent code, retrieval logic, or infrastructure stacks require modification.

---

## 6. Trade-offs

| Dimension | Choice Made | Alternative Considered | Key Trade-off |
|---|---|---|---|
| **Managed vs. self-managed agents** | Bedrock AgentCore (managed) | Self-managed Fargate per agent | Less operational control; significantly less infrastructure boilerplate |
| **Model specificity vs. flexibility** | LiteLLM gateway (model-agnostic) | Direct per-agent Bedrock SDK calls | One additional service to operate; model swaps become configuration-only |
| **Retrieval strategy** | Hybrid (vector + BM25 + filter) | Vector-only | Higher index complexity; significantly better recall on identifier-heavy queries |
| **Agent framework** | Strands SDK (code-first) | Bedrock Agents (console-managed) | More code to maintain; full behavioural control and version-control parity |
| **IaC tooling** | AWS CDK (Python) | Terraform | CDK requires Node.js for synthesis; better native AWS construct coverage |
| **Phase 1 UI** | Streamlit (throwaway) | Early React SPA | Zero reusability; eliminates frontend investment during backend validation phase |
| **Simplicity vs. extensibility** | Config-driven model routing | Hardcoded model per agent | Config file is an additional artefact; enables zero-code model swaps |

---

## 7. Phased Implementation Plan

| Phase | Name | Scope | Key Components | Exit Criterion |
|---|---|---|---|---|
| **1** | Enterprise Core | RAG pipeline + full agent specialisation + demo UI | S3 → Step Functions → Bedrock Data Automation → OpenSearch Serverless; all 7 agents on AgentCore (Orchestrator, Literature, Clinical Trials, NER, Regulatory, Internal Knowledge, Synthesis); LiteLLM ECS; MCP servers (PubMed, arXiv, ClinicalTrials.gov, ChEMBL, Tavily); Streamlit demo | All sub-agents operational; multi-source synthesis with full citation coverage; ingestion pipeline running; Streamlit demo renders cited responses end-to-end |
| **2** | Access and API Layer | Authenticated, structured API over Phase 1 core | Amazon API Gateway (REST); Amazon Cognito (user pools, JWT, RBAC); `ResearchQuery`/`ResearchResponse`/`Citation` enforced at API boundary | Authenticated API calls from external client reach orchestrator and return structured cited responses |
| **3** | UI Layer | Production browser interface replacing Streamlit | React SPA; Amazon CloudFront + S3 hosting; multi-turn session UX; citation rendering with source links | Researcher submits queries and views cited responses in browser via production UI |
| **4** | Governance and Observability | Production hardening: compliance, audit, monitoring | Bedrock Guardrails (input/output filtering); IAM least-privilege roles; KMS encryption at rest and in transit; CloudTrail audit; CloudWatch dashboards and alarms; X-Ray distributed tracing; LiteLLM token usage and cost tracking | All agent invocations, model calls, and retrieval events are auditable; guardrails active on all model calls; encryption enforced across all data stores |

---

## 8. Data Models

### ResearchQuery

| Field | Type | Description |
|---|---|---|
| `query_id` | `str` (UUID) | Unique identifier for the query |
| `user_id` | `str` | Cognito subject (authenticated user identity) |
| `text` | `str` | Raw natural-language research question |
| `use_cases` | `list[str]` | Requested sub-agent scopes, e.g. `["literature", "regulatory"]` |
| `filters` | `dict` | Optional metadata filters (corpus, date range, document type) |
| `timestamp` | `datetime` | Query submission time (UTC) |

### ResearchResponse

| Field | Type | Description |
|---|---|---|
| `query_id` | `str` | Matches the originating `ResearchQuery.query_id` |
| `summary` | `str` | Synthesised narrative with inline citation references |
| `sections` | `list[Section]` | Per-use-case structured output sections |
| `citations` | `list[Citation]` | Mandatory — every factual claim backed by at least one citation |
| `agents_used` | `list[str]` | Ordered list of sub-agent IDs invoked (audit trail) |
| `timestamp` | `datetime` | Response generation time (UTC) |

### Citation

| Field | Type | Description |
|---|---|---|
| `source_id` | `str` | Source identifier: PubMed PMID, NCT ID, internal doc ID, etc. |
| `source_type` | `str` | Enum: `"pubmed"` \| `"clinicaltrials"` \| `"regulatory"` \| `"internal"` |
| `title` | `str` | Document or article title |
| `url` | `str` | Resolvable link to the source |
| `relevance` | `float` | Bedrock Rerank score in range `[0.0, 1.0]` |

### DynamoDB Ingestion Metadata Record

| Field | Description |
|---|---|
| `PK` | `doc#<document_id>` |
| `SK` | `meta#<version>` |
| `source` | Origin source identifier |
| `corpus` | Target OpenSearch index (e.g. `pubmed_literature`) |
| `ingest_timestamp` | ISO 8601 ingestion time |
| `chunk_count` | Number of chunks indexed |
| `status` | Ingestion state (`success`, `failed`, `pending`) |
| `s3_uri` | S3 path of the original document |

---

## 9. Data Ingestion Boundary

### S3 as the Curated Data Zone Boundary

The ingestion pipeline described in this architecture **begins at Amazon S3**. S3 is the curated data zone — documents must be present in the designated S3 bucket before this pipeline activates. What happens before S3 is explicitly out of scope for this system.

### Internal Document Sources

Internal organisational documents (clinical study reports, investigator brochures, internal research memos) originate in enterprise content management systems:

- **OpenText Documentum** — clinical and regulatory document management
- **Veeva Vault** — submission-ready regulatory and clinical content

These systems feed documents into S3 via a **Data Engineering pipeline** owned and operated by the data platform team. That pipeline handles authentication to the CMS, document extraction, format normalisation, and controlled delivery into the designated S3 prefix.

### Scope Boundary

| In Scope (this system) | Out of Scope |
|---|---|
| S3 event detection and pipeline trigger | CMS-to-S3 extraction (Documentum, Veeva) |
| Document validation and classification (Lambda) | Data Engineering pipeline operations |
| Chunking via Bedrock Data Automation | CMS access control and versioning |
| Embedding via Nova Multimodal Embeddings | Document lifecycle management in CMS |
| Indexing into OpenSearch Serverless | |
| Metadata recording in DynamoDB | |
| EventBridge scheduled sync (PubMed, arXiv, ClinicalTrials.gov) | |

The contract between the Data Engineering team and this system is a well-defined S3 prefix and object naming convention. Changes to upstream CMS systems require no changes to this ingestion pipeline.

---

## 10. Governance and Compliance Considerations

### 10.1 Source Attribution Invariant

Every `ResearchResponse` produced by the system **must** contain at least one `Citation` entry for every factual claim in the `summary` and `sections` fields. This is a hard invariant — the Synthesis agent enforces it at composition time, and API Gateway rejects any response that returns an empty `citations` list. This invariant directly supports regulatory and audit requirements in life sciences research.

### 10.2 Audit Trail

All API calls, model invocations, and agent-to-agent communications are captured by **AWS CloudTrail**. CloudTrail records are immutable and retained per organisational policy. The `agents_used` field in every `ResearchResponse` provides an application-level audit trail of which sub-agents contributed to each response. Distributed request tracing via **AWS X-Ray** links the user query through every downstream service call (AgentCore → LiteLLM → Bedrock → OpenSearch).

### 10.3 Access Control Tiers

| Tier | Mechanism | Scope |
|---|---|---|
| User authentication | Amazon Cognito (JWT) | API access; role-based corpus access |
| Service-to-service | IAM task roles (least privilege) | Each ECS/Lambda/AgentCore service has a scoped role |
| Secrets | AWS Secrets Manager | API keys retrieved at agent initialisation; never in code or environment variables |
| Encryption at rest | AWS KMS | S3, DynamoDB, OpenSearch Serverless, Secrets Manager |
| Encryption in transit | TLS 1.2+ | All service-to-service calls within the VPC and externally |

No wildcard IAM policies are permitted. Each service role grants only the minimum permissions required for its function.

Document-level access control (which documents a user may retrieve) is enforced at the retrieval layer via mandatory metadata filters derived from Cognito group membership. See **Section 11** for the full RBAC model.

### 10.4 Content Safety

**Amazon Bedrock Guardrails** are applied on all model inputs and outputs across every sub-agent and the orchestrator. Guardrails enforce:

- Input filtering: blocks prompt injection, off-topic queries, and sensitive data patterns
- Output filtering: blocks hallucinated regulatory claims, personally identifiable information, and content that violates configured content policies
- Denied topics: configurable per deployment context

When Guardrails block a request, the system returns a structured refusal response with a policy reason code (never a raw model error). All guardrail trigger events are logged to CloudTrail for compliance review.

### 10.5 Data Residency and Model Invocation

All Bedrock model invocations occur within the AWS region of deployment. No data leaves the AWS region boundary during retrieval, embedding generation, or model inference. External MCP server calls (PubMed, ClinicalTrials.gov, arXiv, ChEMBL) transmit only query terms — no internal document content or user PII is sent to external sources.

---

## 11. Document-Level RBAC

Document-level access control is enforced at the retrieval layer — before any document content is passed to the LLM. This is a security control, not a research filter. A user can only receive documents they are entitled to see, regardless of query intent. Entitlement is derived from Cognito group membership and applied as a mandatory pre-filter on every OpenSearch and Bedrock Knowledge Bases retrieval call.

---

### 11.1 Access Tier Model

Documents are tagged at ingestion time with an `access_tier` metadata attribute. The Data Engineering team sets this attribute in the S3 object metadata (`x-amz-meta-access-tier`) before the RAG ingestion pipeline processes the document. The ingestion Lambda (State 1: validate/classify) reads this attribute and writes it to the DynamoDB metadata record and the OpenSearch document metadata.

| Access Tier | Example Document Types | Allowed Cognito Groups |
|---|---|---|
| `scientific` | Research papers, clinical trial data, lab reports | `researchers`, `scientists`, `admins` |
| `regulatory` | FDA/EMA submissions, compliance documents | `regulatory-affairs`, `admins` |
| `clinical` | Clinical protocols, patient-adjacent documents | `clinical-team`, `admins` |

Documents missing the `access_tier` attribute are indexed with `access_tier: "unclassified"` and excluded from all retrieval by default.

---

### 11.2 Enforcement Flow

```
User query
    │
    ▼
API Gateway
    │  Validates Cognito JWT (Bearer token)
    ▼
Extract Cognito groups from JWT claims
    │  e.g. ["researchers", "scientists"]
    ▼
Map groups → allowed_tiers
    │  Lookup in DynamoDB Access Policy Table
    │  e.g. ["scientific"]
    ▼
Construct mandatory MetadataFilter
    │  { "access_tier": { "$in": ["scientific"] } }
    │  Injected into ResearchQuery.mandatory_access_filter
    ▼
Orchestrator passes ResearchQuery (with filter) to each sub-agent
    │  Sub-agents receive filter unmodified
    ▼
Every retrieval call (OpenSearch + Bedrock Knowledge Bases)
    │  mandatory_access_filter applied first, cannot be overridden
    ▼
Only entitled documents enter the retrieval result set
    │
    ▼
Result set passed to LLM context
    │  No out-of-scope documents reach the model
    ▼
ResearchResponse returned to user
```

---

### 11.3 Implementation Rules

1. The `access_tier` filter is **always applied** — it cannot be overridden by query parameters, agent instructions, or any runtime condition.
2. The filter is constructed by the API layer (Phase 2) from Cognito claims and injected into every `ResearchQuery` as the `mandatory_access_filter` field.
3. Sub-agents receive the filter as part of `ResearchQuery.filters` and must pass it unmodified to every retrieval call.
4. The filter applies at the **retrieval step** of each sub-agent, not at the synthesis step — the Synthesis agent must never receive documents outside the user's entitlement.
5. Documents with a missing or unrecognised `access_tier` value are **excluded from all retrieval results** (deny-by-default).

---

### 11.4 DynamoDB Access Policy Table

A dedicated DynamoDB table stores the group-to-tier policy. It is managed by administrators and read at query time to resolve each user's allowed tiers.

**Table schema:**

| Attribute | Type | Description |
|---|---|---|
| `PK` | `str` | `group#<cognito_group_name>` |
| `SK` | `str` | `policy#v1` |
| `allowed_tiers` | `list[str]` | Access tiers this group may retrieve |
| `description` | `str` | Human-readable group description |
| `last_updated` | `str` | ISO 8601 timestamp of last policy change |

**Initial policy seed data:**

| PK | SK | allowed_tiers | description |
|---|---|---|---|
| `group#researchers` | `policy#v1` | `["scientific"]` | Research scientists — scientific corpus only |
| `group#scientists` | `policy#v1` | `["scientific"]` | Scientists — scientific corpus only |
| `group#regulatory-affairs` | `policy#v1` | `["scientific", "regulatory"]` | Regulatory affairs — scientific and regulatory corpora |
| `group#clinical-team` | `policy#v1` | `["scientific", "clinical"]` | Clinical team — scientific and clinical corpora |
| `group#admins` | `policy#v1` | `["scientific", "regulatory", "clinical"]` | Administrators — all corpora |
