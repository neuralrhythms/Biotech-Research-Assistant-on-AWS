# Biomedical Research Assistant — Phase 1 Architecture Diagram

> **Purpose:** Visual reference for the Phase 1 core RAG + Agents + MCP pipeline.
> Covers data flow from document ingestion through to cited response generation.
> Use this as the reference for the Draw.io / Lucidchart elaborated diagram.

---

## 1. End-to-End System Overview

```mermaid
flowchart TB
    classDef user        fill:#1a73e8,color:#fff,stroke:#1557b0,rx:8
    classDef aws_svc     fill:#FF9900,color:#000,stroke:#cc7a00,rx:6
    classDef aoss        fill:#7B42BC,color:#fff,stroke:#5a2e8a,rx:6
    classDef bedrock     fill:#3F8624,color:#fff,stroke:#2d6119,rx:6
    classDef lambda_svc  fill:#E87722,color:#fff,stroke:#b55a15,rx:6
    classDef mcp_svc     fill:#0073BB,color:#fff,stroke:#005a94,rx:6
    classDef storage     fill:#3B48CC,color:#fff,stroke:#2a35a0,rx:6
    classDef gateway     fill:#8C4FFF,color:#fff,stroke:#6b35d4,rx:6

    USER(["🔬 Researcher\n(Streamlit Demo)"]):::user

    subgraph PRESENTATION["Presentation Layer"]
        STREAMLIT["Streamlit UI\n(local — Phase 1)"]:::aws_svc
    end

    subgraph ORCHESTRATION["Agent Orchestration Layer  ·  Bedrock AgentCore + Strands SDK"]
        ORCH["Orchestrator Agent\n🧠 Nova Pro"]:::bedrock
        subgraph AGENTS["Specialist Sub-Agents"]
            direction LR
            LIT["Literature\nNova Pro"]:::bedrock
            CT["Clinical Trials\nNova 2 Lite"]:::bedrock
            NER["NER / Extraction\nNova 2 Lite"]:::bedrock
            REG["Regulatory\nNova 2 Lite"]:::bedrock
            INT["Internal Knowledge\nNova 2 Lite"]:::bedrock
        end
        SYN["Synthesis / Report Agent\n🧠 Nova Pro"]:::bedrock
    end

    subgraph GATEWAY["Model Gateway Layer"]
        LITELLM["LiteLLM ECS Service\nInternal ALB · Port 4000"]:::gateway
    end

    subgraph KNOWLEDGE["RAG / Knowledge Layer"]
        subgraph KB["Bedrock Knowledge Bases"]
            KB1["pubmed_literature KB"]:::bedrock
            KB2["clinical_trials KB"]:::bedrock
            KB3["regulatory_docs KB"]:::bedrock
            KB4["internal_knowledge KB"]:::bedrock
        end
        AOSS[("Amazon OpenSearch Serverless\nFAISS kNN + BM25 Hybrid\n4 indices · access_tier filter")]:::aoss
    end

    subgraph MCP["External Sources  ·  MCP Lambda Servers"]
        direction LR
        PM["PubMed\n(NCBI E-utilities)"]:::mcp_svc
        AX["arXiv\n(Preprint API)"]:::mcp_svc
        CL["ClinicalTrials.gov\n(REST v2)"]:::mcp_svc
        CH["ChEMBL\n(EBI REST)"]:::mcp_svc
        TV["Tavily\n(Web Search)"]:::mcp_svc
    end

    subgraph INGESTION["Data Ingestion Layer"]
        S3["S3 Curated\nData Zone"]:::storage
        SFN["Step Functions\nIngestion Pipeline"]:::aws_svc
        EMBED_FN["Embed Lambda\nTitan Embed Text v2"]:::lambda_svc
        IDX_FN["Index Lambda\nopenserach-py"]:::lambda_svc
        META["DynamoDB\nDocument Metadata"]:::storage
    end

    %% User flow
    USER --> STREAMLIT --> ORCH

    %% Orchestrator chains agents
    ORCH -->|"plan sequence"| LIT
    ORCH -->|"plan sequence"| CT
    ORCH -->|"plan sequence"| NER
    ORCH -->|"plan sequence"| REG
    ORCH -->|"plan sequence"| INT
    LIT & CT & NER & REG & INT -->|"accumulated context"| SYN
    SYN -->|"cited ResearchResponse"| ORCH
    ORCH -->|"final response"| STREAMLIT

    %% Agents → LiteLLM → Bedrock
    AGENTS --> LITELLM
    SYN --> LITELLM
    ORCH --> LITELLM
    LITELLM -->|"Nova Pro / Nova 2 Lite"| BEDROCK_API[/"Amazon Bedrock\nFoundation Models"/]:::bedrock

    %% Agents → Knowledge Bases
    LIT -->|retrieve| KB1
    CT  -->|retrieve| KB2
    REG -->|retrieve| KB3
    INT -->|retrieve| KB4
    KB1 & KB2 & KB3 & KB4 --> AOSS

    %% Agents → MCP
    LIT -->|tool call| PM
    LIT -->|tool call| AX
    CT  -->|tool call| CL
    REG -->|tool call| CH
    INT -->|tool call| TV

    %% Ingestion pipeline
    CMS(["Clinical CMS\nDocumentum / Veeva\n(Data Eng. owned)"]):::user
    CMS -->|"CMS → S3\n(out of scope)"| S3
    S3 -->|"EventBridge trigger"| SFN
    SFN -->|"chunk → embed"| EMBED_FN
    EMBED_FN -->|"embed → index"| IDX_FN
    IDX_FN -->|"bulk index"| AOSS
    SFN -->|"metadata record"| META
```

---

## 2. Ingestion Pipeline Detail

```mermaid
flowchart LR
    classDef storage  fill:#3B48CC,color:#fff,stroke:#2a35a0,rx:6
    classDef fn       fill:#E87722,color:#fff,stroke:#b55a15,rx:6
    classDef aoss     fill:#7B42BC,color:#fff,stroke:#5a2e8a,rx:6
    classDef aws_svc  fill:#FF9900,color:#000,stroke:#cc7a00,rx:6

    S3(["S3\nRaw Documents\ns3://…/scientific/"]):::storage
    EB["EventBridge\nS3 Object Created"]:::aws_svc
    SFN["Step Functions\nExpress Workflow"]:::aws_svc

    subgraph PIPELINE["5-State Ingestion Pipeline"]
        S1["State 1\nValidate & Classify\n• Read x-amz-meta-access-tier\n• Classify corpus by S3 prefix\n• Deny-by-default: missing tier → unclassified"]:::fn
        S2["State 2\nExtract & Chunk\n• pdfplumber text extraction\n• 1500-char overlapping chunks\n• Write chunks JSON to S3"]:::fn
        S3B["State 3\nEmbed\n• Titan Embed Text v2\n• 1024-dim FAISS-compatible vectors\n• Write embeddings JSON to S3"]:::fn
        S4["State 4\nIndex OpenSearch\n• opensearch-py AWSV4SignerAuth\n• Bulk index to corpus index\n• access_tier field on every doc"]:::fn
        S5["State 5\nWrite Metadata\n• DynamoDB PK: doc#id SK: meta#v1\n• status, chunks, access_tier, s3_uri"]:::fn
    end

    AOSS[("AOSS\nFAISS kNN Index\naccess_tier field")]:::aoss
    DDB[("DynamoDB\nDocumentMetadata")]:::storage

    S3 -->|"ObjectCreated"| EB --> SFN
    SFN --> S1 --> S2 --> S3B --> S4 --> S5
    S4 -->|"39 chunks indexed"| AOSS
    S5 -->|"ingestion record"| DDB
```

---

## 3. Query → Response Flow (RAG + Agents)

```mermaid
sequenceDiagram
    actor R as Researcher
    participant UI as Streamlit UI
    participant OA as Orchestrator Agent<br/>(Nova Pro)
    participant LIT as Literature Agent
    participant INT as Internal Knowledge Agent
    participant SYN as Synthesis Agent
    participant LITELLM as LiteLLM Gateway
    participant AOSS as OpenSearch Serverless
    participant PM as PubMed MCP
    participant NP as Nova Pro<br/>(Bedrock)

    R->>UI: Submit query + use_cases
    UI->>OA: ResearchQuery (mandatory_access_filter)

    Note over OA: Plan sub-agent sequence<br/>from use_cases

    OA->>LIT: invoke(query, access_filter)
    LIT->>LITELLM: embed + search
    LITELLM->>NP: Nova Pro inference
    LIT->>PM: pubmed_search(query)
    PM-->>LIT: PMIDs + metadata
    LIT->>AOSS: hybrid retrieve (kNN + BM25)<br/>filter: access_tier=scientific
    AOSS-->>LIT: ranked chunks
    LIT-->>OA: literature_result + citations

    OA->>INT: invoke(query, access_filter, prior_results)
    INT->>AOSS: hybrid retrieve<br/>filter: access_tier=scientific
    AOSS-->>INT: ranked internal chunks
    INT-->>OA: internal_result + citations

    OA->>SYN: compose(all_results, access_filter)
    SYN->>LITELLM: generate cited summary
    LITELLM->>NP: Nova Pro synthesis
    NP-->>SYN: cited ResearchResponse
    SYN-->>OA: ResearchResponse<br/>(summary + citations + agents_used)

    OA-->>UI: ResearchResponse
    UI-->>R: Rendered answer with [Source N] citations
```

---

## 4. Document-Level RBAC (Access Tier Enforcement)

```mermaid
flowchart TD
    classDef pass  fill:#3F8624,color:#fff,stroke:#2d6119,rx:6
    classDef deny  fill:#CC2929,color:#fff,stroke:#991f1f,rx:6
    classDef check fill:#FF9900,color:#000,stroke:#cc7a00,rx:6
    classDef store fill:#3B48CC,color:#fff,stroke:#2a35a0,rx:6

    REQ(["Incoming Query\nwith mandatory_access_filter"])

    subgraph INGEST_RBAC["Ingestion — tagging"]
        TAG["State 1: read\nx-amz-meta-access-tier"]:::check
        MISSING{"access_tier\npresent?"}
        UNCLASS["Tag as 'unclassified'\n(deny-by-default)"]:::deny
        TAGGED["Tag document with\naccess_tier value"]:::pass
    end

    subgraph RETRIEVAL_RBAC["Retrieval — enforcement"]
        FILTER["Build mandatory_access_filter\nfrom Cognito JWT claims\n(Phase 2 — deferred)"]:::check
        HARDCODE["Phase 1: hardcoded\naccess_tier=scientific"]:::check
        AOSS_Q["OpenSearch query\nfilter: {term: {access_tier: 'scientific'}}"]:::check
        RESULT{"Documents\npass filter?"}
        ALLOW["Include in\nretrieval context ✅"]:::pass
        BLOCK["Exclude — never\nenters LLM context ❌"]:::deny
    end

    TAG --> MISSING
    MISSING -- No --> UNCLASS
    MISSING -- Yes --> TAGGED

    REQ --> HARDCODE --> FILTER --> AOSS_Q --> RESULT
    RESULT -- Yes --> ALLOW
    RESULT -- No  --> BLOCK
```

---

## 5. Technology Stack Reference

```mermaid
mindmap
  root((Biomedical\nResearch\nAssistant))
    Presentation
      Streamlit (Phase 1 demo)
      React SPA + CloudFront/S3 (Phase 3)
      API Gateway + Cognito (Phase 2)
    Agent Orchestration
      Strands Agents SDK
      Bedrock AgentCore (runtime)
      Nova Pro (orchestrator · synthesis · literature)
      Nova 2 Lite (clinical · NER · regulatory · internal)
    Model Gateway
      LiteLLM ECS Fargate
      Internal ALB (VPC-only)
      Future: MedGemma via SageMaker
    RAG / Knowledge
      Bedrock Knowledge Bases (4 corpora)
      OpenSearch Serverless (FAISS kNN + BM25)
      Titan Embed Text v2 (1024-dim)
      Bedrock Rerank
    External Sources (MCP)
      PubMed E-utilities
      arXiv API
      ClinicalTrials.gov REST v2
      ChEMBL (EBI)
      Tavily (web search)
    Data Ingestion
      Amazon S3 curated data zone
      Step Functions 5-state express workflow
      pdfplumber for MVP - BDA for production
      DynamoDB document metadata
    Governance
      RBAC access_tier filter (retrieval layer)
      AWS CloudTrail + CloudWatch
      Bedrock Guardrails (Phase 4)
      KMS encryption (Phase 4)
    Infrastructure
      AWS CDK Python (4 Phase Stages)
      Fargate (LiteLLM only)
      Lambda (MCP servers · ingestion)
      ECR
```

---

## 6. AWS Console Evidence — Phase 1 Deployment

### Step Functions Ingestion Pipeline — Execution Graph

The diagram below shows the AWS Step Functions visual workflow for the 5-state ingestion pipeline. All states completed successfully (green checkmarks). Each `Catch #1` branch routes any state failure to the `IngestionFailed` terminal state, ensuring the pipeline fails cleanly with a structured error.

> **Source:** AWS Step Functions Console → State machine → Executions → Graph inspector

![Step Functions Ingestion Pipeline Execution Graph](visuals/stepfunctions_graph.svg)

| State | Lambda Handler | Responsibility |
|---|---|---|
| ValidateClassify | `validate_classify.py` | Read `access_tier` from S3 metadata, classify corpus |
| ExtractChunk | `extract_chunk.py` | Extract text (pdfplumber), split into 1500-char chunks |
| Embed | `embed.py` | Generate 1024-dim vectors (Titan Embed Text v2) |
| IndexOpenSearch | `index_opensearch.py` | Bulk index chunks into AOSS with RBAC metadata |
| WriteMetadata | `write_metadata.py` | Persist ingestion record to DynamoDB |

---

### Phase 1 CloudFormation Stacks — All Deployed

The screenshot below shows all 8 Phase 1 CloudFormation stacks with `CREATE_COMPLETE` status (IngestionStack shows `UPDATE_COMPLETE` after the log-level fix). Each stack description maps directly to its architectural layer.

> **Source:** AWS CloudFormation Console → Stacks → Filter: Active

| Stack | Status | Layer |
|---|---|---|
| BiomedKnowledgeBaseStack | CREATE_COMPLETE | Bedrock Knowledge Bases — 4 corpora backed by OpenSearch Serverless |
| BiomedVectorStoreStack | CREATE_COMPLETE | OpenSearch Serverless collection and k-NN indices (4 corpora) |
| BiomedMcpStack | CREATE_COMPLETE | MCP Lambda functions — PubMed, arXiv, ClinicalTrials.gov, ChEMBL, Tavily |
| BiomedGatewayStack | CREATE_COMPLETE | LiteLLM model gateway — ECR, ECS Fargate, internal ALB |
| BiomedIngestionStack | UPDATE_COMPLETE | Data ingestion pipeline — S3, EventBridge, Step Functions, Lambda, DynamoDB |
| BiomedAccessPolicyStack | CREATE_COMPLETE | DynamoDB RBAC access policy table |
| BiomedNetworkStack | CREATE_COMPLETE | Shared VPC, subnets, and security groups |
| CDKToolkit | CREATE_COMPLETE | CDK bootstrap stack |
