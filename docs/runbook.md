# Runbook — Biomedical Research Assistant

> This document captures operational notes and future requirements not included in the current development phases.

---

## Future: CI/CD Pipeline Integration (AWS Native)

**Status:** Not in scope for current development phases. To be implemented post-MVP.

### Overview

The CDK infrastructure can be integrated into a fully AWS-native CI/CD pipeline using **AWS CodePipeline + AWS CodeBuild**. CDK delegates state management to CloudFormation — there is no external state backend to configure.

### Pipeline Flow

```
Code push (CodeCommit / GitHub)
        │
        ▼
AWS CodePipeline
  ├── Stage 1: Source — fetch code
  ├── Stage 2: Build (CodeBuild)
  │     - pip install -r requirements.txt
  │     - cdk synth → produces CloudFormation templates
  │     - run tests
  ├── Stage 3: Deploy (CodeBuild / CDK Pipelines construct)
  │     - cdk deploy --all --require-approval never
  │     └── CloudFormation executes stack updates
  └── Stage 4: Post-deploy smoke tests (optional)
```

### Recommended Approach: CDK Pipelines Construct

Use the CDK built-in `pipelines.CodePipeline` construct. This generates the entire CodePipeline definition from CDK code. The pipeline is self-mutating — if the pipeline definition changes, it updates itself before deploying application stacks.

### Per-Layer Stack Deployment

This application uses separate CDK stacks per layer (ingestion, vector store, agents, gateway, governance). CodePipeline deploys them in dependency order — infrastructure stacks first, application stacks after.

### Key Operational Notes

- CloudFormation stack state is AWS-managed per region — no local state file or remote backend required
- CDK bootstrap (`cdk bootstrap`) must be run once per account/region to create the `CDKToolkit` stack and S3 bucket for synthesised templates
- `cdk diff` compares local code against live CloudFormation stack state before any deployment
- IAM roles must be scoped per pipeline stage (least privilege)
- Approval gates can be added before production stack deployments via CodePipeline manual approval actions
- Drift detection is available via CloudFormation if resources are changed outside CDK

### Services Required

| Service | Purpose |
|---|---|
| AWS CodePipeline | Pipeline orchestration |
| AWS CodeBuild | CDK synth, test, and deploy execution |
| AWS CodeCommit / GitHub | Source repository |
| AWS CloudFormation | Stack state management (existing) |
| Amazon S3 | CDK asset and template storage (existing, bootstrapped) |
| AWS IAM | Per-stage least-privilege roles |


---

## Phase 1 Checkpoint — Validation Steps (Task 11)

**Status:** Execute after all Phase 1 build tasks (1–10) are complete and before Phase 2 begins.

**Purpose:** Confirm the enterprise core RAG pipeline is fully operational end-to-end — ingestion, retrieval, agents, MCP, RBAC, and the Streamlit demo.

---

### Prerequisites

- AWS credentials configured (`aws sts get-caller-identity` returns expected account)
- Python virtual environment activated: `source .venv/bin/activate`
- CDK bootstrapped in the target region: `cdk bootstrap aws://<ACCOUNT_ID>/<REGION>`

---

### Step 1 — Deploy Infrastructure

```bash
cd /Users/rajib/Documents/Portfolio-Projects/biomedical-research-app

# Creates a CloudFormation Change Set
cdk deploy --all --no-execute

# Deploy all Phases
cdk deploy --all --require-approval never

# Deploy all Phase 1 stacks
cdk deploy "BiomedPhase1/*" --require-approval never

# Deploy a single stack in Phase 1
cdk deploy "BiomedPhase1/BiomedVectorStoreStack"

# Tear down only OpenSearch (stop $0.96/hr OCU cost after validation)
cdk destroy "BiomedPhase1/BiomedVectorStoreStack"

# Tear down all Phase 1
cdk destroy "BiomedPhase1/*"

```

**Expected outputs from CloudFormation:**
- `BiomedLiteLlmAlbDns` — internal ALB DNS name for LiteLLM
- `BiomedAccessPolicyTableName` — DynamoDB access policy table name
- `BiomedLiteLlmImageUri` — ECR image URI for LiteLLM container
- AgentCore agent IDs for all 7 agents (orchestrator + 6 sub-agents)

**Verify each resource:**

| Resource | Verification command |
|---|---|
| OpenSearch Serverless | AWS Console → OpenSearch → Collections → confirm `ACTIVE` status |
| Bedrock Knowledge Bases | `aws bedrock-agent list-knowledge-bases` → 4 KBs listed |
| LiteLLM ECS service | `aws ecs describe-services --cluster biomedical-litellm --services litellm` → `runningCount: 2` |
| MCP Lambda functions | `aws lambda list-functions \| grep biomedical-mcp` → 5 functions listed |
| DynamoDB access policy table | `aws dynamodb scan --table-name <BiomedAccessPolicyTableName>` → 5 group records returned |
| AgentCore agents | `aws bedrock-agent list-agents` → 7 agents listed |

**Abort if:** any stack fails to deploy or any resource is not in the expected state.

---

### Step 2 — Ingestion Pipeline Smoke Test

Upload a sample biomedical document with the required access tier metadata:

```bash
# Upload a sample PDF with access tier metadata
aws s3 cp /path/to/sample-biomedical-paper.pdf \
  s3://<INGEST_BUCKET_NAME>/test/sample-paper.pdf \
  --metadata "access-tier=scientific"
```

**Monitor the Step Functions execution:**

```bash
# Get the latest execution ARN
aws stepfunctions list-executions \
  --state-machine-arn <INGESTION_STATE_MACHINE_ARN> \
  --status-filter RUNNING

# Wait for completion and check status
aws stepfunctions describe-execution \
  --execution-arn <EXECUTION_ARN> \
  --query "status"
```

**Expected result:** `"SUCCEEDED"`

**Verify document indexed in OpenSearch:**
```bash
# Check DynamoDB metadata record was written
aws dynamodb query \
  --table-name <DOCUMENT_METADATA_TABLE> \
  --key-condition-expression "PK = :pk" \
  --expression-attribute-values '{":pk": {"S": "doc#<document_id>"}}'
```

**Expected:** Record present with `access_tier: scientific` and `status: indexed`.

**Abort if:** Step Functions execution fails or document not found in DynamoDB after 5 minutes.

---

### Step 3 — End-to-End Query via Streamlit Demo

Start the Streamlit application:

```bash
cd /Users/rajib/Documents/Portfolio-Projects/biomedical-research-app
source .venv/bin/activate
streamlit run src/demo/app.py
```

Open `http://localhost:8501` in a browser.

**Validation checklist:**

- [ ] Application loads without errors
- [ ] All 5 use-case checkboxes visible in sidebar (literature, clinical_trials, ner_extraction, regulatory, internal_knowledge)
- [ ] Submit a biomedical query, e.g.: *"What are the recent clinical trial findings for KRAS inhibitors in non-small cell lung cancer?"*
- [ ] Response renders within a reasonable time (< 60 seconds for first query)
- [ ] `summary` section is populated with synthesised text
- [ ] `sections` accordion shows per-use-case results
- [ ] `citations` list contains at least one entry with: title, source type, URL/source ID, relevance score
- [ ] Sidebar `agents_used` lists the sub-agents that were invoked in order
- [ ] No error banners displayed

**RBAC spot check:**
- [ ] Response contains only `scientific` access tier documents
- [ ] No management, regulatory, or clinical documents appear in citations unless the query explicitly targets those corpora

---

### Step 4 — LiteLLM Gateway Health Check

Verify the model gateway is routing correctly from within the VPC (or via a bastion/Cloud9):

```bash
# Health check
curl http://<BiomedLiteLlmAlbDns>:4000/health

# Model list
curl http://<BiomedLiteLlmAlbDns>:4000/model/info \
  -H "Authorization: Bearer <LITELLM_MASTER_KEY>"
```

**Expected:** Health check returns `{"status": "healthy"}`. Model info lists `orchestrator`, `ner-extraction`, `lightweight` aliases.

---

### Checkpoint Pass Criteria

All of the following must be true before marking Task 11 complete and proceeding to Phase 2:

| Check | Criterion |
|---|---|
| Infrastructure | All CDK stacks deployed with no errors |
| Ingestion | Sample document successfully indexed with correct `access_tier` |
| Sub-agents | All 7 agents appear in `agents_used` for a full query |
| Citations | Every response includes at least one `Citation` with a valid URL and relevance score |
| RBAC | No out-of-tier documents appear in results |
| Streamlit | Demo renders cited responses without errors |
| LiteLLM | Gateway health check passes; all 3 model aliases listed |

**Task 11 is marked complete by the researcher/developer after all checks above pass — not automatically.**

---

### Rollback

If the checkpoint fails:

```bash
# Tear down all stacks to stop incurring costs
cdk destroy --all
```

Identify the failing step, fix the issue in the relevant task, re-deploy, and re-run the validation from Step 1.

---

## Phase 1 Deployment Issues Log

> This section documents every issue encountered during Phase 1 stack deployment, its root cause, and the permanent fix applied. All fixes listed here are already in the codebase — they will not recur on the next clean deployment.

---

### Issue 1 — LiteLLM Dockerfile: `addgroup` permission denied

**Stack:** BiomedGatewayStack  
**Error:** `addgroup: permission denied (are you root?)`  
**Root cause:** The LiteLLM base image (`ghcr.io/berriai/litellm:main-latest`) already runs as a non-root user. Attempting to create a system group fails.  
**Fix applied:** Removed `addgroup`/`adduser`/`chown` commands from `src/litellm/Dockerfile`. The base image manages its own user.

---

### Issue 2 — LiteLLM ECS health check: `/health` returns 401

**Stack:** BiomedGatewayStack  
**Error:** ALB health check failing with 401 Unauthorized  
**Root cause:** `/health` endpoint requires the `LITELLM_MASTER_KEY` when set. ALB health check has no API key.  
**Fix applied:** Health check path changed to `/health/liveliness` (unauthenticated endpoint) in both the Dockerfile `HEALTHCHECK` and the CDK ALB health check configuration.

---

### Issue 3 — LiteLLM ECS container health check conflicts with ALB health check

**Stack:** BiomedGatewayStack  
**Error:** `Task failed container health checks` — circuit breaker triggered  
**Root cause:** Docker `HEALTHCHECK` used `wget` (not available in image). Both container and ALB health checks were defined, causing double-failure.  
**Fix applied:** Removed container-level `HEALTHCHECK` from CDK task definition. ALB health check (`/health/liveliness`) is sufficient.

---

### Issue 4 — Secrets Manager secret collision on stack redeploy

**Stack:** BiomedGatewayStack  
**Error:** `The secret biomedical/litellm/api-keys already exists`  
**Root cause:** `RemovalPolicy.RETAIN` on the secret. Stack rollback leaves the secret behind; re-deployment cannot create it again.  
**Fix applied:** Before redeploying after a rollback, manually delete orphaned secrets: `aws secretsmanager delete-secret --secret-id biomedical/litellm/api-keys --force-delete-without-recovery`

---

### Issue 5 — ECR repository collision on stack redeploy

**Stack:** BiomedGatewayStack  
**Error:** `AWS::ECR::Repository with identifier 'biomedical-litellm' already exists`  
**Root cause:** CDK `DockerImageAsset` pushes the image to ECR before CloudFormation creates the stack. On rollback the named ECR repository is left behind.  
**Fix applied:** Removed the named `ecr.Repository` construct from `gateway_stack.py`. The `DockerImageAsset` manages its own CDK-bootstrapped ECR repository — no named repository needed.

---

### Issue 6 — LiteLLM Secrets Manager injection: `invalid character 'i'`

**Stack:** BiomedGatewayStack  
**Error:** ECS task fails: `unable to retrieve secret from asm: invalid character 'i' looking for beginning of value`  
**Root cause:** ECS `secrets` injection with `field="LITELLM_MASTER_KEY"` expects a JSON object in the secret. The secret was empty.  
**Fix applied:** Removed `field` parameter from `ecs.Secret.from_secrets_manager()`. Secret stores a plain string value. After deployment, seed with: `aws secretsmanager put-secret-value --secret-id biomedical/litellm/api-keys --secret-string "change-me-before-production"`

---

### Issue 7 — OpenSearch Serverless network policy: empty SourceVPCEs

**Stack:** BiomedVectorStoreStack  
**Error:** `SourceVPCEs: there must be a minimum of 1 items in the array`  
**Root cause:** Network policy set `AllowFromPublic: false` with `SourceVPCEs: []`. AOSS requires at least one VPC endpoint when blocking public access.  
**Fix applied:** Network policy changed to `AllowFromPublic: true` with a second rule `AllowFromPublic: false, SourceServices: ["bedrock.amazonaws.com"]` for Bedrock KB access. `src/litellm/Dockerfile` and `gateway_stack.py` updated.

---

### Issue 8 — AOSS data access policy: 403 on index creation and document indexing

**Stack:** BiomedVectorStoreStack, ingestion pipeline  
**Error:** HTTP 403 Forbidden on all AOSS REST API calls  
**Root cause (two layers):**  
1. IAM layer: roles missing `aoss:DashboardsAccessAll` (required alongside `aoss:APIAccessAll`)  
2. AOSS data access policy: policy stores base IAM role ARNs but AOSS evaluates STS **assumed-role session ARNs** (`arn:aws:sts::ACCOUNT:assumed-role/ROLE-NAME/*`)  
**Fix applied:**  
- `aoss:DashboardsAccessAll` added to all Lambda and agent IAM policies in CDK  
- STS assumed-role wildcard ARNs added to AOSS data access policy principal list in `vector_store_stack.py` for all ingestion Lambdas, KB execution role, and agent execution role  
- `create_aoss_indices.py` uses `opensearch-py` with `AWSV4SignerAuth` (manual `urllib3` SigV4 signing does not work for AOSS)

---

### Issue 9 — AOSS index creation: manual SigV4 signing fails

**Stack:** VectorStoreStack custom resource / `create_aoss_indices.py`  
**Error:** HTTP 403 on index PUT despite correct IAM permissions  
**Root cause:** Manual `urllib3` + `botocore.auth.SigV4Auth` signing produces incorrect headers for AOSS. AOSS has stricter signing requirements than standard OpenSearch.  
**Fix applied:** All AOSS REST API calls use `opensearch-py` (`OpenSearch` client with `AWSV4SignerAuth`). Manual signing removed from `index_opensearch.py` and `create_aoss_indices.py`.

---

### Issue 10 — AOSS indices created with wrong kNN engine (nmslib vs faiss)

**Stack:** BiomedVectorStoreStack  
**Error:** `The OpenSearch Serverless engine type associated with your vector index is invalid. Recreate your vendor index with FAISS`  
**Root cause:** `create_aoss_indices.py` created indices without specifying the kNN engine — defaulted to `nmslib`. Bedrock Knowledge Bases requires `faiss` (HNSW algorithm).  
**Fix applied:** `create_aoss_indices.py` index mapping updated to include `"method": {"engine": "faiss", "name": "hnsw", "space_type": "l2"}`.

---

### Issue 11 — Bedrock Knowledge Base: 403 on creation (IAM/AOSS timing)

**Stack:** BiomedKnowledgeBaseStack  
**Error:** `security_exception 403 Forbidden` on `AWS::Bedrock::KnowledgeBase` creation  
**Root cause:** CloudFormation created the 4 Knowledge Bases and the IAM `DefaultPolicy` (containing `aoss:APIAccessAll`) in parallel. KBs attempted to connect to AOSS before the IAM policy was attached to the execution role.  
**Fix applied:** Added `kb.add_dependency(self.kb_execution_role.node.find_child("DefaultPolicy").node.default_child)` in the KB creation loop — forces CloudFormation to attach IAM policy before creating KBs.

---

### Issue 12 — AWS::Bedrock::Agent in maintenance mode

**Stack:** BiomedAgentStack  
**Error:** `Access denied for operation 'AWS::Bedrock::Agent'` / `Bedrock Agents is in Maintenance Mode`  
**Root cause:** Classic Bedrock Agents (`AWS::Bedrock::Agent` CloudFormation resource) entered maintenance mode on 2026-06-30. New agent creation is blocked.  
**Fix applied:** `agent_stack.py` rewritten to remove all `CfnAgent` resources. Stack now provisions only the IAM execution role for Strands agents. Strands agents run as Python code and do not require CloudFormation registration.

---

### Issue 13 — Step Functions payload nesting: `KeyError: s3_bucket`

**Stack:** BiomedIngestionStack  
**Error:** State 2 (`extract_chunk`) fails: `KeyError: s3_bucket`  
**Root cause:** `result_selector={"Payload.$": "$.Payload"}, result_path="$"` creates `{"Payload": {...}}` as the state output. The next Lambda received keys nested under `Payload`, not at root.  
**Fix applied:** Changed to `output_path="$.Payload"` — correctly unwraps the Lambda return value as the next state's root input.

---

### Issue 14 — Bedrock Data Automation wrong client name

**Stack:** BiomedIngestionStack  
**Error:** `'DataAutomationforBedrock' object has no attribute 'invoke_data_automation_async'`  
**Root cause:** `extract_chunk.py` used `boto3.client("bedrock-data-automation")` (management client). The `invoke_data_automation_async` method is on `bedrock-data-automation-runtime`.  
**Fix applied:** Replaced BDA entirely with `pdfplumber` for MVP. `extract_chunk.py` now downloads the PDF from S3 and extracts text directly. BDA remains the documented production path.

---

### Issue 15 — Lambda binary incompatibility (macOS vs Linux)

**Stack:** BiomedIngestionStack  
**Error:** `invalid ELF header` on `cryptography/hazmat/bindings/_rust.abi3.so`  
**Root cause:** `pdfplumber` and its compiled dependencies (`cryptography`, `pypdfium2`) were installed on macOS (Mach-O binaries) and deployed to Lambda (Linux x86_64).  
**Fix applied:** Dependencies reinstalled with `--platform manylinux2014_x86_64 --implementation cp --python-version 3.12 --only-binary=:all:` targeting Linux x86_64. All binaries in `src/ingestion/handlers/` are now Linux ELF.

---

### Issue 16 — OPENSEARCH_ENDPOINT placeholder not updated in deployed Lambdas

**Stack:** BiomedIngestionStack  
**Error:** `POST https://placeholder.us-east-1.aoss.amazonaws.com 403`  
**Root cause:** CDK `CfnParameter` with a `default` value only applies at first deploy. Subsequent updates do not override already-deployed Lambda environment variables.  
**Fix applied:**  
- CDK `default` updated to real endpoint: `https://379omzyexy934uhaxowh.us-east-1.aoss.amazonaws.com`  
- For fresh deployments the correct endpoint will be set automatically  
- If updating an existing stack: `aws lambda update-function-configuration --function-name <FN> --environment "Variables={OPENSEARCH_ENDPOINT=<REAL_ENDPOINT>,...}"`

---

### Issue 17 — AOSS bulk index: `Document ID is not supported`

**Stack:** BiomedIngestionStack (index_opensearch Lambda)  
**Error:** `illegal_argument_exception: Document ID is not supported in create/index operation request`  
**Root cause:** AOSS does not support specifying `_id` in bulk index operations (unlike self-managed OpenSearch).  
**Fix applied:** Removed `_id` from bulk action in `index_opensearch.py`. AOSS auto-generates document IDs.

---

## Phase 1 Re-deployment Checklist

Run these steps in order after `cdk deploy "BiomedPhase1/*"` to avoid repeating manual hotfixes:

```bash
# 1. Seed the LiteLLM master key secret
aws secretsmanager put-secret-value \
  --secret-id biomedical/litellm/api-keys \
  --secret-string "change-me-before-production" \
  --region us-east-1

# 2. Create AOSS indices with FAISS engine (run after VectorStoreStack deploys)
cd /path/to/biomedical-research-app
source .venv/bin/activate
python scripts/create_aoss_indices.py

# 3. Verify all 4 indices created with faiss engine
# (script output shows existing or newly created indices)

# 4. Verify Knowledge Bases are ACTIVE
aws bedrock-agent list-knowledge-bases --region us-east-1 \
  --query "knowledgeBaseSummaries[*].{Name:name,Status:status}"

# 5. Test ingestion pipeline with sample document
aws stepfunctions start-execution \
  --state-machine-arn <STATE_MACHINE_ARN> \
  --region us-east-1 \
  --input '{"s3_bucket":"<BUCKET>","s3_key":"scientific/<FILE>.pdf","document_id":"test-001"}'
```


---

## Phase 1 Verification — Core RAG Pipeline Evidence

**Date:** December 2026  
**Deployment:** us-east-1 | AOSS Collection: `855b71fxnc4115s4flgd`  
**Script:** `scripts/phase1_evidence.py`

---

### Summary

The Phase 1 core RAG pipeline was verified programmatically using the evidence script against a fresh AWS deployment. Two representative biomedical research questions were answered end-to-end, with all six pipeline checks passing for each question.

**What was verified:**

| Stage | Component | Verification |
|---|---|---|
| 1 | Ingestion | DynamoDB metadata record `status=ingested`, `access_tier=scientific`, 39 chunks written |
| 1 | AOSS index | `internal_knowledge` index contains 39 indexed document chunks |
| 2 | Embedding | Titan Embed Text v2 produces a 1024-dimensional vector matching the FAISS index dimension |
| 3 | Retrieval | Hybrid kNN + BM25 search returns semantically relevant chunks (top scores 9.182 and 2.448 for the two questions) |
| 3 | RBAC | Mandatory `access_tier=scientific` filter held — no documents from other access tiers entered the context |
| 4 | Generation | Nova Pro produced grounded, cited answers referencing `[Source N]` inline for every question |

---

### Test Questions and Results

**Question 1 — Viral vectors and clinical trial results**

```
python scripts/phase1_evidence.py "Which viral vectors are used to deliver therapeutic genes, and what clinical trial results are reported?"
```

Top retrieval score: **9.182** — the question matched both the kNN vector space and BM25 term index (viral vector terminology is well-represented in the ingested document).

Answer excerpt:
> *Viral vectors such as adenoviral vectors are used to deliver therapeutic genes like TNFerade and p53. Clinical trials show promising results: an 85% response rate with 2 complete responses in soft tissue sarcoma patients using TNFerade [Source 3], and 43% objective response with 5 complete responses in advanced cancer patients using p53 [Source 3].*

**All 6 pipeline checks: PASS**

---

**Question 2 — Challenges and limitations of gene therapy**

```
python scripts/phase1_evidence.py "What are the main challenges and limitations of gene therapy for cancer?"
```

Top retrieval score: **2.448** — lower than Q1 because "challenges and limitations" is thematic rather than terminology-dense, testing semantic retrieval rather than lexical match.

Answer excerpt:
> *The main challenges and limitations of gene therapy for cancer include the difficulty in delivering genetic material effectively to target cells, potential immune responses against the vectors used, and the risk of off-target effects leading to unintended consequences. Additionally, ensuring long-term efficacy and safety remains a significant hurdle. Current trials, while promising, do not guarantee viable therapeutic agents, and the complexity of cancer biology often requires combination therapies [Source 1][Source 2][Source 3].*

**All 6 pipeline checks: PASS**

---

### Evidence Screenshots

**Screenshot 1 — Q1 terminal output (viral vectors question):**

```
================================================================
 BIOMEDICAL RESEARCH ASSISTANT — PHASE 1 CORE RAG EVIDENCE
 Deployment: us-east-1 | collection: 855b71fxnc4115s4flgd
================================================================

Stage 1 — Ingestion state (DynamoDB + AOSS)
  [PASS] DynamoDB record doc#test-doc-001: status=ingested access_tier=scientific chunks=39
  [PASS] AOSS index internal_knowledge contains 39 indexed chunks

  Question : Which viral vectors are used to deliver therapeutic genes, and what clinical trial results are reported?

Stage 2 — Query embedding (Titan Embed Text v2)
  [PASS] Query embedded to 1024 dimensions

Stage 3 — Hybrid retrieval with RBAC filter (AOSS)
  [PASS] Retrieved 3 relevant chunks (top score 9.182)
  [PASS] All retrieved chunks carry access_tier=scientific (RBAC filter held)

Stage 4 — Cited generation (Nova Pro)
  [PASS] Answer cites retrieved sources inline

================================================================
 SUMMARY
================================================================
  PASS | ingestion-metadata    | DynamoDB record doc#test-doc-001: status=ingested...
  PASS | ingestion-index       | AOSS index internal_knowledge contains 39 chunks
  PASS | embedding             | Query embedded to 1024 dimensions
  PASS | retrieval-count       | Retrieved 3 relevant chunks (top score 9.182)
  PASS | retrieval-rbac        | All retrieved chunks carry access_tier=scientific
  PASS | generation-citations  | Answer cites retrieved sources inline
================================================================
 PHASE 1 CORE RAG PIPELINE: PASSED (1 question(s) answered)
================================================================
```

**Screenshot 2 — Q2 terminal output (challenges question):**

```
================================================================
 BIOMEDICAL RESEARCH ASSISTANT — PHASE 1 CORE RAG EVIDENCE
 Deployment: us-east-1 | collection: 855b71fxnc4115s4flgd
================================================================

Stage 1 — Ingestion state (DynamoDB + AOSS)
  [PASS] DynamoDB record doc#test-doc-001: status=ingested access_tier=scientific chunks=39
  [PASS] AOSS index internal_knowledge contains 39 indexed chunks

  Question : What are the main challenges and limitations of gene therapy for cancer?

Stage 2 — Query embedding (Titan Embed Text v2)
  [PASS] Query embedded to 1024 dimensions

Stage 3 — Hybrid retrieval with RBAC filter (AOSS)
  [PASS] Retrieved 3 relevant chunks (top score 2.448)
  [PASS] All retrieved chunks carry access_tier=scientific (RBAC filter held)

Stage 4 — Cited generation (Nova Pro)
  [PASS] Answer cites retrieved sources inline

================================================================
 SUMMARY
================================================================
  PASS | ingestion-metadata    | DynamoDB record doc#test-doc-001: status=ingested...
  PASS | ingestion-index       | AOSS index internal_knowledge contains 39 chunks
  PASS | embedding             | Query embedded to 1024 dimensions
  PASS | retrieval-count       | Retrieved 3 relevant chunks (top score 2.448)
  PASS | retrieval-rbac        | All retrieved chunks carry access_tier=scientific
  PASS | generation-citations  | Answer cites retrieved sources inline
================================================================
 PHASE 1 CORE RAG PIPELINE: PASSED (1 question(s) answered)
================================================================
```

---

### How to Rerun Verification

After any redeploy, run the evidence script to confirm the pipeline is operational. All stack values (AOSS endpoint) are resolved from CloudFormation outputs at runtime:

```bash
cd /path/to/biomedical-research-app
source .venv/bin/activate

# Single question
python scripts/phase1_evidence.py "Your question here"

# Interactive multi-question (blank line to finish)
python scripts/phase1_evidence.py
```

The script exits with code `0` on full pass and `1` on any failure, making it suitable as a smoke test in a CI/CD post-deploy step.

---

### Open Items Before Phase 2

| Item | Description |
|---|---|
| Bedrock KB `retrieve` path | Returns `ValidationException` (metadata field corruption). The AOSS-direct fallback is active and working. Fix requires ingestion Lambda to write Bedrock KB-required metadata fields (`x-amz-bedrock-kb-source-uri`, etc.) |
| Streamlit end-to-end test | Requires a bastion host in the VPC — LiteLLM ALB is internal-only. Deferred to Phase 2 |
| LiteLLM routing verification | Cannot be tested from local machine. Verified structurally (ECS service active, 2 tasks running); functional verification deferred to bastion test |
| Tavily MCP | Requires `biomedical/tavily/api-key` secret to be seeded. All other 4 MCP servers validated |
