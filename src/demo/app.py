"""
Streamlit demo UI for the Biomedical Research Assistant — Phase 1.

Calls OrchestratorAgent directly (no API Gateway — Phase 2 concern).
Renders ResearchResponse with summary, per-use-case sections, and
clickable citations. Uses a hardcoded researcher identity with a
scientific-tier mandatory access filter.

Entry point: run with `streamlit run src/demo/app.py` from the project root.
"""

import uuid
import logging
from datetime import datetime, timezone

import streamlit as st
from pathlib import Path
import dotenv
# Load .env from project root for local development
_env_path = Path(__file__).parent.parent.parent / ".env"
if _env_path.exists():
    dotenv.load_dotenv(_env_path)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Phase 1: hardcoded researcher identity — replaced by Cognito JWT in Phase 2.
DEMO_USER_ID = "demo-researcher-001"
DEMO_MANDATORY_ACCESS_FILTER: dict = {"access_tier": {"$in": ["scientific"]}}

ALL_USE_CASES: list[str] = [
    "literature",
    "clinical_trials",
    "ner_extraction",
    "regulatory",
    "internal_knowledge",
]

USE_CASE_LABELS: dict[str, str] = {
    "literature":         "Literature (PubMed / arXiv)",
    "clinical_trials":    "Clinical Trials (ClinicalTrials.gov)",
    "ner_extraction":     "NER / Entity Extraction",
    "regulatory":         "Regulatory (FDA / EMA)",
    "internal_knowledge": "Internal Knowledge Base",
}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _get_orchestrator():
    """
    Instantiate OrchestratorAgent once per Streamlit server process.

    Cached with st.cache_resource so sub-agent instances are reused across
    reruns. Returns None on import or initialisation failure.
    """
    try:
        from src.agents.orchestrator import OrchestratorAgent  # noqa: PLC0415
        return OrchestratorAgent()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to load OrchestratorAgent: %s", exc)
        return None


def _render_citation(cit) -> None:
    """
    Render a single Citation as a styled entry with title, source type,
    relevance score, and a clickable URL.

    Parameters
    ----------
    cit : Citation
        The citation dataclass instance to display.
    """
    score_pct = int(cit.relevance * 100)
    source_badge = f"`{cit.source_type}`"

    if cit.url:
        title_link = f"[{cit.title}]({cit.url})"
    else:
        title_link = cit.title or "*No title*"

    st.markdown(
        f"{title_link}  \n"
        f"{source_badge} &nbsp;·&nbsp; Relevance: **{score_pct}%**"
        f" &nbsp;·&nbsp; ID: `{cit.source_id}`",
        unsafe_allow_html=False,
    )


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Biomedical Research Assistant",
    page_icon="🧬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar — use case selection, identity info, agents trace
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🧬 Biomedical Research Assistant")
    st.caption("Phase 1 Demo — Researcher Identity")

    st.divider()

    st.subheader("Use Cases")
    selected_use_cases: list[str] = [
        uc
        for uc in ALL_USE_CASES
        if st.checkbox(USE_CASE_LABELS[uc], value=True, key=f"uc_{uc}")
    ]

    st.divider()

    st.subheader("Identity")
    st.info(
        f"**User:** {DEMO_USER_ID}\n\n"
        "**Access tier:** scientific\n\n"
        "*(hardcoded for Phase 1)*",
        icon="🔒",
    )

    # Agents-used panel — populated after a successful query.
    st.divider()
    st.subheader("Agents Used")
    agents_placeholder = st.empty()
    agents_placeholder.caption("*Submit a query to see which agents were invoked.*")


# ---------------------------------------------------------------------------
# Main area — query input
# ---------------------------------------------------------------------------

st.header("Research Query")

query_text: str = st.text_area(
    label="Enter your research question",
    placeholder=(
        "e.g. What are the latest Phase 3 clinical trial results for "
        "GLP-1 receptor agonists in NASH?"
    ),
    height=100,
    label_visibility="collapsed",
)

submit_button = st.button("Submit Query", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Query execution and response rendering
# ---------------------------------------------------------------------------

if submit_button:
    if not query_text.strip():
        st.warning("Please enter a research question before submitting.")
        st.stop()

    if not selected_use_cases:
        st.warning("Select at least one use case before submitting.")
        st.stop()

    orchestrator = _get_orchestrator()
    if orchestrator is None:
        st.error(
            "OrchestratorAgent could not be initialised. "
            "Check that AWS credentials and environment variables are configured. "
            "See the terminal logs for details."
        )
        st.stop()

    # Build ResearchQuery with the demo researcher identity.
    from src.models import ResearchQuery  # noqa: PLC0415

    research_query = ResearchQuery(
        query_id=str(uuid.uuid4()),
        user_id=DEMO_USER_ID,
        text=query_text.strip(),
        use_cases=selected_use_cases,
        filters={},
        mandatory_access_filter=DEMO_MANDATORY_ACCESS_FILTER,
        timestamp=datetime.now(tz=timezone.utc),
    )

    with st.spinner("Running agent pipeline…"):
        try:
            response = orchestrator.handle_query(research_query)
        except Exception as exc:  # noqa: BLE001
            logger.exception(
                "Agent pipeline failed for query_id=%s: %s",
                research_query.query_id,
                exc,
            )
            st.error(
                f"The agent pipeline encountered an error:\n\n`{exc}`\n\n"
                "Check AWS credentials, network access, and terminal logs for details."
            )
            st.stop()

    # Update sidebar agents panel.
    if response.agents_used:
        agents_placeholder.markdown(
            "\n".join(f"- `{agent}`" for agent in response.agents_used)
        )
    else:
        agents_placeholder.caption("*No agents recorded.*")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Summary")
    st.markdown(response.summary if response.summary else "*No summary returned.*")

    # ------------------------------------------------------------------
    # Per-use-case sections
    # ------------------------------------------------------------------
    if response.sections:
        st.divider()
        st.subheader("Sections")
        for section in response.sections:
            label = USE_CASE_LABELS.get(section.use_case, section.use_case)
            with st.expander(f"**{label}**", expanded=True):
                st.markdown(section.content if section.content else "*No content.*")

                if section.citations:
                    st.markdown("**Citations for this section:**")
                    for cit in section.citations:
                        _render_citation(cit)

    # ------------------------------------------------------------------
    # All citations
    # ------------------------------------------------------------------
    st.divider()
    if response.citations:
        st.subheader(f"All Citations ({len(response.citations)})")
        for cit in response.citations:
            _render_citation(cit)
    else:
        st.info("No citations returned.")
