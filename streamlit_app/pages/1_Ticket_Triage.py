# ============================================================
# streamlit_app/pages/1_Ticket_Triage.py
# ============================================================
# Streamlit page for Task 1 — Intelligent Ticket Triage.
#
# Features:
#   - Input form for ticket subject and body
#   - Optional enrichment fields (plan tier, channel, etc.)
#   - Load existing ticket by ID from tickets.json
#   - Streaming-style output with live spinner
#   - Structured result display with colour-coded urgency
#   - Knowledge base documents shown with relevance scores
#   - Full JSON export of the triage response
# ============================================================

import json
import sys
import time
import traceback
from pathlib import Path

import streamlit as st

# ── Page config MUST be first ────────────────────────────────
st.set_page_config(
    page_title="Ticket Triage — AI Support System",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Path setup ───────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ── DIAGNOSTIC BANNER — always shows ─────────────────────────
st.info(
    f"🔧 **DEBUG INFO**  \n"
    f"`__file__` = `{__file__}`  \n"
    f"`PROJECT_ROOT` = `{PROJECT_ROOT}`  \n"
    f"`PROJECT_ROOT exists` = `{PROJECT_ROOT.exists()}`  \n"
    f"`src/ exists` = `{(PROJECT_ROOT / 'src').exists()}`  \n"
    f"`src/config exists` = `{(PROJECT_ROOT / 'src' / 'config').exists()}`  \n"
    f"`CWD` = `{Path.cwd()}`"
)

# ── Safe imports ─────────────────────────────────────────────
try:
    from src.config.settings import get_settings
    from src.models.ticket_models import (
        TicketChannel,
        TicketInput,
        PlanTier,
        TriageResponse,
    )
    st.success("✅ All imports loaded successfully")
except Exception as e:
    st.error("❌ IMPORT FAILED")
    st.code(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}", language="python")
    st.stop()



# ============================================================
# CSS (shared subset)
# ============================================================

def inject_css() -> None:
    st.markdown(
        """
        <style>
        .main .block-container { padding-top: 1.5rem; max-width: 1200px; }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header { visibility: hidden; }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        }
        [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

        .section-header {
            color: #38bdf8;
            font-size: 1rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            border-bottom: 1px solid #1e3a5f;
            padding-bottom: 0.4rem;
            margin: 1.2rem 0 0.8rem 0;
        }
        .urgency-badge {
            display: inline-block;
            padding: 0.3rem 0.9rem;
            border-radius: 20px;
            font-weight: 700;
            font-size: 1rem;
        }
        .p1 { background:#450a0a; color:#f87171; border:1px solid #991b1b; }
        .p2 { background:#431407; color:#fb923c; border:1px solid #9a3412; }
        .p3 { background:#422006; color:#fbbf24; border:1px solid #92400e; }
        .p4 { background:#052e16; color:#4ade80; border:1px solid #166534; }

        .result-card {
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 1.2rem;
            margin: 0.5rem 0;
        }
        .result-card h4 { color: #38bdf8; margin-bottom: 0.5rem; }

        .kb-doc {
            background: #0f172a;
            border: 1px solid #1e3a5f;
            border-radius: 8px;
            padding: 0.8rem;
            margin: 0.4rem 0;
        }
        .kb-doc .title { color: #7dd3fc; font-weight: 600; }
        .kb-doc .meta  { color: #64748b; font-size: 0.8rem; }

        .draft-box {
            background: #0c1a2e;
            border: 1px solid #1d4ed8;
            border-radius: 8px;
            padding: 1.2rem;
            color: #e2e8f0;
            font-family: Georgia, serif;
            line-height: 1.8;
            white-space: pre-wrap;
        }
        .info-box {
            background: #0c1a2e;
            border-left: 4px solid #1d4ed8;
            border-radius: 0 8px 8px 0;
            padding: 0.8rem 1rem;
            margin: 0.8rem 0;
        }
        .info-box p { color: #93c5fd; margin: 0; font-size: 0.88rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Sidebar
# ============================================================

def render_sidebar() -> None:
    with st.sidebar:

        st.markdown("# 🎫 Ticket Triage")

        st.markdown("---")

        st.markdown("#### 📋 Navigation")

        st.page_link(
            "app.py",
            label="🏠 Home",
        )

        st.page_link(
            "pages/1_Ticket_Triage.py",
            label="🎫 Ticket Triage",
        )

        st.page_link(
            "pages/2_TAM_Summary.py",
            label="📊 TAM Summary",
        )

        st.markdown("---")

        st.markdown(
            """
            #### How it works

            1. Enter a ticket subject & body
            2. Optionally enrich with plan tier, channel, etc.
            3. Click **Run Triage**
            4. Review classification, KB docs, and draft response


            #### Urgency Levels

            🔴 **P1** — Critical / System Down (1h SLA)

            🟠 **P2** — High / Major Degradation (4h SLA)

            🟡 **P3** — Medium / Partial Issue (24h SLA)

            🟢 **P4** — Low / Question (72h SLA)
            """
        )
# ============================================================
# Urgency Badge Helper
# ============================================================

def urgency_badge(urgency: str) -> str:
    css_class = urgency.lower()
    return (
        f'<span class="urgency-badge {css_class}">'
        f'{urgency}</span>'
    )


# ============================================================
# Input Form
# ============================================================

def render_input_form() -> dict | None:
    """
    Render the ticket input form.

    Returns:
        Dict of form values if submitted, None otherwise.
    """
    st.markdown("## 🎫 Intelligent Ticket Triage")
    st.markdown(
        """
        <div class="info-box">
            <p>
                Enter a support ticket below. The AI agent will classify it,
                retrieve relevant knowledge base articles, recommend a team,
                and generate a professional draft response.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Load existing ticket option ───────────────────────────
    with st.expander("📂 Load Existing Ticket by ID", expanded=False):
        col1, col2 = st.columns([3, 1])
        with col1:
            ticket_id_input = st.text_input(
                "Ticket ID",
                placeholder="e.g. TKT-0001",
                key="load_ticket_id",
            )
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            load_clicked = st.button("Load", key="load_ticket_btn")

        if load_clicked and ticket_id_input.strip():
            _load_ticket_by_id(ticket_id_input.strip())

    st.markdown("---")

    # ── Manual input form ─────────────────────────────────────
    with st.form("triage_form", clear_on_submit=False):
        st.markdown(
            '<div class="section-header">Ticket Information</div>',
            unsafe_allow_html=True,
        )

        subject = st.text_input(
            "Subject *",
            value=st.session_state.get("prefill_subject", ""),
            placeholder="Brief description of the issue",
            help="Required. The subject line of the support ticket.",
        )

        body = st.text_area(
            "Body *",
            value=st.session_state.get("prefill_body", ""),
            placeholder=(
                "Describe the issue in detail. Include:\n"
                "• What is happening\n"
                "• When it started\n"
                "• How many users are affected\n"
                "• Any error messages or codes"
            ),
            height=180,
            help="Required. Full ticket body text.",
        )

        st.markdown(
            '<div class="section-header">Optional Enrichment</div>',
            unsafe_allow_html=True,
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            plan_tier = st.selectbox(
                "Plan Tier",
                options=["(not specified)", "starter", "growth", "business", "enterprise"],
                index=0,
                help="Customer subscription tier.",
            )

        with col2:
            channel = st.selectbox(
                "Channel",
                options=["(not specified)", "email", "chat", "phone", "portal", "slack"],
                index=0,
                help="How the ticket was submitted.",
            )

        with col3:
            company = st.text_input(
                "Company",
                value=st.session_state.get("prefill_company", ""),
                placeholder="e.g. Acme Corp",
                help="Customer company name.",
            )

        col4, col5 = st.columns(2)
        with col4:
            account_id = st.text_input(
                "Account ID",
                value=st.session_state.get("prefill_account_id", ""),
                placeholder="e.g. ACC-0001",
                help="Links ticket to accounts.json.",
            )
        with col5:
            product = st.text_input(
                "Product",
                value=st.session_state.get("prefill_product", ""),
                placeholder="e.g. DataStream Pro",
                help="Product name if known.",
            )

        st.markdown("<br>", unsafe_allow_html=True)

        submitted = st.form_submit_button(
            "🚀 Run Triage",
            use_container_width=True,
            type="primary",
        )

        if submitted:
            return {
                "subject": subject,
                "body": body,
                "plan_tier": (
                    None if plan_tier == "(not specified)" else plan_tier
                ),
                "channel": (
                    None if channel == "(not specified)" else channel
                ),
                "company": company or None,
                "account_id": account_id or None,
                "product": product or None,
            }

    return None


def _load_ticket_by_id(ticket_id: str) -> None:
    """Load a ticket from the repository and prefill the form."""
    try:
        from src.data.ticket_repository import get_ticket_repository
        repo   = get_ticket_repository()
        ticket = repo.get_by_id(ticket_id)

        if ticket is None:
            st.error(
                f"Ticket '{ticket_id}' not found in tickets.json."
            )
            return

        st.session_state["prefill_subject"]    = ticket.subject
        st.session_state["prefill_body"]       = ticket.body
        st.session_state["prefill_company"]    = ticket.company or ""
        st.session_state["prefill_account_id"] = ticket.account_id or ""
        st.session_state["prefill_product"]    = ticket.product or ""
        st.success(
            f"✅ Loaded ticket {ticket_id}: {ticket.subject[:50]}"
        )
        st.rerun()

    except Exception as e:
        st.error(f"Error loading ticket: {e}")


# ============================================================
# Run Triage
# ============================================================

def run_triage(form_data: dict) -> TriageResponse | None:
    """
    Run the triage agent and return the response.

    Args:
        form_data: Dict from the input form.

    Returns:
        TriageResponse or None on error.
    """
    try:
        from src.agents.triage_agent import TriageAgent

        # Build TicketInput
        ticket = TicketInput(
            subject=form_data["subject"],
            body=form_data["body"],
            account_id=form_data.get("account_id"),
            company=form_data.get("company"),
            product=form_data.get("product"),
            channel=(
                TicketChannel(form_data["channel"])
                if form_data.get("channel")
                else None
            ),
            plan_tier=(
                PlanTier(form_data["plan_tier"].lower())
                if form_data.get("plan_tier")
                else None
            ),
        )

        agent    = TriageAgent()
        response = agent.triage(ticket)
        return response

    except Exception as e:
        st.error(f"❌ Triage failed: {e}")
        return None


# ============================================================
# Result Display
# ============================================================

def render_triage_result(response: TriageResponse) -> None:
    """
    Render the triage result in a structured, readable layout.

    Args:
        response: The TriageResponse to display.
    """
    st.markdown("---")
    st.markdown("## ✅ Triage Results")

    # ── Top-level summary bar ─────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("**Urgency**")
        urgency = response.classification.urgency.value
        st.markdown(urgency_badge(urgency), unsafe_allow_html=True)

    with col2:
        st.metric(
            "SLA",
            f"{response.suggested_sla_hours}h",
            help="Required response time based on urgency",
        )

    with col3:
        st.metric(
            "Confidence",
            f"{response.classification.confidence_score:.0%}",
            help="Model confidence in the classification",
        )

    with col4:
        escalate = response.classification.escalation_recommended
        st.metric(
            "Escalate",
            "YES ⚠️" if escalate else "No",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Classification ────────────────────────────────────────
    st.markdown(
        '<div class="section-header">📋 Classification</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Product Area**")
        st.info(response.classification.product_area.value.replace("_", " ").title())

    with col2:
        st.markdown("**Issue Category**")
        st.info(response.classification.issue_category.value.replace("_", " ").title())

    with col3:
        st.markdown("**Recommended Team**")
        st.info(response.recommended_team.value.replace("_", " ").title())

    # Reasoning expander
    with st.expander("🔍 Classification Reasoning", expanded=False):
        st.markdown(response.classification.reasoning)
        st.markdown("---")
        st.markdown(f"**Routing Reasoning:** {response.routing_reasoning}")

    # ── Knowledge Base ────────────────────────────────────────
    st.markdown(
        '<div class="section-header">📚 Knowledge Base Articles</div>',
        unsafe_allow_html=True,
    )

    if response.rag_result.documents:
        for doc in response.rag_result.documents:
            relevance_pct = f"{doc.relevance_score:.0%}"
            with st.expander(
                f"📄 {doc.title} — Relevance: {relevance_pct}",
                expanded=False,
            ):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(f"**Category:** {doc.category}")
                with col2:
                    st.markdown(f"**Score:** {doc.relevance_score:.4f}")
                with col3:
                    st.markdown(f"**Source:** `{doc.file_path}`")
                st.markdown("**Snippet:**")
                st.markdown(
                    f"_{doc.content_snippet[:300]}..._"
                    if len(doc.content_snippet) > 300
                    else f"_{doc.content_snippet}_"
                )
    else:
        st.info("No knowledge base documents retrieved.")

    # ── Draft Response ────────────────────────────────────────
    st.markdown(
        '<div class="section-header">✉️ Draft First Response</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="draft-box">{response.draft_response}</div>',
        unsafe_allow_html=True,
    )

    # Copy button
    st.download_button(
        label="📋 Download Draft Response",
        data=response.draft_response,
        file_name=f"draft_response_{response.ticket_id or 'new'}.txt",
        mime="text/plain",
    )

    # ── Metadata ──────────────────────────────────────────────
    with st.expander("⚙️ Response Metadata", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"**Ticket ID:** {response.ticket_id or 'N/A'}")
            st.markdown(f"**Account ID:** {response.account_id or 'N/A'}")
        with col2:
            st.markdown(f"**Model:** {response.model_used}")
            st.markdown(f"**Prompt v:** {response.prompt_version}")
        with col3:
            st.markdown(
                f"**Generated:** "
                f"{response.generated_at.strftime('%Y-%m-%d %H:%M:%S')} UTC"
            )

    # ── JSON Export ───────────────────────────────────────────
    with st.expander("📦 Full JSON Response", expanded=False):
        json_str = response.model_dump_json(indent=2)
        st.code(json_str, language="json")
        st.download_button(
            label="⬇️ Download JSON",
            data=json_str,
            file_name=f"triage_{response.ticket_id or 'result'}.json",
            mime="application/json",
        )


# ============================================================
# Example Tickets
# ============================================================

def render_example_buttons() -> dict | None:
    """
    Render quick-fill example buttons.

    Returns:
        Dict of example data if button clicked, None otherwise.
    """
    st.markdown(
        '<div class="section-header">⚡ Quick Examples</div>',
        unsafe_allow_html=True,
    )

    examples = {
        "🔴 P1 Auth Outage": {
            "subject": "CRITICAL: SSO completely broken — all users locked out",
            "body": (
                "Since 02:00 UTC our entire user base cannot authenticate. "
                "SSO returns 401 for every login attempt. "
                "5,000 users affected. Revenue impact: $20k/hour. "
                "This is a critical production outage requiring immediate response."
            ),
            "plan_tier": "enterprise",
            "channel": "email",
            "company": "GlobalTech Industries",
        },
        "💛 P3 Dashboard Slow": {
            "subject": "Analytics dashboard very slow — 45 second load times",
            "body": (
                "Our analytics dashboard has been extremely slow for a week. "
                "Charts take 45+ seconds to load. "
                "We have a workaround using CSV exports but need this fixed. "
                "12 users affected."
            ),
            "plan_tier": "growth",
            "channel": "chat",
            "company": "Brightfield Analytics",
        },
        "💳 Billing Dispute": {
            "subject": "Invoice overcharge — charged for 500 seats, we have 200",
            "body": (
                "Our March invoice shows charges for 500 seats but we only "
                "have 200 active users per our contract. "
                "This is an overcharge of approximately $8,400. "
                "Finance is holding payment until resolved."
            ),
            "plan_tier": "business",
            "channel": "portal",
            "company": "Meridian Consulting",
        },
    }

    cols = st.columns(len(examples))
    for col, (label, data) in zip(cols, examples.items()):
        with col:
            if st.button(label, use_container_width=True):
                st.session_state["prefill_subject"] = data["subject"]
                st.session_state["prefill_body"]    = data["body"]
                st.session_state["prefill_company"]  = data.get("company", "")
                st.rerun()

    return None


# ============================================================
# Main Page
# ============================================================

def main() -> None:
    inject_css()
    render_sidebar()

    # Check OpenAI key
    settings = get_settings()
    if (
        not settings.openai_api_key
        or settings.openai_api_key.startswith("sk-your")
    ):
        st.warning(
            "⚠️ **OpenAI API key not configured.**  \n"
            "Set `OPENAI_API_KEY` in your `.env` file and restart Streamlit."
        )

    # Example buttons
    render_example_buttons()

    st.markdown("<br>", unsafe_allow_html=True)

    # Input form
    form_data = render_input_form()

    # Run triage if form submitted
    if form_data:
        subject = form_data.get("subject", "").strip()
        body    = form_data.get("body", "").strip()

        if not subject:
            st.error("❌ Subject is required.")
            return
        if not body or len(body.split()) < 3:
            st.error(
                "❌ Body is required and must contain at least 3 words."
            )
            return

        with st.spinner(
            "🤖 Running triage pipeline… "
            "(RAG retrieval → Classification → Routing → Draft response)"
        ):
            start    = time.time()
            response = run_triage(form_data)
            elapsed  = time.time() - start

        if response:
            st.success(
                f"✅ Triage complete in {elapsed:.1f}s — "
                f"{response.summary()}"
            )
            render_triage_result(response)

main()