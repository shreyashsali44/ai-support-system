# ============================================================
# streamlit_app/app.py
# ============================================================
# Main Streamlit application entry point.
#
# This is the landing page of the AI Support System UI.
# Individual feature pages live in streamlit_app/pages/
#
# Pages:
#   1_Ticket_Triage.py  — Task 1: Triage a support ticket
#   2_TAM_Summary.py    — Task 2: Account health summary
#
# Run with:
#   streamlit run streamlit_app/app.py
# ============================================================

import sys
from pathlib import Path

import streamlit as st

# ── Ensure project root is on sys.path ───────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import get_settings

# ============================================================
# Page Configuration — must be first Streamlit call
# ============================================================

st.set_page_config(
    page_title="AI Support System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": (
            "## AI Support System\n"
            "Production-grade AI support triage and account health platform.\n\n"
            "Built with FastAPI · LangChain · FAISS · Streamlit"
        ),
    },
)


# ============================================================
# Custom CSS
# ============================================================

def inject_custom_css() -> None:
    """Inject custom CSS for a modern enterprise UI look."""
    st.markdown(
        """
        <style>
        /* ── Global ── */
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0 !important;
        }
        [data-testid="stSidebar"] .stMarkdown h1,
        [data-testid="stSidebar"] .stMarkdown h2,
        [data-testid="stSidebar"] .stMarkdown h3 {
            color: #38bdf8 !important;
        }

        /* ── Metric Cards ── */
        [data-testid="metric-container"] {
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 1rem;
        }
        [data-testid="metric-container"] label {
            color: #94a3b8 !important;
            font-size: 0.8rem !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        [data-testid="metric-container"] [data-testid="stMetricValue"] {
            color: #f1f5f9 !important;
            font-size: 1.8rem !important;
            font-weight: 700 !important;
        }

        /* ── Hero Banner ── */
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f172a 100%);
            border: 1px solid #1d4ed8;
            border-radius: 16px;
            padding: 3rem 2rem;
            text-align: center;
            margin-bottom: 2rem;
        }
        .hero-banner h1 {
            color: #38bdf8;
            font-size: 2.5rem;
            font-weight: 800;
            margin-bottom: 0.5rem;
        }
        .hero-banner p {
            color: #94a3b8;
            font-size: 1.1rem;
            margin-bottom: 0;
        }

        /* ── Feature Cards ── */
        .feature-card {
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 1.5rem;
            height: 100%;
            transition: border-color 0.2s;
        }
        .feature-card:hover {
            border-color: #38bdf8;
        }
        .feature-card h3 {
            color: #38bdf8;
            font-size: 1.2rem;
            font-weight: 700;
            margin-bottom: 0.75rem;
        }
        .feature-card p {
            color: #94a3b8;
            font-size: 0.9rem;
            line-height: 1.6;
        }
        .feature-card .badge {
            display: inline-block;
            background: #0f172a;
            border: 1px solid #1d4ed8;
            color: #38bdf8;
            font-size: 0.75rem;
            padding: 0.2rem 0.6rem;
            border-radius: 20px;
            margin: 0.2rem;
        }

        /* ── Status Badges ── */
        .status-healthy {
            background: #052e16;
            color: #4ade80;
            border: 1px solid #166534;
            padding: 0.2rem 0.7rem;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .status-warning {
            background: #1c1917;
            color: #fbbf24;
            border: 1px solid #92400e;
            padding: 0.2rem 0.7rem;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .status-critical {
            background: #1f0a0a;
            color: #f87171;
            border: 1px solid #991b1b;
            padding: 0.2rem 0.7rem;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 600;
        }

        /* ── Info Box ── */
        .info-box {
            background: #0c1a2e;
            border-left: 4px solid #1d4ed8;
            border-radius: 0 8px 8px 0;
            padding: 1rem 1.2rem;
            margin: 1rem 0;
        }
        .info-box p {
            color: #93c5fd;
            margin: 0;
            font-size: 0.9rem;
        }

        /* ── Urgency Colors ── */
        .urgency-p1 { color: #ef4444; font-weight: 700; }
        .urgency-p2 { color: #f97316; font-weight: 700; }
        .urgency-p3 { color: #eab308; font-weight: 700; }
        .urgency-p4 { color: #22c55e; font-weight: 700; }

        /* ── Section Headers ── */
        .section-header {
            color: #38bdf8;
            font-size: 1.1rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            border-bottom: 1px solid #1e3a5f;
            padding-bottom: 0.5rem;
            margin-bottom: 1rem;
        }

        /* ── Hide Streamlit branding ── */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Sidebar
# ============================================================

def render_sidebar() -> None:
    """Render the application sidebar with navigation and info."""

    with st.sidebar:
        st.markdown("# 🤖 AI Support")
        st.markdown("### System")
        st.markdown("---")

        st.markdown("#### 📋 Navigation")

        st.page_link(
            "app.py",
            label="🏠 Home",
            icon="🏠",
        )

        st.page_link(
            "pages/1_Ticket_Triage.py",
            label="🎫 Ticket Triage",
            icon="🎫",
        )

        st.page_link(
            "pages/2_TAM_Summary.py",
            label="📊 TAM Summary",
            icon="📊",
        )

        st.markdown("---")


        # System status
        st.markdown("#### 🔧 System Status")
        _render_system_status()


        st.markdown("---")


        # Settings info
        try:
            settings = get_settings()

            st.markdown("#### ⚙️ Configuration")

            st.markdown(
                f"**Model:** `{settings.openai_model}`  \n"
                f"**Prompt v:** `{settings.prompt_version}`  \n"
                f"**Temp:** `{settings.openai_temperature}`  \n"
                f"**Top-K:** `{settings.rag_top_k}`"
            )

        except Exception:
            st.error("Could not load settings")


        st.markdown("---")

        st.markdown(
            """
            <small style='color:#475569'>
            AI Support System v1.0.0<br>
            Built for technical interview<br>
            All data: provided repository only
            </small>
            """,
            unsafe_allow_html=True,
        )


def _render_system_status() -> None:
    """Render live system status indicators in the sidebar."""
    # Check repositories
    try:
        from src.data.ticket_repository import get_ticket_repository
        from src.data.account_repository import get_account_repository

        ticket_repo  = get_ticket_repository()
        account_repo = get_account_repository()
        st.success(
            f"✅ Data loaded  \n"
            f"{ticket_repo.total_count} tickets · "
            f"{account_repo.total_count} accounts"
        )
    except Exception as e:
        st.error(f"❌ Data error: {str(e)[:40]}")

    # Check FAISS
    try:
        from src.rag.embedder import get_embedder
        embedder = get_embedder()
        if embedder.is_ready:
            st.success(
                f"✅ RAG index  \n"
                f"{embedder.document_count} KB docs"
            )
        else:
            st.warning("⚠️ RAG index not ready")
    except Exception as e:
        st.error(f"❌ RAG error: {str(e)[:40]}")

    # Check OpenAI key
    try:
        settings = get_settings()
        key_ok   = bool(
            settings.openai_api_key
            and not settings.openai_api_key.startswith("sk-your")
        )
        if key_ok:
            st.success("✅ OpenAI configured")
        else:
            st.warning("⚠️ OpenAI key not set")
    except Exception:
        st.error("❌ Settings error")


# ============================================================
# Home Page Content
# ============================================================

def render_home() -> None:
    """Render the main home page content."""

    # ── Hero Banner ───────────────────────────────────────────
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🤖 AI Support System</h1>
            <p>
                Production-grade AI platform for intelligent ticket triage
                and TAM account health analysis
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── System Metrics ────────────────────────────────────────
    st.markdown(
        '<div class="section-header">📊 System Overview</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)

    try:
        from src.data.ticket_repository import get_ticket_repository
        from src.data.account_repository import get_account_repository
        from src.rag.embedder import get_embedder

        ticket_repo  = get_ticket_repository()
        account_repo = get_account_repository()
        embedder     = get_embedder()

        with col1:
            st.metric(
                label="🎫 Support Tickets",
                value=f"{ticket_repo.total_count:,}",
                help="Total tickets loaded from tickets.json",
            )
        with col2:
            st.metric(
                label="🏢 Customer Accounts",
                value=f"{account_repo.total_count:,}",
                help="Total accounts loaded from accounts.json",
            )
        with col3:
            st.metric(
                label="📚 KB Documents",
                value=f"{embedder.document_count:,}",
                help="Knowledge base documents indexed in FAISS",
            )
        with col4:
            at_risk = len(account_repo.get_at_risk_accounts())
            st.metric(
                label="⚠️ At-Risk Accounts",
                value=f"{at_risk:,}",
                help="Accounts with health_status = at_risk or critical",
            )

    except Exception as e:
        st.error(f"Could not load system metrics: {e}")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Feature Cards ─────────────────────────────────────────
    st.markdown(
        '<div class="section-header">🚀 Features</div>',
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown(
            """
            <div class="feature-card">
                <h3>🎫 Intelligent Ticket Triage</h3>
                <p>
                    Automatically classify incoming support tickets with AI-powered
                    analysis. Receive structured classification, RAG-enhanced context
                    from the knowledge base, team routing recommendations, and a
                    professional draft first-response.
                </p>
                <div>
                    <span class="badge">RAG + FAISS</span>
                    <span class="badge">P1–P4 Classification</span>
                    <span class="badge">Team Routing</span>
                    <span class="badge">Draft Response</span>
                    <span class="badge">temperature=0</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button(
            "🎫 Open Ticket Triage →",
            use_container_width=True,
            type="primary",
        ):
            st.switch_page("pages/1_Ticket_Triage.py")

    with col_right:
        st.markdown(
            """
            <div class="feature-card">
                <h3>📊 TAM Account Health</h3>
                <p>
                    Generate comprehensive account health reports for Technical
                    Account Managers. Powered by prompt chaining across three
                    sequential LLM calls: executive summary, risk identification
                    with verbatim quotes, and prioritised talking points.
                </p>
                <div>
                    <span class="badge">Prompt Chaining</span>
                    <span class="badge">Verbatim Quotes</span>
                    <span class="badge">Churn Detection</span>
                    <span class="badge">Escalation Signals</span>
                    <span class="badge">90-Day Analysis</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button(
            "📊 Open TAM Summary →",
            use_container_width=True,
            type="primary",
        ):
            st.switch_page("pages/2_TAM_Summary.py")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Architecture Info ─────────────────────────────────────
    st.markdown(
        '<div class="section-header">🏗️ Architecture</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            **🔍 RAG Pipeline**
            - SentenceTransformers embeddings
            - FAISS vector index (local)
            - Top-K document retrieval
            - Context injection into prompts
            """
        )

    with col2:
        st.markdown(
            """
            **🤖 LLM Integration**
            - OpenAI GPT-4o
            - temperature = 0 (deterministic)
            - Structured JSON responses
            - Prompt versioning
            """
        )

    with col3:
        st.markdown(
            """
            **🛡️ Production Features**
            - Pydantic validation
            - FastAPI REST endpoints
            - Evaluation harness
            - Rule + LLM-as-Judge eval
            """
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Quick Links ───────────────────────────────────────────
    st.markdown(
        '<div class="section-header">🔗 Quick Links</div>',
        unsafe_allow_html=True,
    )

    try:
        settings = get_settings()
        api_url  = f"http://{settings.api_host}:{settings.api_port}"

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(
                f"[📖 API Docs]({api_url}/docs)",
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                f"[❤️ Health Check]({api_url}/api/v1/health)",
                unsafe_allow_html=True,
            )
        with col3:
            st.markdown(
                f"[🎫 Triage API]({api_url}/api/v1/triage/example)",
                unsafe_allow_html=True,
            )
        with col4:
            st.markdown(
                f"[📊 Accounts API]({api_url}/api/v1/account-health/accounts)",
                unsafe_allow_html=True,
            )

    except Exception:
        st.info("Start the FastAPI server to enable API links.")

    # ── Info Box ──────────────────────────────────────────────
    st.markdown(
        """
        <div class="info-box">
            <p>
                ℹ️ <strong>Data Source:</strong> All data is sourced exclusively
                from the provided repository (tickets.json, accounts.json,
                knowledge-base/). No external APIs, web scraping, or fake data
                is used anywhere in this system.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Main
# ============================================================

def main() -> None:
    """Main entry point for the Streamlit home page."""
    inject_custom_css()
    render_sidebar()
    render_home()


if __name__ == "__main__":
    main()
