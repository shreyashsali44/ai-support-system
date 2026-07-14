# ============================================================
# streamlit_app/pages/2_TAM_Summary.py
# ============================================================
# Streamlit page for Task 2 — TAM Account Health Summary.
#
# Features:
#   - Account selector (dropdown from loaded accounts)
#   - Analysis window slider (1-365 days)
#   - Account metadata overview panel
#   - Executive summary display
#   - Open risks with verbatim quotes
#   - Escalation signals with recommended actions
#   - Churn risk indicator
#   - Prioritised TAM talking points
#   - Full JSON export
# ============================================================

import json
import sys
import time
import traceback
from pathlib import Path

import streamlit as st

# ── Page config MUST be first ────────────────────────────────
st.set_page_config(
    page_title="TAM Summary — AI Support System",
    page_icon="📊",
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
    from src.models.account_models import AccountHealthResponse, RiskLevel
    st.success("✅ All imports loaded successfully")
except Exception as e:
    st.error("❌ IMPORT FAILED")
    st.code(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}", language="python")
    st.stop()


# ============================================================
# CSS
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

        /* Account card */
        .account-card {
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 1.2rem;
        }
        .account-card h3 { color: #38bdf8; margin-bottom: 0.3rem; }
        .account-card .meta { color: #64748b; font-size: 0.85rem; }

        /* Health badges */
        .health-healthy  { background:#052e16; color:#4ade80; border:1px solid #166534; }
        .health-at_risk  { background:#1c1917; color:#fbbf24; border:1px solid #92400e; }
        .health-critical { background:#1f0a0a; color:#f87171; border:1px solid #991b1b; }
        .health-churned  { background:#1f0a0a; color:#ef4444; border:1px solid #7f1d1d; }
        .health-new      { background:#0c1a2e; color:#60a5fa; border:1px solid #1d4ed8; }
        .health-badge {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 20px;
            font-size: 0.82rem;
            font-weight: 600;
        }

        /* Churn risk */
        .churn-low      { background:#052e16; color:#4ade80; border:1px solid #166534; }
        .churn-medium   { background:#1c1917; color:#fbbf24; border:1px solid #92400e; }
        .churn-high     { background:#431407; color:#fb923c; border:1px solid #9a3412; }
        .churn-very_high{ background:#1f0a0a; color:#f87171; border:1px solid #991b1b; }
        .churn-badge {
            display: inline-block;
            padding: 0.3rem 0.9rem;
            border-radius: 20px;
            font-weight: 700;
            font-size: 1.1rem;
        }

        /* Risk cards */
        .risk-card {
            border-radius: 10px;
            padding: 1rem;
            margin: 0.5rem 0;
        }
        .risk-low      { background:#052e16; border:1px solid #166534; }
        .risk-medium   { background:#1c1917; border:1px solid #92400e; }
        .risk-high     { background:#431407; border:1px solid #9a3412; }
        .risk-critical { background:#1f0a0a; border:1px solid #991b1b; }
        .risk-card h4  { color: #f1f5f9; margin-bottom: 0.4rem; }
        .risk-card .quote {
            font-style: italic;
            color: #94a3b8;
            border-left: 3px solid #475569;
            padding-left: 0.7rem;
            margin: 0.5rem 0;
            font-size: 0.9rem;
        }

        /* Escalation signals */
        .signal-card {
            background: #1f0a0a;
            border: 1px solid #7f1d1d;
            border-radius: 10px;
            padding: 1rem;
            margin: 0.5rem 0;
        }
        .signal-card h4 { color: #fca5a5; margin-bottom: 0.3rem; }
        .signal-card .quote {
            font-style: italic;
            color: #94a3b8;
            border-left: 3px solid #991b1b;
            padding-left: 0.7rem;
            margin: 0.5rem 0;
            font-size: 0.9rem;
        }
        .signal-card .action {
            background: #0c1a2e;
            border: 1px solid #1d4ed8;
            border-radius: 6px;
            padding: 0.5rem 0.75rem;
            color: #93c5fd;
            font-size: 0.88rem;
            margin-top: 0.5rem;
        }

        /* Talking points */
        .tp-card {
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 1rem;
            margin: 0.5rem 0;
        }
        .tp-card .priority {
            background: #0f172a;
            border: 1px solid #1d4ed8;
            color: #38bdf8;
            font-size: 0.75rem;
            font-weight: 700;
            padding: 0.15rem 0.5rem;
            border-radius: 4px;
            display: inline-block;
            margin-bottom: 0.4rem;
        }
        .tp-card h4 { color: #7dd3fc; margin-bottom: 0.3rem; }
        .tp-card .context { color: #94a3b8; font-size: 0.88rem; }

        /* Executive summary */
        .exec-summary {
            background: #0c1a2e;
            border: 1px solid #1d4ed8;
            border-radius: 10px;
            padding: 1.2rem 1.5rem;
            color: #e2e8f0;
            font-size: 1rem;
            line-height: 1.9;
        }

        /* Info box */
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

        st.markdown("# 📊 TAM Summary")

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

            1. Select an account from the dropdown
            2. Choose analysis window (days)
            3. Click **Generate Health Report**
            4. Review summary, risks, signals, and talking points


            #### Prompt Chain

            **Chain 1** → Executive Summary  

            **Chain 2** → Risks + Escalations  

            **Chain 3** → Talking Points


            #### Evidence Policy

            All risks and escalation signals are supported by
            **verbatim quotes** from the ticket body text.
            """
        )

# ============================================================
# Account Selector
# ============================================================

def render_account_selector() -> tuple[str | None, int]:
    """
    Render the account selection form.

    Returns:
        Tuple of (account_id or None, analysis_window_days).
    """
    st.markdown("## 📊 TAM Account Health Summary")
    st.markdown(
        """
        <div class="info-box">
            <p>
                Generate a comprehensive account health report using prompt chaining.
                All findings are grounded in verbatim quotes from ticket body text.
                Three sequential LLM calls produce: executive summary → risks →
                talking points.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load accounts for dropdown
    try:
        from src.data.account_repository import get_account_repository
        from src.data.ticket_repository import get_ticket_repository

        account_repo = get_account_repository()
        ticket_repo  = get_ticket_repository()
        accounts     = account_repo.get_all()

        if not accounts:
            st.error("No accounts found in accounts.json")
            return None, 90

        # Build dropdown options with metadata
        account_options = {}
        for account in sorted(accounts, key=lambda a: a.company):
            open_count = len(
                ticket_repo.get_open_by_account(account.account_id)
            )
            health_icon = {
                "healthy": "🟢",
                "at_risk": "🟡",
                "critical": "🔴",
                "churned": "⚫",
                "new": "🔵",
            }.get((account.health_status or "").lower(), "⚪")

            label = (
                f"{health_icon} {account.company} "
                f"[{account.account_id}] — "
                f"{account.plan_tier or 'unknown'} plan — "
                f"{open_count} open tickets"
            )
            account_options[label] = account.account_id

    except Exception as e:
        st.error(f"Could not load accounts: {e}")
        return None, 90

    with st.form("account_health_form"):
        st.markdown(
            '<div class="section-header">Account Selection</div>',
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns([3, 1])

        with col1:
            selected_label = st.selectbox(
                "Select Account",
                options=list(account_options.keys()),
                help="Choose an account to analyse.",
            )

        with col2:
            window_days = st.number_input(
                "Analysis Window (days)",
                min_value=1,
                max_value=365,
                value=90,
                step=30,
                help="Number of days of ticket history to include.",
            )

        # Show quick account preview
        if selected_label:
            selected_id = account_options[selected_label]
            account     = account_repo.get_by_id(selected_id)

            if account:
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("ARR", account.arr_formatted)
                with col2:
                    st.metric(
                        "NPS Score",
                        f"{account.nps_score:.0f}"
                        if account.nps_score is not None
                        else "N/A",
                    )
                with col3:
                    renewal = account.days_until_renewal
                    st.metric(
                        "Days to Renewal",
                        f"{renewal}d" if renewal is not None else "N/A",
                        delta=(
                            "⚠️ Soon" if renewal and renewal < 60
                            else None
                        ),
                    )
                with col4:
                    tickets_in_window = len(
                        ticket_repo.get_by_account(
                            selected_id, days=int(window_days)
                        )
                    )
                    st.metric(
                        f"Tickets ({int(window_days)}d)",
                        tickets_in_window,
                    )

        st.markdown("<br>", unsafe_allow_html=True)

        submitted = st.form_submit_button(
            "🚀 Generate Health Report",
            use_container_width=True,
            type="primary",
        )

        if submitted and selected_label:
            return account_options[selected_label], int(window_days)

    return None, 90


# ============================================================
# Run Analysis
# ============================================================

def run_analysis(
    account_id: str,
    window_days: int,
) -> AccountHealthResponse | None:
    """
    Run the account health agent.

    Args:
        account_id : Account ID to analyse.
        window_days: Analysis window in days.

    Returns:
        AccountHealthResponse or None on error.
    """
    try:
        from src.agents.account_health_agent import AccountHealthAgent

        agent    = AccountHealthAgent()
        response = agent.analyse(
            account_id=account_id,
            analysis_window_days=window_days,
        )
        return response

    except Exception as e:
        st.error(f"❌ Analysis failed: {e}")
        return None


# ============================================================
# Result Display
# ============================================================

def render_health_result(response: AccountHealthResponse) -> None:
    """
    Render the account health analysis result.

    Args:
        response: The AccountHealthResponse to display.
    """
    st.markdown("---")
    st.markdown(f"## ✅ Health Report — {response.company}")

    # ── Account Overview ──────────────────────────────────────
    st.markdown(
        '<div class="section-header">🏢 Account Overview</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    health_css = {
        "healthy": "health-healthy",
        "at_risk": "health-at_risk",
        "critical": "health-critical",
        "churned": "health-churned",
        "new": "health-new",
    }.get((response.health_status or "").lower(), "health-new")

    with col1:
        st.markdown("**Health Status**")
        st.markdown(
            f'<span class="health-badge {health_css}">'
            f'{response.health_status or "Unknown"}</span>',
            unsafe_allow_html=True,
        )

    with col2:
        st.metric(
            "ARR",
            f"${response.arr_usd:,.0f}" if response.arr_usd else "N/A",
        )

    with col3:
        st.metric(
            "NPS Score",
            f"{response.nps_score:.0f}" if response.nps_score else "N/A",
        )

    with col4:
        st.metric(
            "Tickets Analysed",
            response.total_tickets_analysed,
            help=f"In last {response.analysis_window_days} days",
        )

    with col5:
        st.metric(
            "P1 Tickets",
            response.p1_ticket_count,
            delta=(
                "⚠️ High" if response.p1_ticket_count > 2 else None
            ),
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Churn Risk + Summary ──────────────────────────────────
    col_left, col_right = st.columns([1, 3])

    with col_left:
        st.markdown(
            '<div class="section-header">⚡ Churn Risk</div>',
            unsafe_allow_html=True,
        )
        churn_css = f"churn-{response.churn_risk.value}"
        st.markdown(
            f'<div style="text-align:center; padding: 1rem;">'
            f'<span class="churn-badge {churn_css}">'
            f'{response.churn_risk.value.replace("_", " ").upper()}'
            f'</span></div>',
            unsafe_allow_html=True,
        )
        with st.expander("Reasoning", expanded=False):
            st.markdown(
                f"_{response.churn_risk_reasoning}_"
            )

    with col_right:
        st.markdown(
            '<div class="section-header">📝 Executive Summary</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="exec-summary">{response.executive_summary}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Open Risks ────────────────────────────────────────────
    st.markdown(
        f'<div class="section-header">'
        f'⚠️ Open Risks ({len(response.open_risks)})</div>',
        unsafe_allow_html=True,
    )

    if response.open_risks:
        for risk in response.open_risks:
            risk_css = f"risk-{risk.risk_level.value}"
            source   = ", ".join(risk.source_ticket_ids) or "N/A"

            st.markdown(
                f"""
                <div class="risk-card {risk_css}">
                    <h4>[{risk.risk_level.value.upper()}] {risk.title}</h4>
                    <p>{risk.description}</p>
                    {
                        f'<div class="quote">"{risk.supporting_quote}"</div>'
                        if risk.supporting_quote else ''
                    }
                    <small style="color:#64748b">
                        Source tickets: {source} &nbsp;|&nbsp;
                        Risk ID: {risk.risk_id}
                    </small>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.success("✅ No open risks identified.")

    # ── Escalation Signals ────────────────────────────────────
    st.markdown(
        f'<div class="section-header">'
        f'🚨 Escalation Signals ({len(response.escalation_signals)})</div>',
        unsafe_allow_html=True,
    )

    if response.escalation_signals:
        for signal in response.escalation_signals:
            st.markdown(
                f"""
                <div class="signal-card">
                    <h4>
                        [{signal.severity.value.upper()}]
                        {signal.signal_type.replace("_", " ").title()}
                        — {signal.detected_in_ticket}
                    </h4>
                    <div class="quote">"{signal.verbatim_quote}"</div>
                    <div class="action">
                        🎯 <strong>Recommended Action:</strong>
                        {signal.recommended_action}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.success("✅ No escalation signals detected.")

    # ── Talking Points ────────────────────────────────────────
    st.markdown(
        f'<div class="section-header">'
        f'💬 TAM Talking Points ({len(response.talking_points)})</div>',
        unsafe_allow_html=True,
    )

    if response.talking_points:
        for tp in response.talking_points:
            with st.expander(
                f"[Priority {tp.priority}] {tp.topic}",
                expanded=tp.priority == 1,
            ):
                st.markdown(f"**Context:** {tp.context}")
                if tp.suggested_talking_points:
                    st.markdown("**Suggested Points:**")
                    for point in tp.suggested_talking_points:
                        st.markdown(f"• {point}")
    else:
        st.info("No talking points generated.")

    # ── Metadata ──────────────────────────────────────────────
    with st.expander("⚙️ Response Metadata", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"**Account ID:** {response.account_id}")
            st.markdown(f"**TAM:** {response.tam or 'Unassigned'}")
            st.markdown(f"**Plan:** {response.plan_tier or 'Unknown'}")
        with col2:
            st.markdown(f"**Model:** {response.model_used}")
            st.markdown(f"**Prompt v:** {response.prompt_version}")
            st.markdown(f"**Window:** {response.analysis_window_days} days")
        with col3:
            st.markdown(
                f"**Generated:** "
                f"{response.generated_at.strftime('%Y-%m-%d %H:%M:%S')} UTC"
            )
            st.markdown(
                f"**Open Tickets:** {response.open_ticket_count}"
            )
            renewal = response.days_until_renewal
            st.markdown(
                f"**Days to Renewal:** "
                f"{renewal if renewal is not None else 'N/A'}"
            )

    # ── JSON Export ───────────────────────────────────────────
    with st.expander("📦 Full JSON Response", expanded=False):
        json_str = response.model_dump_json(indent=2)
        st.code(json_str, language="json")
        st.download_button(
            label="⬇️ Download JSON",
            data=json_str,
            file_name=f"health_{response.account_id}.json",
            mime="application/json",
        )


# ============================================================
# Main Page
# ============================================================

def main() -> None:
    inject_css()
    render_sidebar()

    settings = get_settings()

    if (
        not settings.openai_api_key
        or settings.openai_api_key.startswith("sk-your")
    ):
        st.warning(
            "⚠️ **OpenAI API key not configured.**  \n"
            "Set `OPENAI_API_KEY` in your `.env` file and restart Streamlit."
        )

    account_id, window_days = render_account_selector()

    if account_id:
        with st.spinner(
            "🤖 Running account health analysis… "
            "(Chain 1: Summary → Chain 2: Risks → Chain 3: Talking Points)"
        ):
            start    = time.time()
            response = run_analysis(account_id, window_days)
            elapsed  = time.time() - start

        if response:
            st.success(
                f"✅ Analysis complete in {elapsed:.1f}s — "
                f"{response.summary_line()}"
            )
            render_health_result(response)

main()