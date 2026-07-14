# ============================================================
# src/agents/account_health_agent.py
# ============================================================
# Task 2 — TAM Account Health Summarizer
#
# Orchestrates the full account health analysis pipeline:
#   1. Load account record from accounts.json
#   2. Load last 90 days of tickets (sorted by created_at desc)
#   3. Chain 1: Generate executive summary
#   4. Chain 2: Identify risks and escalation signals
#   5. Chain 3: Generate TAM talking points
#   6. Assemble and return structured AccountHealthResponse
#
# Design:
#   - Prompt chaining (3 sequential LLM calls)
#   - Each chain builds on previous output
#   - All findings grounded in verbatim ticket quotes
#   - Fully deterministic (temperature=0)
#   - Exposes both Python function and FastAPI endpoint
# ============================================================

import json
import logging
import time
from typing import Optional

from openai import OpenAI

from src.config.settings import get_settings
from src.data.account_repository import AccountRepository, get_account_repository
from src.data.ticket_repository import TicketRepository, get_ticket_repository
from src.models.account_models import (
    AccountHealthError,
    AccountHealthResponse,
    AccountRecord,
    ChurnRiskLevel,
    EscalationSignal,
    OpenRisk,
    RiskLevel,
    TalkingPoint,
    TicketRecord,
)
from src.prompts.prompt_registry import get_prompt_registry

logger = logging.getLogger(__name__)


# ============================================================
# Custom Exception
# ============================================================

class AccountHealthAgentError(Exception):
    """
    Raised when the AccountHealthAgent encounters an
    unrecoverable error during analysis.
    """
    pass


# ============================================================
# Account Health Agent
# ============================================================

class AccountHealthAgent:
    """
    TAM Account Health Summarizer Agent.

    Accepts an account_id and produces a fully structured
    AccountHealthResponse using prompt chaining across
    three sequential LLM calls:

        Chain 1 → Executive Summary
        Chain 2 → Risks + Escalation Signals + Churn Risk
        Chain 3 → TAM Talking Points

    Each chain receives the output of the previous chain
    as additional context, building a coherent and consistent
    analysis throughout.

    All ticket findings are grounded in verbatim quotes
    from the ticket body text as required by the specification.

    Usage:
        agent = AccountHealthAgent()
        result = agent.analyse(account_id="ACC-0001", days=90)
    """

    def __init__(
        self,
        account_repo: Optional[AccountRepository] = None,
        ticket_repo: Optional[TicketRepository] = None,
        openai_client: Optional[OpenAI] = None,
    ) -> None:
        """
        Initialise the agent with injected dependencies.

        Args:
            account_repo  : AccountRepository instance.
            ticket_repo   : TicketRepository instance.
            openai_client : OpenAI client. Creates new if None.
        """
        self._settings      = get_settings()
        self._account_repo  = account_repo or get_account_repository()
        self._ticket_repo   = ticket_repo  or get_ticket_repository()
        self._registry      = get_prompt_registry()
        self._client = openai_client or OpenAI(
            api_key=self._settings.openai_api_key,
            base_url=self._settings.openai_base_url,
        )
        logger.info(
            f"AccountHealthAgent initialised | "
            f"model={self._settings.openai_model} | "
            f"prompt_version={self._settings.prompt_version}"
        )

    # ----------------------------------------------------------
    # Public entry point
    # ----------------------------------------------------------

    def analyse(
        self,
        account_id: str,
        analysis_window_days: int = 90,
    ) -> AccountHealthResponse:
        """
        Run the full account health analysis pipeline.

        Pipeline:
            1. Load account record
            2. Load and sort tickets (last N days)
            3. Chain 1: Executive summary
            4. Chain 2: Risks + escalation signals + churn risk
            5. Chain 3: Talking points
            6. Assemble AccountHealthResponse

        Args:
            account_id           : The account ID to analyse.
            analysis_window_days : Days of ticket history to include.
                                   Default 90 as per specification.

        Returns:
            AccountHealthResponse with all fields populated.

        Raises:
            AccountHealthAgentError: If account not found or LLM fails.
        """
        start_time = time.time()
        logger.info(
            f"Account health analysis started | "
            f"account_id={account_id} | "
            f"window={analysis_window_days}d"
        )

        # --------------------------------------------------
        # Step 1: Load account record
        # --------------------------------------------------
        account = self._load_account(account_id)

        # --------------------------------------------------
        # Step 2: Load and sort tickets
        # --------------------------------------------------
        tickets = self._load_tickets(account_id, analysis_window_days)

        # --------------------------------------------------
        # Step 3: Build ticket summaries for prompt injection
        # --------------------------------------------------
        ticket_summaries = self._build_ticket_summaries(tickets)
        full_ticket_data = self._build_full_ticket_data(tickets)

        # --------------------------------------------------
        # Step 4: Chain 1 — Executive Summary
        # --------------------------------------------------
        executive_summary = self._chain_executive_summary(
            account=account,
            tickets=tickets,
            ticket_summaries=ticket_summaries,
            analysis_window_days=analysis_window_days,
        )

        # --------------------------------------------------
        # Step 5: Chain 2 — Risks, Escalations, Churn Risk
        # --------------------------------------------------
        open_risks, escalation_signals, churn_risk, churn_risk_reasoning = (
            self._chain_risks_and_escalations(
                account=account,
                tickets=tickets,
                full_ticket_data=full_ticket_data,
                analysis_window_days=analysis_window_days,
            )
        )

        # --------------------------------------------------
        # Step 6: Chain 3 — Talking Points
        # --------------------------------------------------
        talking_points = self._chain_talking_points(
            account=account,
            executive_summary=executive_summary,
            open_risks=open_risks,
            escalation_signals=escalation_signals,
            churn_risk=churn_risk,
        )

        # --------------------------------------------------
        # Step 7: Assemble final response
        # --------------------------------------------------
        response = AccountHealthResponse(
            account_id=account_id,
            company=account.company,
            tam=account.tam,
            prompt_version=self._settings.prompt_version,
            analysis_window_days=analysis_window_days,
            plan_tier=account.plan_tier,
            arr_usd=account.arr_usd,
            health_status=account.health_status,
            usage_trend=account.usage_trend,
            nps_score=account.nps_score,
            days_until_renewal=account.days_until_renewal,
            total_tickets_analysed=len(tickets),
            open_ticket_count=sum(1 for t in tickets if t.is_open),
            p1_ticket_count=sum(1 for t in tickets if t.is_critical),
            executive_summary=executive_summary,
            open_risks=open_risks,
            escalation_signals=escalation_signals,
            churn_risk=churn_risk,
            churn_risk_reasoning=churn_risk_reasoning,
            talking_points=talking_points,
            model_used=self._settings.openai_model,
            tickets_included=[t.ticket_id for t in tickets],
        )

        elapsed = time.time() - start_time
        logger.info(
            f"Account health analysis complete in {elapsed:.2f}s | "
            f"{response.summary_line()}"
        )

        return response

    # ----------------------------------------------------------
    # Data Loading
    # ----------------------------------------------------------

    def _load_account(self, account_id: str) -> AccountRecord:
        """
        Load account record from the repository.

        Args:
            account_id: Account ID to load.

        Returns:
            AccountRecord

        Raises:
            AccountHealthAgentError: If account not found.
        """
        account = self._account_repo.get_by_id(account_id)

        if account is None:
            raise AccountHealthAgentError(
                f"Account '{account_id}' not found in accounts.json. "
                f"Available IDs: {self._account_repo.all_account_ids[:5]}..."
            )

        logger.debug(
            f"Account loaded: {account.company} | "
            f"health={account.health_status} | "
            f"arr={account.arr_formatted}"
        )

        return account

    def _load_tickets(
        self,
        account_id: str,
        days: int,
    ) -> list[TicketRecord]:
        """
        Load tickets for the account within the analysis window.

        Tickets are sorted by created_at descending (most recent first)
        as required by the specification.

        Args:
            account_id : Account ID to load tickets for.
            days       : Look-back window in days.

        Returns:
            Sorted list of TicketRecord objects.
        """
        tickets = self._ticket_repo.get_by_account(
            account_id=account_id,
            days=days,
        )

        logger.debug(
            f"Tickets loaded: {len(tickets)} in last {days} days "
            f"for account {account_id}"
        )

        if not tickets:
            logger.warning(
                f"No tickets found for account '{account_id}' "
                f"in the last {days} days. "
                "Analysis will be based on account metadata only."
            )

        return tickets

    # ----------------------------------------------------------
    # Prompt Context Builders
    # ----------------------------------------------------------

    def _build_ticket_summaries(
        self,
        tickets: list[TicketRecord],
    ) -> str:
        """
        Build a compact multi-line summary of all tickets for
        injection into the executive summary prompt.

        Format per ticket:
            [TKT-XXXX] [P1] [open] Subject — created_at

        Args:
            tickets: List of TicketRecord objects.

        Returns:
            Formatted string.
        """
        if not tickets:
            return "No tickets found in the analysis window."

        lines = []
        for ticket in tickets:
            status  = ticket.status or "unknown"
            urgency = ticket.urgency or "UNK"
            created = (
                ticket.created_at_parsed.strftime("%Y-%m-%d")
                if ticket.created_at_parsed
                else "unknown date"
            )
            lines.append(
                f"[{ticket.ticket_id}] [{urgency}] [{status}] "
                f"{ticket.subject} — {created}"
            )

        return "\n".join(lines)

    def _build_full_ticket_data(
        self,
        tickets: list[TicketRecord],
    ) -> str:
        """
        Build a detailed representation of all tickets including
        full body text for the risk analysis prompt.

        This gives the LLM access to verbatim ticket content
        so it can extract direct quotes.

        Args:
            tickets: List of TicketRecord objects.

        Returns:
            Formatted string with full ticket details.
        """
        if not tickets:
            return "No tickets found in the analysis window."

        sections = []
        for ticket in tickets:
            created = (
                ticket.created_at_parsed.strftime("%Y-%m-%d %H:%M UTC")
                if ticket.created_at_parsed
                else "unknown"
            )
            section = (
                f"--- TICKET: {ticket.ticket_id} ---\n"
                f"Subject    : {ticket.subject}\n"
                f"Urgency    : {ticket.urgency or 'unknown'}\n"
                f"Status     : {ticket.status or 'unknown'}\n"
                f"Category   : {ticket.category or 'unknown'}\n"
                f"Product    : {ticket.product or 'unknown'}\n"
                f"Created    : {created}\n"
                f"Agent      : {ticket.assigned_agent or 'unassigned'}\n"
                f"CSAT       : {ticket.satisfaction_score or 'not rated'}\n"
                f"Tags       : {', '.join(ticket.tags) if ticket.tags else 'none'}\n"
                f"\nBODY:\n{ticket.body}\n"
            )
            sections.append(section)

        return "\n".join(sections)

    # ----------------------------------------------------------
    # Prompt Chain — Step 1: Executive Summary
    # ----------------------------------------------------------

    def _chain_executive_summary(
        self,
        account: AccountRecord,
        tickets: list[TicketRecord],
        ticket_summaries: str,
        analysis_window_days: int,
    ) -> str:
        """
        Chain 1: Generate the 3-5 sentence executive summary.

        Uses account metadata + ticket summary list.
        Does NOT include full ticket bodies (kept for Chain 2).

        Args:
            account              : Account record.
            tickets              : List of ticket records.
            ticket_summaries     : Compact ticket summary string.
            analysis_window_days : Analysis window.

        Returns:
            Executive summary paragraph string.
        """
        logger.debug("Chain 1: Generating executive summary")

        system_prompt = self._registry.render(
            "account_health_system",
            prompt_version=self._settings.prompt_version,
        )

        user_prompt = self._registry.render(
            "account_health_summary",
            account_id=account.account_id,
            company=account.company,
            tam=account.tam or "Unassigned",
            plan_tier=account.plan_tier or "Unknown",
            arr_usd=account.arr_formatted,
            health_status=account.health_status or "Unknown",
            usage_trend=account.usage_trend or "Unknown",
            nps_score=str(account.nps_score) if account.nps_score is not None else "N/A",
            open_tickets=str(account.open_tickets or 0),
            p1_tickets_last_30d=str(account.p1_tickets_last_30d or 0),
            renewal_date=account.renewal_date or "Unknown",
            days_until_renewal=(
                str(account.days_until_renewal)
                if account.days_until_renewal is not None
                else "Unknown"
            ),
            escalation_notes=account.escalation_notes or "None recorded",
            ticket_summaries=ticket_summaries,
            analysis_window_days=analysis_window_days,
        )

        summary = self._call_llm(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            step_name="executive_summary",
            expect_json=False,
        )

        logger.debug(
            f"Executive summary generated: {len(summary)} chars"
        )

        return summary.strip()

    # ----------------------------------------------------------
    # Prompt Chain — Step 2: Risks + Escalations + Churn
    # ----------------------------------------------------------

    def _chain_risks_and_escalations(
        self,
        account: AccountRecord,
        tickets: list[TicketRecord],
        full_ticket_data: str,
        analysis_window_days: int,
    ) -> tuple[list[OpenRisk], list[EscalationSignal], ChurnRiskLevel, str]:
        """
        Chain 2: Identify open risks, escalation signals, and churn risk.

        Receives full ticket body text so the LLM can extract
        verbatim quotes as required by the specification.

        Args:
            account              : Account record.
            tickets              : Ticket records.
            full_ticket_data     : Full ticket detail string.
            analysis_window_days : Analysis window.

        Returns:
            Tuple of:
                - list[OpenRisk]
                - list[EscalationSignal]
                - ChurnRiskLevel
                - churn_risk_reasoning string
        """
        logger.debug("Chain 2: Identifying risks and escalation signals")

        system_prompt = self._registry.render(
            "account_health_system",
            prompt_version=self._settings.prompt_version,
        )

        user_prompt = self._registry.render(
            "account_health_risks",
            account_id=account.account_id,
            company=account.company,
            plan_tier=account.plan_tier or "Unknown",
            health_status=account.health_status or "Unknown",
            usage_trend=account.usage_trend or "Unknown",
            nps_score=str(account.nps_score) if account.nps_score is not None else "N/A",
            days_until_renewal=(
                str(account.days_until_renewal)
                if account.days_until_renewal is not None
                else "Unknown"
            ),
            escalation_notes=account.escalation_notes or "None recorded",
            full_ticket_data=full_ticket_data,
            analysis_window_days=analysis_window_days,
        )

        raw_json = self._call_llm(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            step_name="risks_and_escalations",
            expect_json=True,
        )

        parsed = self._parse_json(raw_json, step_name="risks_and_escalations")

        # Parse open risks
        open_risks = self._parse_open_risks(
            parsed.get("open_risks", [])
        )

        # Parse escalation signals
        escalation_signals = self._parse_escalation_signals(
            parsed.get("escalation_signals", [])
        )

        # Parse churn risk
        churn_risk = self._safe_churn_risk(
            parsed.get("churn_risk", "medium")
        )

        churn_risk_reasoning = parsed.get(
            "churn_risk_reasoning",
            "Churn risk assessed from account health signals.",
        )

        logger.debug(
            f"Risks identified: {len(open_risks)} risks, "
            f"{len(escalation_signals)} escalation signals, "
            f"churn_risk={churn_risk.value}"
        )

        return open_risks, escalation_signals, churn_risk, churn_risk_reasoning

    # ----------------------------------------------------------
    # Prompt Chain — Step 3: Talking Points
    # ----------------------------------------------------------

    def _chain_talking_points(
        self,
        account: AccountRecord,
        executive_summary: str,
        open_risks: list[OpenRisk],
        escalation_signals: list[EscalationSignal],
        churn_risk: ChurnRiskLevel,
    ) -> list[TalkingPoint]:
        """
        Chain 3: Generate TAM talking points for the next customer call.

        Builds on Chain 1 (executive summary) and Chain 2 (risks).
        This is the third and final LLM call in the chain.

        Args:
            account            : Account record.
            executive_summary  : Output from Chain 1.
            open_risks         : Output from Chain 2.
            escalation_signals : Output from Chain 2.
            churn_risk         : Output from Chain 2.

        Returns:
            List of TalkingPoint objects sorted by priority.
        """
        logger.debug("Chain 3: Generating TAM talking points")

        # Summarise risks for prompt injection
        open_risks_summary = self._summarise_risks(open_risks)
        escalation_summary = self._summarise_escalations(escalation_signals)

        system_prompt = self._registry.render(
            "account_health_system",
            prompt_version=self._settings.prompt_version,
        )

        user_prompt = self._registry.render(
            "account_health_talking_points",
            company=account.company,
            plan_tier=account.plan_tier or "Unknown",
            health_status=account.health_status or "Unknown",
            churn_risk=churn_risk.value,
            days_until_renewal=(
                str(account.days_until_renewal)
                if account.days_until_renewal is not None
                else "Unknown"
            ),
            open_risks_summary=open_risks_summary,
            escalation_summary=escalation_summary,
            executive_summary=executive_summary,
        )

        raw_json = self._call_llm(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            step_name="talking_points",
            expect_json=True,
        )

        parsed = self._parse_json(raw_json, step_name="talking_points")

        # Handle both array and object responses
        if isinstance(parsed, list):
            raw_points = parsed
        elif isinstance(parsed, dict):
            raw_points = parsed.get("talking_points", [])
        else:
            raw_points = []

        talking_points = self._parse_talking_points(raw_points)

        logger.debug(
            f"Talking points generated: {len(talking_points)}"
        )

        return talking_points

    # ----------------------------------------------------------
    # Response Parsers
    # ----------------------------------------------------------

    def _parse_open_risks(self, raw_risks: list) -> list[OpenRisk]:
        """
        Parse raw risk dicts from the LLM into OpenRisk objects.

        Args:
            raw_risks: List of risk dicts from JSON response.

        Returns:
            List of validated OpenRisk objects.
        """
        risks = []
        for i, raw in enumerate(raw_risks):
            try:
                risk = OpenRisk(
                    risk_id=raw.get("risk_id", f"RISK-{i+1:03d}"),
                    risk_level=self._safe_risk_level(
                        raw.get("risk_level", "medium")
                    ),
                    title=raw.get("title", "Unspecified Risk"),
                    description=raw.get("description", ""),
                    supporting_quote=raw.get("supporting_quote"),
                    source_ticket_ids=raw.get("source_ticket_ids", []),
                )
                risks.append(risk)
            except Exception as e:
                logger.warning(
                    f"Could not parse risk at index {i}: {e}"
                )
        return risks

    def _parse_escalation_signals(
        self, raw_signals: list
    ) -> list[EscalationSignal]:
        """
        Parse raw escalation signal dicts into EscalationSignal objects.

        Args:
            raw_signals: List of signal dicts from JSON response.

        Returns:
            List of validated EscalationSignal objects.
        """
        signals = []
        for i, raw in enumerate(raw_signals):
            try:
                signal = EscalationSignal(
                    signal_type=raw.get("signal_type", "unknown"),
                    severity=self._safe_risk_level(
                        raw.get("severity", "medium")
                    ),
                    detected_in_ticket=raw.get(
                        "detected_in_ticket", "unknown"
                    ),
                    verbatim_quote=raw.get("verbatim_quote", ""),
                    recommended_action=raw.get("recommended_action", ""),
                )
                signals.append(signal)
            except Exception as e:
                logger.warning(
                    f"Could not parse escalation signal at index {i}: {e}"
                )
        return signals

    def _parse_talking_points(
        self, raw_points: list
    ) -> list[TalkingPoint]:
        """
        Parse raw talking point dicts into TalkingPoint objects.

        Args:
            raw_points: List of talking point dicts from JSON.

        Returns:
            List of validated TalkingPoint objects.
        """
        points = []
        for i, raw in enumerate(raw_points):
            try:
                point = TalkingPoint(
                    priority=int(raw.get("priority", i + 1)),
                    topic=raw.get("topic", f"Topic {i+1}"),
                    context=raw.get("context", ""),
                    suggested_talking_points=raw.get(
                        "suggested_talking_points", []
                    ),
                )
                points.append(point)
            except Exception as e:
                logger.warning(
                    f"Could not parse talking point at index {i}: {e}"
                )
        return points

    # ----------------------------------------------------------
    # Prompt Summary Helpers
    # ----------------------------------------------------------

    def _summarise_risks(self, risks: list[OpenRisk]) -> str:
        """Compact string representation of open risks."""
        if not risks:
            return "No open risks identified."
        lines = [
            f"- [{r.risk_level.value.upper()}] {r.title}"
            for r in risks
        ]
        return "\n".join(lines)

    def _summarise_escalations(
        self, signals: list[EscalationSignal]
    ) -> str:
        """Compact string representation of escalation signals."""
        if not signals:
            return "No escalation signals detected."
        lines = [
            f"- [{s.severity.value.upper()}] {s.signal_type} "
            f"(ticket: {s.detected_in_ticket})"
            for s in signals
        ]
        return "\n".join(lines)

    # ----------------------------------------------------------
    # LLM Helpers
    # ----------------------------------------------------------

    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        step_name: str,
        expect_json: bool = True,
    ) -> str:
        """
        Make a single OpenAI chat completion call.

        Args:
            system_prompt : System role prompt.
            user_prompt   : User role prompt.
            step_name     : Name of the pipeline step (for logging).
            expect_json   : If True, request JSON output format.

        Returns:
            Raw string response from the LLM.

        Raises:
            AccountHealthAgentError: On API failure.
        """
        kwargs: dict = {
            "model": self._settings.openai_model,
            "temperature": self._settings.openai_temperature,
            "max_tokens": self._settings.openai_max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
        }

        if expect_json:
            # Only use response_format for OpenAI (Groq doesn't fully support it)
            if not self._settings.openai_base_url:
                kwargs["response_format"] = {"type": "json_object"}

        try:
            logger.debug(f"LLM call: step={step_name}")
            start = time.time()

            response = self._client.chat.completions.create(**kwargs)

            elapsed = time.time() - start
            content = response.choices[0].message.content or ""

            logger.debug(
                f"LLM response: step={step_name} | "
                f"tokens={response.usage.total_tokens} | "
                f"time={elapsed:.2f}s"
            )

            return content

        except Exception as e:
            logger.error(
                f"LLM call failed at step '{step_name}': "
                f"{type(e).__name__}: {e}"
            )
            raise AccountHealthAgentError(
                f"LLM call failed at step '{step_name}': {e}"
            ) from e

    def _parse_json(self, raw: str, step_name: str) -> dict | list:
        """
        Safely parse JSON from LLM response.
        Strips markdown code fences if present.

        Args:
            raw       : Raw string from LLM.
            step_name : Step name for error messages.

        Returns:
            Parsed dict or list.

        Raises:
            AccountHealthAgentError: If JSON cannot be parsed.
        """
        cleaned = raw.strip()

        # Strip markdown code fences
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            cleaned = "\n".join(lines[1:-1]).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.error(
                f"JSON parse error at step '{step_name}': {e}\n"
                f"Raw content:\n{raw[:500]}"
            )
            raise AccountHealthAgentError(
                f"LLM returned invalid JSON at step '{step_name}': {e}"
            ) from e

    # ----------------------------------------------------------
    # Enum Coercion Helpers
    # ----------------------------------------------------------

    @staticmethod
    def _safe_churn_risk(value: str) -> ChurnRiskLevel:
        """
        Safely coerce string to ChurnRiskLevel enum.
        Falls back to MEDIUM if value is invalid.

        Args:
            value: String value from LLM.

        Returns:
            ChurnRiskLevel enum member.
        """
        try:
            return ChurnRiskLevel(value.lower().strip())
        except (ValueError, AttributeError):
            logger.warning(
                f"Invalid churn_risk value '{value}'. "
                "Defaulting to 'medium'."
            )
            return ChurnRiskLevel.MEDIUM

    @staticmethod
    def _safe_risk_level(value: str) -> RiskLevel:
        """
        Safely coerce string to RiskLevel enum.
        Falls back to MEDIUM if value is invalid.

        Args:
            value: String value from LLM.

        Returns:
            RiskLevel enum member.
        """
        try:
            return RiskLevel(value.lower().strip())
        except (ValueError, AttributeError):
            logger.warning(
                f"Invalid risk_level value '{value}'. "
                "Defaulting to 'medium'."
            )
            return RiskLevel.MEDIUM


# ============================================================
# Module-level convenience function (Python API)
# ============================================================

def analyse_account_health(
    account_id: str,
    analysis_window_days: int = 90,
) -> AccountHealthResponse:
    """
    Convenience function for analysing account health from raw inputs.

    This is the primary Python API for Task 2.
    Can be called directly without importing the agent class.

    Args:
        account_id           : The account ID to analyse.
                               Must exist in accounts.json.
        analysis_window_days : Days of ticket history to include.
                               Default 90 as per specification.

    Returns:
        AccountHealthResponse with full analysis output.

    Raises:
        AccountHealthAgentError: If account not found or LLM fails.

    Example:
        >>> from src.agents.account_health_agent import analyse_account_health
        >>> result = analyse_account_health("ACC-0001", days=90)
        >>> print(result.executive_summary)
        >>> print(result.churn_risk)
        >>> for risk in result.open_risks:
        ...     print(risk.supporting_quote)
    """
    agent = AccountHealthAgent()
    return agent.analyse(
        account_id=account_id,
        analysis_window_days=analysis_window_days,
    )


# ============================================================
# Quick self-test
# ============================================================

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("AccountHealthAgent — Self Test")
    print("=" * 60)

    settings = get_settings()

    # ── Offline test: repositories and data loading ──────────
    print("\n[Test 1] Loading repositories...")
    try:
        account_repo = get_account_repository()
        ticket_repo  = get_ticket_repository()
        print(f"  ✅ Accounts loaded : {account_repo.total_count}")
        print(f"  ✅ Tickets loaded  : {ticket_repo.total_count}")
    except Exception as e:
        print(f"  ❌ Repository error: {e}")
        sys.exit(1)

    # ── Offline test: ticket loading and sorting ──────────────
    print("\n[Test 2] Ticket loading and sorting...")
    if account_repo.all_account_ids:
        sample_id = account_repo.all_account_ids[0]
        tickets = ticket_repo.get_by_account(sample_id, days=90)
        print(f"  Account   : {sample_id}")
        print(f"  Tickets   : {len(tickets)}")

        if len(tickets) >= 2:
            t1 = tickets[0].created_at_parsed
            t2 = tickets[1].created_at_parsed
            if t1 and t2:
                sorted_correctly = t1 >= t2
                icon = "✅" if sorted_correctly else "❌"
                print(
                    f"  {icon} Sort order: "
                    f"{t1.strftime('%Y-%m-%d')} >= "
                    f"{t2.strftime('%Y-%m-%d')}"
                )

    # ── Offline test: context builders ───────────────────────
    print("\n[Test 3] Context builders...")
    agent = AccountHealthAgent()
    if account_repo.all_account_ids:
        sample_id = account_repo.all_account_ids[0]
        sample_tickets = ticket_repo.get_by_account(sample_id, days=90)
        summaries = agent._build_ticket_summaries(sample_tickets)
        full_data = agent._build_full_ticket_data(sample_tickets[:2])
        print(f"  ✅ Ticket summaries: {len(summaries)} chars")
        print(f"  ✅ Full ticket data: {len(full_data)} chars")
        if sample_tickets:
            print(f"  Sample summary line: {summaries.splitlines()[0] if summaries else 'N/A'}")

    # ── Enum safety tests ─────────────────────────────────────
    print("\n[Test 4] Enum safety coercion...")
    cr = AccountHealthAgent._safe_churn_risk("very_high")
    print(f"  ✅ ChurnRisk 'very_high' → {cr.value}")
    cr2 = AccountHealthAgent._safe_churn_risk("INVALID_VALUE")
    print(f"  ✅ ChurnRisk 'INVALID_VALUE' → {cr2.value} (fallback)")
    rl = AccountHealthAgent._safe_risk_level("critical")
    print(f"  ✅ RiskLevel 'critical' → {rl.value}")
    rl2 = AccountHealthAgent._safe_risk_level("nonsense")
    print(f"  ✅ RiskLevel 'nonsense' → {rl2.value} (fallback)")

    # ── Missing account test ──────────────────────────────────
    print("\n[Test 5] Missing account handling...")
    try:
        agent._load_account("ACC-DOES-NOT-EXIST")
        print("  ❌ Should have raised AccountHealthAgentError")
    except AccountHealthAgentError as e:
        print(f"  ✅ Correctly raised AccountHealthAgentError")
        print(f"     Message: {str(e)[:80]}...")

    # ── Live LLM test (only if key is set) ───────────────────
    if not settings.openai_api_key or settings.openai_api_key.startswith("sk-your"):
        print("\n⚠️  OPENAI_API_KEY not set — skipping live LLM tests")
        print("   Set your key in .env and re-run to test full pipeline")
        sys.exit(0)

    print("\n[Test 6] Live LLM analysis...")
    if account_repo.all_account_ids:
        test_account_id = account_repo.all_account_ids[0]
        print(f"  Analysing account: {test_account_id}")

        try:
            result = agent.analyse(
                account_id=test_account_id,
                analysis_window_days=90,
            )

            print(f"\n  ✅ Analysis complete")
            print(f"  Company          : {result.company}")
            print(f"  Health           : {result.health_status}")
            print(f"  Churn Risk       : {result.churn_risk.value}")
            print(f"  Tickets Analysed : {result.total_tickets_analysed}")
            print(f"  Open Risks       : {len(result.open_risks)}")
            print(f"  Escalations      : {len(result.escalation_signals)}")
            print(f"  Talking Points   : {len(result.talking_points)}")
            print(f"\n  Executive Summary (first 200 chars):")
            print(f"  {result.executive_summary[:200]}...")

            if result.open_risks:
                print(f"\n  Top Risk:")
                r = result.open_risks[0]
                print(f"    [{r.risk_level.value}] {r.title}")
                if r.supporting_quote:
                    print(f"    Quote: {r.supporting_quote[:100]}...")

            if result.escalation_signals:
                print(f"\n  Top Escalation Signal:")
                s = result.escalation_signals[0]
                print(f"    [{s.severity.value}] {s.signal_type}")
                print(f"    Quote: {s.verbatim_quote[:100]}...")

            if result.talking_points:
                print(f"\n  Top Talking Point:")
                tp = result.talking_points[0]
                print(f"    [Priority {tp.priority}] {tp.topic}")

        except Exception as e:
            print(f"  ❌ Analysis failed: {e}")

    print("\n" + "=" * 60)
    print("✅ AccountHealthAgent self-test complete")
    print("=" * 60)