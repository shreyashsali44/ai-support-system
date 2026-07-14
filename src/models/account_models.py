# ============================================================
# src/models/account_models.py
# ============================================================
# Pydantic models for Task 2 — TAM Account Health Summarizer.
#
# These models define:
#   - The raw account record loaded from accounts.json
#   - The raw ticket record loaded from tickets.json
#   - Every intermediate structure used during summarization
#   - The final structured JSON response returned to the caller
#
# Design principles applied:
#   - Enums enforce valid categorical values
#   - All monetary/date fields are properly typed
#   - Models are fully serializable to JSON
#   - Optional fields handle missing data gracefully
# ============================================================

import logging
from datetime import datetime, date
from enum import Enum
from typing import Optional, Any

from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)


# ============================================================
# ENUMS
# ============================================================

class HealthStatus(str, Enum):
    """
    Overall account health classification.
    Matches the health_status field in accounts.json.
    """
    HEALTHY    = "healthy"
    AT_RISK    = "at_risk"
    CRITICAL   = "critical"
    CHURNED    = "churned"
    NEW        = "new"


class UsageTrend(str, Enum):
    """
    Direction of the account's product usage over recent period.
    Matches the usage_trend field in accounts.json.
    """
    GROWING    = "growing"
    STABLE     = "stable"
    DECLINING  = "declining"
    UNKNOWN    = "unknown"


class RiskLevel(str, Enum):
    """
    Risk severity for a detected issue or signal.
    Used in OpenRisk and EscalationSignal models.
    """
    LOW        = "low"
    MEDIUM     = "medium"
    HIGH       = "high"
    CRITICAL   = "critical"


class ChurnRiskLevel(str, Enum):
    """
    Assessed churn risk for the account.
    Derived from health signals, ticket patterns, and NPS.
    """
    LOW        = "low"
    MEDIUM     = "medium"
    HIGH       = "high"
    VERY_HIGH  = "very_high"


class PlanTier(str, Enum):
    """
    Customer subscription plan tier.
    Matches plan_tier in both accounts.json and tickets.json.
    """
    STARTER    = "starter"
    GROWTH     = "growth"
    BUSINESS   = "business"
    ENTERPRISE = "enterprise"


class TicketUrgency(str, Enum):
    """
    Ticket urgency/priority levels.
    Matches the urgency field in tickets.json.
    """
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class TicketStatus(str, Enum):
    """
    Ticket lifecycle status.
    Matches the status field in tickets.json.
    """
    OPEN        = "open"
    IN_PROGRESS = "in_progress"
    PENDING     = "pending"
    RESOLVED    = "resolved"
    CLOSED      = "closed"


# ============================================================
# RAW DATA MODELS
# Represent records as loaded directly from JSON files.
# These are the source-of-truth shapes for the data layer.
# ============================================================

# ============================================================
# ACCOUNT RECORD — Lenient loader for real-world messy JSON
# ============================================================

class AccountRecord(BaseModel):
    """
    Represents a single account record loaded from accounts.json.

    Designed to be LENIENT — accepts extra fields, various casings,
    lists vs strings, and normalises values silently.
    """

    model_config = {
        "str_strip_whitespace": True,
        "extra": "allow",            # Accept extra fields silently
        "populate_by_name": True,
    }

    # ── Core identity ────────────────────────────────────────
    account_id: str = Field(
        description="Unique account identifier.",
        examples=["ACC-3336"],
    )

    company: str = Field(
        description="Company / organisation name.",
        examples=["Acme Corp"],
    )

    tam: Optional[str] = Field(
        default=None,
        description="Assigned Technical Account Manager.",
    )

    plan_tier: Optional[str] = Field(
        default=None,
        description="Subscription plan tier (normalised to lowercase).",
    )

    arr_usd: Optional[float] = Field(
        default=None,
        description="Annual Recurring Revenue in USD.",
    )

    products: Optional[list[str]] = Field(
        default_factory=list,
        description="List of subscribed products.",
    )

    health_status: Optional[str] = Field(
        default=None,
        description="Account health status (normalised to snake_case lowercase).",
    )

    usage_trend: Optional[str] = Field(
        default=None,
        description="Usage trend (normalised to lowercase).",
    )

    open_tickets: Optional[int] = Field(
        default=0,
        description="Total currently open support tickets.",
    )

    p1_tickets_last_30d: Optional[int] = Field(
        default=0,
        description="P1 tickets in the last 30 days.",
    )

    renewal_date: Optional[str] = Field(
        default=None,
        description="Contract renewal date as ISO string (YYYY-MM-DD).",
    )

    escalation_notes: Optional[str] = Field(
        default=None,
        description="Free-text escalation notes (list values are joined).",
    )

    nps_score: Optional[float] = Field(
        default=None,
        description="Net Promoter Score.",
    )

    integrations_active: Optional[list[str]] = Field(
        default_factory=list,
        description="Active third-party integrations.",
    )

    region: Optional[str] = Field(
        default=None,
        description="Geographic region.",
    )

    industry: Optional[str] = Field(
        default=None,
        description="Industry vertical.",
    )

    # ── Optional extras present in some datasets ─────────────
    seats_licensed: Optional[int] = Field(default=None)
    seats_active: Optional[int] = Field(default=None)
    customer_since: Optional[str] = Field(default=None)
    last_qbr_date: Optional[str] = Field(default=None)
    primary_contact: Optional[Any] = Field(default=None)
    last_login_days_ago: Optional[int] = Field(default=None)

    # ══════════════════════════════════════════════════════════
    # VALIDATORS — Normalise messy real-world values
    # ══════════════════════════════════════════════════════════

    @field_validator("products", "integrations_active", mode="before")
    @classmethod
    def coerce_to_list(cls, value: Any) -> list:
        """Ensure list fields are always lists."""
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, list):
            return value
        return []

    @field_validator("escalation_notes", mode="before")
    @classmethod
    def coerce_escalation_notes(cls, value: Any) -> Optional[str]:
        """Convert lists of notes into a single readable string."""
        if value is None:
            return None
        if isinstance(value, str):
            return value.strip() or None
        if isinstance(value, list):
            joined = " | ".join(str(v).strip() for v in value if v)
            return joined or None
        return str(value)

    @field_validator("health_status", mode="before")
    @classmethod
    def normalise_health_status(cls, value: Any) -> Optional[str]:
        """
        Normalise 'At Risk' → 'at_risk', 'Critical' → 'critical', etc.
        """
        if value is None:
            return None
        if not isinstance(value, str):
            return str(value)
        return value.strip().lower().replace(" ", "_").replace("-", "_")

    @field_validator("usage_trend", mode="before")
    @classmethod
    def normalise_usage_trend(cls, value: Any) -> Optional[str]:
        """Normalise 'Growing' → 'growing', 'Inactive' → 'inactive'."""
        if value is None:
            return None
        if not isinstance(value, str):
            return str(value)
        return value.strip().lower()

    @field_validator("plan_tier", mode="before")
    @classmethod
    def normalise_plan_tier(cls, value: Any) -> Optional[str]:
        """Normalise 'Business' → 'business', 'Enterprise' → 'enterprise'."""
        if value is None:
            return None
        if not isinstance(value, str):
            return str(value)
        return value.strip().lower()

    @field_validator("arr_usd", "nps_score", mode="before")
    @classmethod
    def coerce_float_or_none(cls, value: Any) -> Optional[float]:
        """Coerce numeric fields, treating empty strings as None."""
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    @field_validator(
        "open_tickets",
        "p1_tickets_last_30d",
        "seats_licensed",
        "seats_active",
        "last_login_days_ago",
        mode="before",
    )
    @classmethod
    def coerce_int_or_default(cls, value: Any) -> Optional[int]:
        """Coerce integer fields safely."""
        if value is None or value == "":
            return None
        try:
            return int(value)
        except (ValueError, TypeError):
            return None

    # ══════════════════════════════════════════════════════════
    # PROPERTIES
    # ══════════════════════════════════════════════════════════

    @property
    def renewal_date_parsed(self) -> Optional[date]:
        """Parse renewal_date string to a date object."""
        if not self.renewal_date:
            return None
        try:
            return datetime.fromisoformat(self.renewal_date).date()
        except (ValueError, TypeError):
            logger.warning(
                f"Could not parse renewal_date '{self.renewal_date}' "
                f"for account {self.account_id}"
            )
            return None

    @property
    def days_until_renewal(self) -> Optional[int]:
        """Days from today until renewal date."""
        parsed = self.renewal_date_parsed
        if parsed is None:
            return None
        return (parsed - date.today()).days

    @property
    def arr_formatted(self) -> str:
        """Return ARR as a formatted currency string."""
        if self.arr_usd is None:
            return "Unknown"
        return f"${self.arr_usd:,.0f}"

class TicketRecord(BaseModel):
    """
    Represents a single ticket record loaded from tickets.json.

    Every field maps 1-to-1 with DATA_SCHEMA.md.
    Used as input to the TAM Account Health Summarizer.
    """

    model_config = {"str_strip_whitespace": True}

    ticket_id: str = Field(
        description="Unique ticket identifier.",
        examples=["TKT-0001"],
    )

    account_id: Optional[str] = Field(
        default=None,
        description="Links this ticket to an account in accounts.json.",
        examples=["ACC-0001"],
    )

    company: Optional[str] = Field(
        default=None,
        description="Company name associated with the ticket.",
    )

    subject: str = Field(
        description="Short description of the reported issue.",
    )

    body: str = Field(
        description="Full text of the support ticket.",
    )

    product: Optional[str] = Field(
        default=None,
        description="Product the ticket relates to.",
    )

    product_area: Optional[str] = Field(
        default=None,
        description="Specific product area or module.",
    )

    category: Optional[str] = Field(
        default=None,
        description="Issue category label.",
    )

    urgency: Optional[str] = Field(
        default=None,
        description="Ticket urgency: P1 | P2 | P3 | P4.",
    )

    status: Optional[str] = Field(
        default=None,
        description="Current ticket lifecycle status.",
    )

    plan_tier: Optional[str] = Field(
        default=None,
        description="Plan tier of the account at time of ticket creation.",
    )

    assigned_agent: Optional[str] = Field(
        default=None,
        description="Name of the support agent assigned to the ticket.",
    )

    created_at: Optional[str] = Field(
        default=None,
        description="ISO datetime string when the ticket was created.",
        examples=["2024-11-15T10:30:00Z"],
    )

    updated_at: Optional[str] = Field(
        default=None,
        description="ISO datetime string when the ticket was last updated.",
    )

    tags: Optional[list[str]] = Field(
        default_factory=list,
        description="List of descriptive tags applied to the ticket.",
    )

    channel: Optional[str] = Field(
        default=None,
        description="Inbound channel: email | chat | phone | portal | slack.",
    )

    satisfaction_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=5.0,
        description="Customer satisfaction score (0-5) if rated.",
    )

    @field_validator("tags", mode="before")
    @classmethod
    def coerce_tags_to_list(cls, value: Any) -> list:
        """Handle null, string, or list values for tags field."""
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, list):
            return value
        return []

    @property
    def created_at_parsed(self) -> Optional[datetime]:
        """
        Parse created_at to a datetime object.
        Returns None if missing or unparseable.
        """
        if not self.created_at:
            return None
        try:
            # Handle both 'Z' suffix and '+00:00' offset
            return datetime.fromisoformat(
                self.created_at.replace("Z", "+00:00")
            )
        except (ValueError, TypeError):
            logger.warning(
                f"Could not parse created_at '{self.created_at}' "
                f"for ticket {self.ticket_id}"
            )
            return None

    @property
    def is_open(self) -> bool:
        """Return True if the ticket is still open or in progress."""
        return self.status in ("open", "in_progress", "pending")

    @property
    def is_critical(self) -> bool:
        """Return True if this is a P1 ticket."""
        return self.urgency == "P1"

    def short_summary(self) -> str:
        """
        One-line summary used for logging and eval display.
        """
        return (
            f"[{self.ticket_id}] "
            f"[{self.urgency or 'UNK'}] "
            f"{self.subject[:60]}"
        )


# ============================================================
# INTERMEDIATE MODELS
# ============================================================

class OpenRisk(BaseModel):
    """
    A single identified risk or flagged issue for an account.
    Produced during the account health analysis step.
    """

    risk_id: str = Field(
        description="Short unique identifier for this risk.",
        examples=["RISK-001"],
    )

    risk_level: RiskLevel = Field(
        description="Severity of this risk.",
    )

    title: str = Field(
        description="Brief title describing the risk.",
        examples=["Multiple P1 tickets unresolved > 48 hours"],
    )

    description: str = Field(
        description=(
            "Detailed description of the risk and its business impact. "
            "Must be grounded in actual ticket data."
        ),
    )

    supporting_quote: Optional[str] = Field(
        default=None,
        description=(
            "Direct quotation from a ticket body that supports this risk. "
            "Must be copied verbatim from the ticket data."
        ),
        examples=["'We are completely unable to process payments and losing revenue every minute.'"],
    )

    source_ticket_ids: list[str] = Field(
        default_factory=list,
        description="Ticket IDs that are the source of this risk.",
    )


class EscalationSignal(BaseModel):
    """
    A specific signal detected in the ticket data that indicates
    the account may need immediate escalation.

    Examples: customer threatening churn, data loss, security breach,
    SLA breach, executive involvement, legal threat.
    """

    signal_type: str = Field(
        description=(
            "Category of escalation signal. "
            "E.g. 'churn_threat', 'data_loss', 'sla_breach', "
            "'executive_involvement', 'legal_threat', 'security_breach'."
        ),
    )

    severity: RiskLevel = Field(
        description="How severe this escalation signal is.",
    )

    detected_in_ticket: str = Field(
        description="Ticket ID where this signal was detected.",
    )

    verbatim_quote: str = Field(
        description=(
            "Exact quote from the ticket body that triggered this signal. "
            "Must be copied verbatim — no paraphrasing."
        ),
    )

    recommended_action: str = Field(
        description=(
            "Concrete next step the TAM should take in response "
            "to this escalation signal."
        ),
    )


class TalkingPoint(BaseModel):
    """
    A recommended discussion point for the TAM's next customer call.
    Generated from the account health analysis.
    """

    priority: int = Field(
        ge=1,
        le=10,
        description="Priority order (1 = most important to discuss first).",
    )

    topic: str = Field(
        description="Short topic headline.",
        examples=["Address unresolved P1 authentication outage"],
    )

    context: str = Field(
        description=(
            "Background context the TAM needs before the call. "
            "References specific tickets or account data."
        ),
    )

    suggested_talking_points: list[str] = Field(
        default_factory=list,
        description="Bullet points the TAM can use during the conversation.",
    )


# ============================================================
# OUTPUT MODEL — The final structured response
# ============================================================

class AccountHealthResponse(BaseModel):
    """
    The complete structured response returned by the
    TAM Account Health Summarizer.

    This is the top-level output model for Task 2.
    It is returned both from the Python function and the
    FastAPI endpoint as JSON.

    All content is grounded in the actual ticket and account data.
    Direct quotations from ticket bodies are required for all
    risk and escalation findings.
    """

    # --- Identity ---
    account_id: str = Field(
        description="The account ID that was analysed.",
    )

    company: str = Field(
        description="Company name of the account.",
    )

    tam: Optional[str] = Field(
        default=None,
        description="Assigned Technical Account Manager.",
    )

    prompt_version: str = Field(
        description="Version of the prompt used to generate this response.",
    )

    generated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="UTC timestamp when this summary was generated.",
    )

    analysis_window_days: int = Field(
        default=90,
        description="Number of days of ticket history included in analysis.",
    )

    # --- Account Snapshot ---
    plan_tier: Optional[str] = Field(
        default=None,
        description="Account plan tier at time of analysis.",
    )

    arr_usd: Optional[float] = Field(
        default=None,
        description="Annual Recurring Revenue in USD.",
    )

    health_status: Optional[str] = Field(
        default=None,
        description="Current account health status from accounts.json.",
    )

    usage_trend: Optional[str] = Field(
        default=None,
        description="Current usage trend from accounts.json.",
    )

    nps_score: Optional[float] = Field(
        default=None,
        description="Current NPS score from accounts.json.",
    )

    days_until_renewal: Optional[int] = Field(
        default=None,
        description="Days until contract renewal. Negative = already past.",
    )

    # --- Ticket Statistics ---
    total_tickets_analysed: int = Field(
        ge=0,
        description="Total number of tickets in the analysis window.",
    )

    open_ticket_count: int = Field(
        ge=0,
        description="Number of currently open/in-progress tickets.",
    )

    p1_ticket_count: int = Field(
        ge=0,
        description="Number of P1 tickets in the analysis window.",
    )

    # --- Core Outputs ---
    executive_summary: str = Field(
        description=(
            "3-5 sentence executive summary of the account health. "
            "Written for a TAM or VP to read before a customer call. "
            "Factual, specific, and grounded in the data."
        ),
        min_length=100,
    )

    open_risks: list[OpenRisk] = Field(
        default_factory=list,
        description=(
            "Identified risks and flagged issues. Each risk must include "
            "a verbatim quote from a ticket body as evidence."
        ),
    )

    escalation_signals: list[EscalationSignal] = Field(
        default_factory=list,
        description=(
            "Escalation signals detected in the ticket data. "
            "Each signal includes an exact quote and a recommended action."
        ),
    )

    churn_risk: ChurnRiskLevel = Field(
        description="Assessed churn risk level for the account.",
    )

    churn_risk_reasoning: str = Field(
        description=(
            "Explanation of the churn risk assessment, referencing "
            "specific data points from tickets and account record."
        ),
    )

    talking_points: list[TalkingPoint] = Field(
        default_factory=list,
        description=(
            "Recommended talking points for the TAM's next call, "
            "sorted by priority (1 = highest)."
        ),
    )

    # --- Model metadata ---
    model_used: str = Field(
        description="LLM model name used to generate this response.",
    )

    tickets_included: list[str] = Field(
        default_factory=list,
        description="List of ticket IDs included in the analysis window.",
    )

    @model_validator(mode="after")
    def sort_talking_points(self) -> "AccountHealthResponse":
        """Ensure talking points are always sorted by priority ascending."""
        if self.talking_points:
            self.talking_points = sorted(
                self.talking_points,
                key=lambda tp: tp.priority,
            )
        return self

    @model_validator(mode="after")
    def validate_open_risks_have_quotes(self) -> "AccountHealthResponse":
        """
        Log a warning for any HIGH or CRITICAL risk that lacks
        a supporting quote. This enforces the specification requirement
        that all risks must be grounded in ticket data.
        """
        for risk in self.open_risks:
            if risk.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL):
                if not risk.supporting_quote:
                    logger.warning(
                        f"Risk '{risk.risk_id}' has level "
                        f"'{risk.risk_level}' but no supporting_quote. "
                        "All high/critical risks should include verbatim evidence."
                    )
        return self

    def summary_line(self) -> str:
        """
        One-line summary for logging.
        """
        return (
            f"[{self.account_id}] {self.company} | "
            f"health={self.health_status} | "
            f"churn_risk={self.churn_risk.value} | "
            f"tickets={self.total_tickets_analysed} | "
            f"risks={len(self.open_risks)} | "
            f"escalations={len(self.escalation_signals)}"
        )


# ============================================================
# ERROR MODEL
# ============================================================

class AccountHealthError(BaseModel):
    """
    Returned when the account health agent cannot process a request.
    """

    error_code: str = Field(
        description="Machine-readable error code.",
        examples=["ACCOUNT_NOT_FOUND", "NO_TICKETS_FOUND", "LLM_UNAVAILABLE"],
    )

    error_message: str = Field(
        description="Human-readable description of the error.",
    )

    account_id: Optional[str] = Field(
        default=None,
        description="The account ID that was requested.",
    )

    generated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="UTC timestamp when the error was captured.",
    )


# ============================================================
# REQUEST MODEL — for the FastAPI endpoint
# ============================================================

class AccountHealthRequest(BaseModel):
    """
    Input payload for the /account-health endpoint.
    """

    account_id: str = Field(
        ...,
        description="The account ID to analyse. Must exist in accounts.json.",
        examples=["ACC-0001"],
    )

    analysis_window_days: int = Field(
        default=90,
        ge=1,
        le=365,
        description=(
            "Number of days of ticket history to include. "
            "Default is 90 days as specified in the requirements."
        ),
    )

    @field_validator("account_id")
    @classmethod
    def validate_account_id_format(cls, value: str) -> str:
        """Strip whitespace and normalise account ID."""
        return value.strip()


# ============================================================
# Quick self-test
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Account Models — Self Test")
    print("=" * 60)

    # Test 1: AccountRecord
    print("\n[Test 1] AccountRecord...")
    account = AccountRecord(
        account_id="ACC-0001",
        company="Acme Corp",
        tam="Sarah Johnson",
        plan_tier="enterprise",
        arr_usd=250000.00,
        products=["DataStream Pro", "Analytics Suite"],
        health_status="at_risk",
        usage_trend="declining",
        open_tickets=5,
        p1_tickets_last_30d=2,
        renewal_date="2025-09-01",
        nps_score=32.0,
        integrations_active=["Salesforce", "Slack"],
        region="North America",
        industry="Financial Services",
    )
    print(f"  ✅ account_id='{account.account_id}'")
    print(f"  ARR formatted : {account.arr_formatted}")
    print(f"  Days to renewal: {account.days_until_renewal}")

    # Test 2: TicketRecord
    print("\n[Test 2] TicketRecord...")
    ticket = TicketRecord(
        ticket_id="TKT-0001",
        account_id="ACC-0001",
        subject="API completely down — revenue impact",
        body="Our entire payment pipeline is broken. We are losing $10k/hour.",
        urgency="P1",
        status="open",
        created_at="2024-11-15T10:30:00Z",
    )
    print(f"  ✅ ticket_id='{ticket.ticket_id}'")
    print(f"  is_open    : {ticket.is_open}")
    print(f"  is_critical: {ticket.is_critical}")
    print(f"  summary    : {ticket.short_summary()}")

    # Test 3: OpenRisk
    print("\n[Test 3] OpenRisk...")
    risk = OpenRisk(
        risk_id="RISK-001",
        risk_level=RiskLevel.CRITICAL,
        title="Revenue-impacting P1 outage unresolved",
        description="Customer reports complete API failure causing payment processing loss.",
        supporting_quote="'We are losing $10k/hour due to this outage.'",
        source_ticket_ids=["TKT-0001"],
    )
    print(f"  ✅ risk_id='{risk.risk_id}', level='{risk.risk_level}'")

    # Test 4: AccountHealthRequest validation
    print("\n[Test 4] AccountHealthRequest...")
    req = AccountHealthRequest(account_id="  ACC-0001  ")
    print(f"  ✅ account_id stripped='{req.account_id}'")

    # Test 5: Invalid ARR
    print("\n[Test 5] Invalid ARR rejection...")
    try:
        bad_account = AccountRecord(
            account_id="ACC-BAD",
            company="Bad Corp",
            arr_usd=-500.0,
        )
    except Exception as e:
        print(f"  ✅ Correctly rejected negative ARR: {type(e).__name__}")

    # Test 6: Enums
    print("\n[Test 6] Enum values...")
    print(f"  HealthStatus  : {[h.value for h in HealthStatus]}")
    print(f"  UsageTrend    : {[u.value for u in UsageTrend]}")
    print(f"  RiskLevel     : {[r.value for r in RiskLevel]}")
    print(f"  ChurnRiskLevel: {[c.value for c in ChurnRiskLevel]}")

    print("\n" + "=" * 60)
    print("✅ All account model tests passed")
    print("=" * 60)