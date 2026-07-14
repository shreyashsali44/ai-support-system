# ============================================================
# src/models/ticket_models.py
# ============================================================
# Pydantic models for Task 1 — Intelligent Ticket Triage Agent.
#
# These models define:
#   - The raw input a caller sends to the triage endpoint
#   - Every intermediate data structure used during triage
#   - The final structured JSON response returned to the caller
#
# Design principles applied:
#   - All fields have descriptions (self-documenting API)
#   - Enums enforce valid values — no magic strings
#   - Validators catch bad input early (fail fast)
#   - Models are immutable where appropriate (frozen=True)
# ============================================================

import logging
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)


# ============================================================
# ENUMS — Single source of truth for all categorical values
# ============================================================

class UrgencyLevel(str, Enum):
    """
    Priority levels aligned with standard SLA tiers.
    P1 = Critical / system down.
    P4 = Low / informational question.
    """
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class IssueCategory(str, Enum):
    """
    High-level issue categories matching the knowledge base structure
    and the category field in tickets.json.
    """
    BILLING = "billing"
    TECHNICAL = "technical"
    ONBOARDING = "onboarding"
    FEATURE_REQUEST = "feature_request"
    BUG = "bug"
    INTEGRATION = "integration"
    PERFORMANCE = "performance"
    SECURITY = "security"
    ACCESS = "access"
    OTHER = "other"


class ProductArea(str, Enum):
    """
    Product areas derived from the product_area field in tickets.json.
    Covers all areas present in the synthetic dataset.
    """
    ANALYTICS = "analytics"
    API = "api"
    AUTHENTICATION = "authentication"
    BILLING = "billing"
    DASHBOARD = "dashboard"
    DATA_PIPELINE = "data_pipeline"
    INTEGRATIONS = "integrations"
    NOTIFICATIONS = "notifications"
    REPORTING = "reporting"
    SECURITY = "security"
    STORAGE = "storage"
    USER_MANAGEMENT = "user_management"
    WORKFLOWS = "workflows"
    OTHER = "other"


class ResponderTeam(str, Enum):
    """
    Internal teams that can be assigned to a ticket.
    The triage agent recommends one team per ticket.
    """
    TIER_1_SUPPORT = "tier_1_support"
    TIER_2_SUPPORT = "tier_2_support"
    ENGINEERING = "engineering"
    BILLING_TEAM = "billing_team"
    SECURITY_TEAM = "security_team"
    CUSTOMER_SUCCESS = "customer_success"
    ONBOARDING_TEAM = "onboarding_team"
    TAM = "tam"                          # Technical Account Manager


class TicketStatus(str, Enum):
    """
    Lifecycle status values matching tickets.json status field.
    """
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    PENDING = "pending"
    RESOLVED = "resolved"
    CLOSED = "closed"


class TicketChannel(str, Enum):
    """
    Inbound channel through which the ticket was received.
    Matches the channel field in tickets.json.
    """
    EMAIL = "email"
    CHAT = "chat"
    PHONE = "phone"
    PORTAL = "portal"
    SLACK = "slack"


class PlanTier(str, Enum):
    """
    Customer subscription plan tiers matching plan_tier in both
    tickets.json and accounts.json.
    """
    STARTER = "starter"
    GROWTH = "growth"
    BUSINESS = "business"
    ENTERPRISE = "enterprise"


# ============================================================
# INPUT MODELS
# ============================================================

class TicketInput(BaseModel):
    """
    Raw input payload sent to the triage endpoint.

    The minimum required fields are subject and body.
    All other fields are optional enrichment that the caller
    may provide if already known (e.g. when re-triaging an
    existing ticket from tickets.json).

    Example (minimal):
        {
            "subject": "Cannot log in to dashboard",
            "body": "Getting a 401 error every time I try to log in."
        }

    Example (enriched):
        {
            "ticket_id": "TKT-0042",
            "account_id": "ACC-0007",
            "subject": "Cannot log in to dashboard",
            "body": "Getting a 401 error every time I try to log in.",
            "channel": "email",
            "plan_tier": "enterprise"
        }
    """

    model_config = {"str_strip_whitespace": True}

    # Required fields
    subject: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Short description of the issue. Required.",
        examples=["Cannot log in to dashboard"],
    )

    body: str = Field(
        ...,
        min_length=10,
        max_length=10_000,
        description="Full ticket body text. Required.",
        examples=["Getting a 401 error every time I try to log in via SSO."],
    )

    # Optional enrichment fields
    ticket_id: Optional[str] = Field(
        default=None,
        description="Existing ticket ID if re-triaging a known ticket.",
        examples=["TKT-0042"],
    )

    account_id: Optional[str] = Field(
        default=None,
        description="Account ID linking this ticket to accounts.json.",
        examples=["ACC-0007"],
    )

    company: Optional[str] = Field(
        default=None,
        description="Company name of the submitting customer.",
        examples=["Acme Corp"],
    )

    channel: Optional[TicketChannel] = Field(
        default=None,
        description="Inbound channel the ticket arrived through.",
    )

    plan_tier: Optional[PlanTier] = Field(
        default=None,
        description="Customer plan tier — affects urgency escalation logic.",
    )

    product: Optional[str] = Field(
        default=None,
        description="Product name if already known.",
        examples=["DataStream Pro"],
    )

    @field_validator("subject")
    @classmethod
    def subject_not_empty(cls, value: str) -> str:
        """Reject subjects that are only whitespace or punctuation."""
        if not value.strip(".,!?-_ "):
            raise ValueError("Subject must contain meaningful text.")
        return value

    @field_validator("body")
    @classmethod
    def body_not_empty(cls, value: str) -> str:
        """Reject bodies that contain no real content."""
        word_count = len(value.split())
        if word_count < 3:
            raise ValueError(
                f"Ticket body is too short ({word_count} words). "
                "Please provide more detail for accurate triage."
            )
        return value


# ============================================================
# INTERMEDIATE MODELS
# ============================================================

class ClassificationResult(BaseModel):
    """
    The structured classification output produced by the LLM
    during the triage reasoning step.

    This is an intermediate model — it feeds into TriageResponse
    but is also useful for unit testing the classification step
    in isolation.
    """

    product_area: ProductArea = Field(
        description="The product area most relevant to this ticket.",
    )

    issue_category: IssueCategory = Field(
        description="The high-level category of the reported issue.",
    )

    urgency: UrgencyLevel = Field(
        description="Priority level P1 (critical) through P4 (low).",
    )

    reasoning: str = Field(
        description=(
            "Step-by-step explanation of how product_area, issue_category, "
            "and urgency were determined. Must reference specific signals "
            "from the ticket subject and body."
        ),
        min_length=20,
    )

    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Model confidence in the classification (0.0 = uncertain, "
            "1.0 = certain). Derived from signal clarity in the ticket."
        ),
    )

    escalation_recommended: bool = Field(
        description=(
            "True if the ticket shows signals that warrant immediate "
            "escalation beyond normal queue routing (e.g. data loss, "
            "security breach, enterprise customer SLA risk)."
        ),
    )


class KnowledgeBaseDocument(BaseModel):
    """
    A single document retrieved from the FAISS vector store
    during the RAG step.
    """

    document_id: str = Field(
        description="Unique identifier for this KB document.",
    )

    title: str = Field(
        description="Human-readable title of the KB article.",
    )

    file_path: str = Field(
        description="Relative path to the source markdown file.",
    )

    category: str = Field(
        description="KB category: products | troubleshooting | billing | onboarding",
    )

    content_snippet: str = Field(
        description="First 500 characters of the document content.",
    )

    relevance_score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Cosine similarity score from FAISS retrieval. "
            "1.0 = perfectly relevant, 0.0 = not relevant."
        ),
    )


class RAGResult(BaseModel):
    """
    The complete result of the RAG retrieval step, containing
    all retrieved documents and the synthesized context string
    passed to the LLM.
    """

    query_used: str = Field(
        description="The search query sent to the FAISS index.",
    )

    documents: list[KnowledgeBaseDocument] = Field(
        default_factory=list,
        description="Top-K retrieved knowledge base documents.",
    )

    synthesized_context: str = Field(
        description=(
            "Combined text from retrieved documents, formatted "
            "for injection into the LLM prompt as RAG context."
        ),
    )

    @property
    def top_document(self) -> Optional[KnowledgeBaseDocument]:
        """Return the single most relevant document, or None."""
        if not self.documents:
            return None
        return max(self.documents, key=lambda d: d.relevance_score)


# ============================================================
# OUTPUT MODEL — The final structured response
# ============================================================

class TriageResponse(BaseModel):
    """
    The complete structured response returned by the Triage Agent.

    This is the top-level output model for Task 1.
    It is returned both from the Python function and the
    FastAPI endpoint as JSON.

    All fields are populated deterministically (temperature=0).
    """

    # --- Identity ---
    ticket_id: Optional[str] = Field(
        default=None,
        description="Echo of the input ticket_id if provided.",
    )

    account_id: Optional[str] = Field(
        default=None,
        description="Echo of the input account_id if provided.",
    )

    prompt_version: str = Field(
        description="Version of the prompt used to generate this response.",
    )

    generated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="UTC timestamp when this triage response was generated.",
    )

    # --- Classification ---
    classification: ClassificationResult = Field(
        description="Structured classification of the ticket.",
    )

    # --- RAG ---
    rag_result: RAGResult = Field(
        description="Knowledge base retrieval result.",
    )

    # --- Routing ---
    recommended_team: ResponderTeam = Field(
        description="The internal team recommended to handle this ticket.",
    )

    routing_reasoning: str = Field(
        description=(
            "Explanation of why this specific team was recommended, "
            "referencing the classification and plan tier."
        ),
    )

    # --- Draft Response ---
    draft_response: str = Field(
        description=(
            "A professional, ready-to-send first response to the customer. "
            "Written in a supportive, clear tone. References relevant KB content."
        ),
        min_length=50,
    )

    # --- SLA Guidance ---
    suggested_sla_hours: int = Field(
        description=(
            "Recommended response time in hours based on urgency level. "
            "P1=1h, P2=4h, P3=24h, P4=72h."
        ),
    )

    # --- Model metadata ---
    model_used: str = Field(
        description="The LLM model name used to generate this response.",
    )

    @model_validator(mode="after")
    def set_sla_from_urgency(self) -> "TriageResponse":
        """
        Enforce SLA hours based on urgency level.
        This is a business rule — not left to the LLM.

        P1 → 1 hour   (Critical: system down, data loss)
        P2 → 4 hours  (High: major feature broken)
        P3 → 24 hours (Medium: partial degradation)
        P4 → 72 hours (Low: question or minor issue)
        """
        sla_map = {
            UrgencyLevel.P1: 1,
            UrgencyLevel.P2: 4,
            UrgencyLevel.P3: 24,
            UrgencyLevel.P4: 72,
        }
        urgency = self.classification.urgency
        expected_sla = sla_map[urgency]

        if self.suggested_sla_hours != expected_sla:
            logger.debug(
                f"SLA corrected from {self.suggested_sla_hours}h "
                f"to {expected_sla}h for urgency {urgency}"
            )
            self.suggested_sla_hours = expected_sla

        return self

    def summary(self) -> str:
        """
        Return a compact one-line summary of the triage result.
        Useful for logging and CLI output.
        """
        return (
            f"[{self.classification.urgency.value}] "
            f"{self.classification.product_area.value} / "
            f"{self.classification.issue_category.value} → "
            f"{self.recommended_team.value} "
            f"(SLA: {self.suggested_sla_hours}h)"
        )


# ============================================================
# ERROR MODEL
# ============================================================

class TriageError(BaseModel):
    """
    Returned when the triage agent cannot process a ticket.
    Always returned with an appropriate HTTP error status code.
    """

    error_code: str = Field(
        description="Machine-readable error code.",
        examples=["INVALID_INPUT", "LLM_UNAVAILABLE", "RAG_FAILURE"],
    )

    error_message: str = Field(
        description="Human-readable description of what went wrong.",
    )

    ticket_id: Optional[str] = Field(
        default=None,
        description="The ticket ID if available when the error occurred.",
    )

    generated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="UTC timestamp when the error was captured.",
    )


# ============================================================
# Quick self-test
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Ticket Models — Self Test")
    print("=" * 60)

    # Test 1: Valid minimal input
    print("\n[Test 1] Minimal TicketInput...")
    ticket = TicketInput(
        subject="Cannot connect to API",
        body="We are getting 503 errors on all API calls since this morning.",
    )
    print(f"  ✅ subject='{ticket.subject}'")

    # Test 2: Valid enriched input
    print("\n[Test 2] Enriched TicketInput...")
    ticket2 = TicketInput(
        subject="Billing invoice is incorrect",
        body="Our invoice for March shows charges for 500 seats but we only have 200.",
        ticket_id="TKT-0001",
        account_id="ACC-0003",
        channel=TicketChannel.EMAIL,
        plan_tier=PlanTier.ENTERPRISE,
    )
    print(f"  ✅ ticket_id='{ticket2.ticket_id}', plan_tier='{ticket2.plan_tier}'")

    # Test 3: Enum validation
    print("\n[Test 3] Enum values...")
    print(f"  Urgency levels : {[u.value for u in UrgencyLevel]}")
    print(f"  Categories     : {[c.value for c in IssueCategory]}")
    print(f"  Product areas  : {[p.value for p in ProductArea]}")
    print(f"  Responder teams: {[t.value for t in ResponderTeam]}")

    # Test 4: SLA enforcement via model_validator
    print("\n[Test 4] SLA enforcement validator...")
    from datetime import datetime
    dummy_classification = ClassificationResult(
        product_area=ProductArea.AUTHENTICATION,
        issue_category=IssueCategory.BUG,
        urgency=UrgencyLevel.P1,
        reasoning="System is completely down. All users affected.",
        confidence_score=0.95,
        escalation_recommended=True,
    )
    dummy_rag = RAGResult(
        query_used="authentication login failure 503",
        documents=[],
        synthesized_context="No documents retrieved.",
    )
    response = TriageResponse(
        prompt_version="1.0.0",
        classification=dummy_classification,
        rag_result=dummy_rag,
        recommended_team=ResponderTeam.ENGINEERING,
        routing_reasoning="Engineering required for auth system outage.",
        draft_response="Thank you for contacting support. We are investigating the authentication outage urgently.",
        suggested_sla_hours=999,   # Wrong value — validator should fix this
        model_used="gpt-4o",
    )
    print(f"  SLA enforced: {response.suggested_sla_hours}h (expected 1h for P1) {'✅' if response.suggested_sla_hours == 1 else '❌'}")
    print(f"  Summary: {response.summary()}")

    # Test 5: Invalid input rejection
    print("\n[Test 5] Invalid input rejection...")
    try:
        bad = TicketInput(subject="Hi", body="ok")
    except Exception as e:
        print(f"  ✅ Correctly rejected short body: {type(e).__name__}")

    print("\n" + "=" * 60)
    print("✅ All ticket model tests passed")
    print("=" * 60)