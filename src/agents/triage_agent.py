# ============================================================
# src/agents/triage_agent.py
# ============================================================
# Task 1 — Intelligent Ticket Triage Agent
#
# Orchestrates the full triage pipeline:
#   1. Validate input
#   2. Build RAG query and retrieve KB documents
#   3. Call LLM for classification (temperature=0)
#   4. Call LLM for team routing
#   5. Call LLM for draft first-response
#   6. Assemble and return structured TriageResponse
#
# Exposes both:
#   - triage_ticket()  — Python function
#   - FastAPI router   — defined in src/api/routers/triage.py
# ============================================================

import json
import logging
import time
from typing import Optional

from openai import OpenAI

from src.config.settings import get_settings
from src.models.ticket_models import (
    ClassificationResult,
    IssueCategory,
    KnowledgeBaseDocument,
    ProductArea,
    RAGResult,
    ResponderTeam,
    TicketInput,
    TriageError,
    TriageResponse,
    UrgencyLevel,
)
from src.prompts.prompt_registry import get_prompt_registry
from src.rag.retriever import KnowledgeBaseRetriever, get_retriever

logger = logging.getLogger(__name__)


# ============================================================
# Triage Agent
# ============================================================

class TriageAgent:
    """
    Intelligent Ticket Triage Agent.

    Accepts a raw support ticket and produces a fully structured
    TriageResponse including classification, RAG retrieval,
    team routing, and a professional draft first-response.

    All LLM calls use temperature=0 for deterministic output.

    Usage:
        agent = TriageAgent()
        result = agent.triage(ticket_input)
    """

    def __init__(
        self,
        retriever: Optional[KnowledgeBaseRetriever] = None,
        openai_client: Optional[OpenAI] = None,
    ) -> None:
        """
        Initialise the triage agent with injected dependencies.

        Args:
            retriever     : RAG retriever. Uses singleton if None.
            openai_client : OpenAI client. Creates new if None.
        """
        self._settings  = get_settings()
        self._retriever = retriever or get_retriever()
        self._registry  = get_prompt_registry()
        self._client = openai_client or OpenAI(
            api_key=self._settings.openai_api_key,
            base_url=self._settings.openai_base_url,
        )
        logger.info(
            f"TriageAgent initialised | "
            f"model={self._settings.openai_model} | "
            f"prompt_version={self._settings.prompt_version}"
        )

    # ----------------------------------------------------------
    # Public entry point
    # ----------------------------------------------------------

    def triage(self, ticket: TicketInput) -> TriageResponse:
        """
        Run the full triage pipeline for a support ticket.

        Pipeline:
            1. RAG retrieval from knowledge base
            2. LLM classification (product_area, category, urgency)
            3. LLM team routing
            4. LLM draft response generation
            5. Assemble TriageResponse

        Args:
            ticket: Validated TicketInput from the caller.

        Returns:
            TriageResponse with all fields populated.

        Raises:
            TriageAgentError: If any pipeline step fails unrecoverably.
        """
        start_time = time.time()
        logger.info(
            f"Triage started | "
            f"ticket_id={ticket.ticket_id or 'N/A'} | "
            f"subject='{ticket.subject[:60]}'"
        )

        # --------------------------------------------------
        # Step 1: RAG Retrieval
        # --------------------------------------------------
        rag_result = self._run_rag(ticket)

        # --------------------------------------------------
        # Step 2: Classification
        # --------------------------------------------------
        classification = self._run_classification(ticket, rag_result)

        # --------------------------------------------------
        # Step 3: Team Routing
        # --------------------------------------------------
        recommended_team, routing_reasoning = self._run_routing(
            ticket, classification
        )

        # --------------------------------------------------
        # Step 4: Draft Response
        # --------------------------------------------------
        draft_response = self._run_draft_response(
            ticket, classification, rag_result
        )

        # --------------------------------------------------
        # Step 5: Assemble TriageResponse
        # --------------------------------------------------
        response = TriageResponse(
            ticket_id=ticket.ticket_id,
            account_id=ticket.account_id,
            prompt_version=self._settings.prompt_version,
            classification=classification,
            rag_result=rag_result,
            recommended_team=recommended_team,
            routing_reasoning=routing_reasoning,
            draft_response=draft_response,
            suggested_sla_hours=self._get_sla_hours(classification.urgency),
            model_used=self._settings.openai_model,
        )

        elapsed = time.time() - start_time
        logger.info(
            f"Triage complete in {elapsed:.2f}s | "
            f"{response.summary()}"
        )

        return response

    # ----------------------------------------------------------
    # Pipeline Steps
    # ----------------------------------------------------------

    def _run_rag(self, ticket: TicketInput) -> RAGResult:
        """
        Step 1: Build a search query from the ticket and retrieve
        the most relevant KB documents using FAISS.

        Args:
            ticket: The incoming ticket.

        Returns:
            RAGResult with retrieved documents and context.
        """
        logger.debug("Step 1: RAG retrieval")

        query = self._retriever.build_query_from_ticket(
            subject=ticket.subject,
            body=ticket.body,
            product=ticket.product,
        )

        rag_result = self._retriever.retrieve(
            query=query,
            top_k=self._settings.rag_top_k,
        )

        top_score = (
            rag_result.documents[0].relevance_score
            if rag_result.documents else 0.0
        )
        logger.debug(
            f"RAG retrieved {len(rag_result.documents)} documents | "
            f"top_score={top_score:.3f}"
        )

        return rag_result

    def _run_classification(
        self,
        ticket: TicketInput,
        rag_result: RAGResult,
    ) -> ClassificationResult:
        """
        Step 2: Call the LLM to classify the ticket.

        Uses the triage_system + triage_classification prompts.
        Parses the structured JSON response into a ClassificationResult.

        Args:
            ticket    : The incoming ticket.
            rag_result: RAG retrieval result for context injection.

        Returns:
            ClassificationResult with all classification fields.
        """
        logger.debug("Step 2: LLM classification")

        system_prompt = self._registry.render(
            "triage_system",
            prompt_version=self._settings.prompt_version,
        )

        user_prompt = self._registry.render(
            "triage_classification",
            ticket_id=ticket.ticket_id or "N/A",
            account_id=ticket.account_id or "N/A",
            company=ticket.company or "Unknown",
            plan_tier=ticket.plan_tier.value if ticket.plan_tier else "Unknown",
            channel=ticket.channel.value if ticket.channel else "Unknown",
            subject=ticket.subject,
            body=ticket.body,
            rag_context=rag_result.synthesized_context,
        )

        raw_json = self._call_llm(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            step_name="classification",
        )

        parsed = self._parse_json(raw_json, step_name="classification")

        # Validate and coerce enum values safely
        classification = ClassificationResult(
            product_area=self._safe_enum(
                ProductArea, parsed.get("product_area", "other"), "other"
            ),
            issue_category=self._safe_enum(
                IssueCategory, parsed.get("issue_category", "other"), "other"
            ),
            urgency=self._safe_enum(
                UrgencyLevel, parsed.get("urgency", "P3"), "P3"
            ),
            reasoning=parsed.get("reasoning", "No reasoning provided."),
            confidence_score=float(parsed.get("confidence_score", 0.5)),
            escalation_recommended=bool(parsed.get("escalation_recommended", False)),
        )

        logger.debug(
            f"Classification: {classification.product_area.value} / "
            f"{classification.issue_category.value} / "
            f"{classification.urgency.value} "
            f"(confidence={classification.confidence_score:.2f})"
        )

        return classification

    def _run_routing(
        self,
        ticket: TicketInput,
        classification: ClassificationResult,
    ) -> tuple[ResponderTeam, str]:
        """
        Step 3: Call the LLM to determine the best responder team.

        Args:
            ticket        : The incoming ticket.
            classification: Results from the classification step.

        Returns:
            Tuple of (ResponderTeam, routing_reasoning string).
        """
        logger.debug("Step 3: LLM team routing")

        user_prompt = self._registry.render(
            "triage_routing",
            subject=ticket.subject,
            plan_tier=ticket.plan_tier.value if ticket.plan_tier else "Unknown",
            product_area=classification.product_area.value,
            issue_category=classification.issue_category.value,
            urgency=classification.urgency.value,
            escalation_recommended=str(classification.escalation_recommended),
        )

        system_prompt = self._registry.render(
            "triage_system",
            prompt_version=self._settings.prompt_version,
        )

        raw_json = self._call_llm(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            step_name="routing",
        )

        parsed = self._parse_json(raw_json, step_name="routing")

        team = self._safe_enum(
            ResponderTeam,
            parsed.get("recommended_team", "tier_1_support"),
            "tier_1_support",
        )
        reasoning = parsed.get(
            "routing_reasoning",
            "Routed based on classification results.",
        )

        logger.debug(f"Routing: → {team.value}")
        return team, reasoning

    def _run_draft_response(
        self,
        ticket: TicketInput,
        classification: ClassificationResult,
        rag_result: RAGResult,
    ) -> str:
        """
        Step 4: Call the LLM to generate a professional first-response draft.

        Args:
            ticket        : The incoming ticket.
            classification: Classification results.
            rag_result    : RAG context for grounding.

        Returns:
            Draft response string.
        """
        logger.debug("Step 4: LLM draft response generation")

        system_prompt = self._registry.render(
            "triage_system",
            prompt_version=self._settings.prompt_version,
        )

        user_prompt = self._registry.render(
            "triage_draft_response",
            company=ticket.company or "Valued Customer",
            subject=ticket.subject,
            plan_tier=ticket.plan_tier.value if ticket.plan_tier else "Unknown",
            urgency=classification.urgency.value,
            product_area=classification.product_area.value,
            body=ticket.body,
            rag_context=rag_result.synthesized_context,
        )

        draft = self._call_llm(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            step_name="draft_response",
            expect_json=False,
        )

        logger.debug(
            f"Draft response generated: {len(draft)} chars"
        )

        return draft.strip()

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
            expect_json   : If True, set response_format to json_object.

        Returns:
            Raw string response from the LLM.

        Raises:
            TriageAgentError: On API failure.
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
                f"LLM call failed at step '{step_name}': {type(e).__name__}: {e}"
            )
            raise TriageAgentError(
                f"LLM call failed at step '{step_name}': {e}"
            ) from e

    def _parse_json(self, raw: str, step_name: str) -> dict:
        """
        Safely parse a JSON string from the LLM.

        Strips markdown code blocks if the model wraps its response.

        Args:
            raw       : Raw string from the LLM.
            step_name : Step name for error messages.

        Returns:
            Parsed dict.

        Raises:
            TriageAgentError: If JSON cannot be parsed.
        """
        # Strip markdown code fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            # Remove first and last fence lines
            cleaned = "\n".join(lines[1:-1]).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.error(
                f"JSON parse error at step '{step_name}': {e}\n"
                f"Raw content:\n{raw[:500]}"
            )
            raise TriageAgentError(
                f"LLM returned invalid JSON at step '{step_name}': {e}"
            ) from e

    @staticmethod
    def _safe_enum(enum_class, value: str, fallback: str):
        """
        Safely coerce a string value to an Enum member.

        If the value is not a valid enum member, return the fallback.

        Args:
            enum_class: The Enum class.
            value     : String value to coerce.
            fallback  : Fallback string if value is invalid.

        Returns:
            Enum member.
        """
        try:
            return enum_class(value.lower() if value else fallback)
        except ValueError:
            logger.warning(
                f"Invalid enum value '{value}' for {enum_class.__name__}. "
                f"Using fallback '{fallback}'."
            )
            try:
                return enum_class(fallback)
            except ValueError:
                return list(enum_class)[0]

    @staticmethod
    def _get_sla_hours(urgency: UrgencyLevel) -> int:
        """
        Return the SLA response time in hours for a given urgency level.

        Args:
            urgency: The urgency level.

        Returns:
            SLA hours as integer.
        """
        sla_map = {
            UrgencyLevel.P1: 1,
            UrgencyLevel.P2: 4,
            UrgencyLevel.P3: 24,
            UrgencyLevel.P4: 72,
        }
        return sla_map.get(urgency, 24)


# ============================================================
# Custom Exception
# ============================================================

class TriageAgentError(Exception):
    """
    Raised when the TriageAgent encounters an unrecoverable error.
    Wraps underlying exceptions with pipeline step context.
    """
    pass


# ============================================================
# Module-level convenience function (Python API)
# ============================================================

def triage_ticket(
    subject: str,
    body: str,
    ticket_id: Optional[str] = None,
    account_id: Optional[str] = None,
    company: Optional[str] = None,
    channel: Optional[str] = None,
    plan_tier: Optional[str] = None,
    product: Optional[str] = None,
) -> TriageResponse:
    """
    Convenience function for triaging a ticket from raw field values.

    This is the primary Python API for Task 1.
    Can be called directly without importing the agent class.

    Args:
        subject    : Ticket subject line. Required.
        body       : Ticket body text. Required.
        ticket_id  : Optional existing ticket ID.
        account_id : Optional account ID.
        company    : Optional company name.
        channel    : Optional channel (email/chat/phone/portal/slack).
        plan_tier  : Optional plan tier (starter/growth/business/enterprise).
        product    : Optional product name.

    Returns:
        TriageResponse with full triage output.

    Example:
        >>> from src.agents.triage_agent import triage_ticket
        >>> result = triage_ticket(
        ...     subject="API completely down",
        ...     body="All API calls returning 503. Revenue impacted.",
        ...     plan_tier="enterprise",
        ... )
        >>> print(result.summary())
        [P1] api / bug → engineering (SLA: 1h)
    """
    from src.models.ticket_models import TicketChannel, PlanTier

    # Build TicketInput — validates inputs
    ticket = TicketInput(
        subject=subject,
        body=body,
        ticket_id=ticket_id,
        account_id=account_id,
        company=company,
        channel=TicketChannel(channel) if channel else None,
        plan_tier=PlanTier(plan_tier) if plan_tier else None,
        product=product,
    )

    agent = TriageAgent()
    return agent.triage(ticket)


# ============================================================
# Quick self-test
# ============================================================

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("TriageAgent — Self Test")
    print("=" * 60)

    test_cases = [
        {
            "name": "P1 Auth Outage",
            "subject": "Complete authentication failure — all users locked out",
            "body": (
                "Since 2am UTC our entire user base cannot log in. "
                "SSO is returning 401 for every request. "
                "We are an enterprise customer with 5000 users affected. "
                "This is a critical production outage causing revenue loss."
            ),
            "plan_tier": "enterprise",
            "channel": "email",
        },
        {
            "name": "Billing Dispute",
            "subject": "Invoice incorrect — overcharged by $10,000",
            "body": (
                "Our March invoice shows charges for 500 seats "
                "but we only have 200 active users. "
                "Please review and issue a credit immediately."
            ),
            "plan_tier": "business",
        },
        {
            "name": "Vague/Ambiguous Ticket",
            "subject": "Something is broken",
            "body": "The thing we use stopped working. Please help.",
            "plan_tier": "starter",
        },
    ]

    settings = get_settings()
    if not settings.openai_api_key or settings.openai_api_key.startswith("sk-your"):
        print("\n⚠️  OPENAI_API_KEY not set — skipping live LLM tests")
        print("   Set your key in .env and re-run to test LLM calls")
        sys.exit(0)

    agent = TriageAgent()

    for i, case in enumerate(test_cases, 1):
        print(f"\n[Test {i}] {case['name']}")
        print(f"  Subject: {case['subject'][:60]}")

        try:
            result = agent.triage(
                TicketInput(
                    subject=case["subject"],
                    body=case["body"],
                    plan_tier=case.get("plan_tier"),
                    channel=case.get("channel"),
                )
            )
            print(f"  ✅ {result.summary()}")
            print(f"  Team     : {result.recommended_team.value}")
            print(f"  SLA      : {result.suggested_sla_hours}h")
            print(f"  KB Docs  : {len(result.rag_result.documents)}")
            print(f"  Escalate : {result.classification.escalation_recommended}")
            print(f"  Draft    : {result.draft_response[:80]}...")

        except Exception as e:
            print(f"  ❌ Error: {e}")

    print("\n" + "=" * 60)
    print("✅ TriageAgent self-test complete")
    print("=" * 60)