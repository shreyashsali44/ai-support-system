# ============================================================
# src/api/routers/triage.py
# ============================================================
# FastAPI router for Task 1 — Ticket Triage endpoint.
#
# Endpoints:
#   POST /api/v1/triage          — Triage a raw ticket
#   POST /api/v1/triage/from-id  — Triage an existing ticket by ID
#   GET  /api/v1/triage/example  — Return an example request payload
# ============================================================

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse

from src.agents.triage_agent import TriageAgent, TriageAgentError
from src.config.settings import Settings, get_settings
from src.data.ticket_repository import TicketRepository, get_ticket_repository
from src.models.ticket_models import (
    TicketChannel,
    TicketInput,
    TriageError,
    TriageResponse,
    PlanTier,
)
from src.rag.retriever import KnowledgeBaseRetriever, get_retriever

logger = logging.getLogger(__name__)

router = APIRouter()


# ============================================================
# Dependency Injection
# ============================================================

def get_triage_agent(
    settings: Settings = Depends(get_settings),
    retriever: KnowledgeBaseRetriever = Depends(get_retriever),
) -> TriageAgent:
    """
    FastAPI dependency that returns a configured TriageAgent.
    Injects settings and retriever for clean testability.
    """
    return TriageAgent(retriever=retriever)


# ============================================================
# Endpoints
# ============================================================

@router.post(
    "/triage",
    response_model=TriageResponse,
    status_code=status.HTTP_200_OK,
    summary="Triage a Support Ticket",
    response_description="Structured triage result with classification, RAG context, and draft response",
)
async def triage_ticket(
    ticket: TicketInput,
    agent: TriageAgent = Depends(get_triage_agent),
) -> TriageResponse:
    """
    Triage a raw support ticket.

    ## What this endpoint does
    1. **Validates** the incoming ticket payload
    2. **Retrieves** the most relevant knowledge base articles using RAG (FAISS + SentenceTransformers)
    3. **Classifies** the ticket: product area, issue category, urgency (P1–P4)
    4. **Routes** to the most appropriate internal team
    5. **Generates** a professional first-response draft

    ## Input
    At minimum, provide `subject` and `body`.
    Optionally enrich with `account_id`, `plan_tier`, `channel`, etc.

    ## Output
    Fully structured JSON including:
    - Classification with reasoning
    - Top knowledge base documents
    - Recommended team + routing reasoning
    - Professional draft first-response
    - SLA hours based on urgency

    ## Notes
    - All LLM calls use `temperature=0` for deterministic output
    - Enterprise plan tickets are escalated if borderline P2/P3

    ## Example
    ```json
    {
        "subject": "Cannot log in — SSO broken for all users",
        "body": "Since 9am all users getting 401. SSO integration is down.",
        "plan_tier": "enterprise",
        "channel": "email"
    }
    ```
    """
    logger.info(
        f"POST /triage | "
        f"subject='{ticket.subject[:50]}' | "
        f"account_id={ticket.account_id or 'N/A'}"
    )

    try:
        result = agent.triage(ticket)
        logger.info(
            f"Triage success | {result.summary()}"
        )
        return result

    except TriageAgentError as e:
        logger.error(f"Triage agent error: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "TRIAGE_AGENT_ERROR",
                "error_message": str(e),
            },
        )

    except Exception as e:
        logger.error(
            f"Unexpected error in triage endpoint: "
            f"{type(e).__name__}: {e}",
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error_code": "INTERNAL_ERROR",
                "error_message": "An unexpected error occurred during triage.",
            },
        )


@router.post(
    "/triage/from-id",
    response_model=TriageResponse,
    status_code=status.HTTP_200_OK,
    summary="Triage an Existing Ticket by ID",
    response_description="Structured triage result for an existing ticket from tickets.json",
)
async def triage_ticket_by_id(
    ticket_id: str,
    agent: TriageAgent = Depends(get_triage_agent),
    ticket_repo: TicketRepository = Depends(get_ticket_repository),
) -> TriageResponse:
    """
    Triage an existing ticket by its ticket_id.

    Loads the full ticket record from `tickets.json` and runs
    the complete triage pipeline on it.

    ## Use Case
    Useful for re-triaging existing tickets or batch processing
    historical ticket data.

    ## Input
    Pass `ticket_id` as a query parameter: `?ticket_id=TKT-0001`

    ## Output
    Same structured TriageResponse as the `/triage` endpoint.
    """
    logger.info(f"POST /triage/from-id | ticket_id={ticket_id}")

    # Load ticket from repository
    ticket_record = ticket_repo.get_by_id(ticket_id)

    if ticket_record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error_code": "TICKET_NOT_FOUND",
                "error_message": (
                    f"Ticket '{ticket_id}' not found in tickets.json. "
                    "Please verify the ticket ID."
                ),
            },
        )

    # Convert TicketRecord → TicketInput
    try:
        ticket_input = TicketInput(
            subject=ticket_record.subject,
            body=ticket_record.body,
            ticket_id=ticket_record.ticket_id,
            account_id=ticket_record.account_id,
            company=ticket_record.company,
            channel=(
                TicketChannel(ticket_record.channel)
                if ticket_record.channel
                else None
            ),
            plan_tier=(
                PlanTier(ticket_record.plan_tier.lower())
                if ticket_record.plan_tier
                else None
            ),
            product=ticket_record.product,
        )
    except Exception as e:
        logger.warning(
            f"Could not fully map ticket {ticket_id} to TicketInput: {e}. "
            "Proceeding with partial data."
        )
        ticket_input = TicketInput(
            subject=ticket_record.subject,
            body=ticket_record.body,
            ticket_id=ticket_record.ticket_id,
            account_id=ticket_record.account_id,
        )

    try:
        result = agent.triage(ticket_input)
        logger.info(
            f"Triage from-id success | "
            f"ticket_id={ticket_id} | {result.summary()}"
        )
        return result

    except TriageAgentError as e:
        logger.error(f"Triage agent error for ticket {ticket_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "TRIAGE_AGENT_ERROR",
                "error_message": str(e),
            },
        )


@router.get(
    "/triage/example",
    tags=["Ticket Triage"],
    summary="Get Example Triage Request",
    response_description="Example request payloads for the triage endpoint",
)
async def get_triage_example() -> dict[str, Any]:
    """
    Returns example request payloads for the `/triage` endpoint.

    Useful for testing and understanding the expected input format.
    """
    return {
        "description": "Example payloads for POST /api/v1/triage",
        "examples": {
            "minimal": {
                "subject": "Cannot log in to the dashboard",
                "body": (
                    "Getting a 401 error every time I try to log in. "
                    "This started this morning and affects all our users."
                ),
            },
            "enriched": {
                "subject": "SSO authentication broken — all users locked out",
                "body": (
                    "Our entire team cannot log in since 9am UTC. "
                    "SSO is returning 401 for every request. "
                    "We have 5,000 users affected and this is causing revenue loss."
                ),
                "account_id": "ACC-0001",
                "company": "Acme Corp",
                "plan_tier": "enterprise",
                "channel": "email",
                "product": "AuthGuard Pro",
            },
            "billing_dispute": {
                "subject": "Invoice incorrect — overcharged by $10,000",
                "body": (
                    "Our March invoice shows charges for 500 seats "
                    "but we only have 200 active users. "
                    "Please review and issue a credit note immediately."
                ),
                "plan_tier": "business",
                "channel": "portal",
            },
        },
    }