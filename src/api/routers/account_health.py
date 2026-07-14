# ============================================================
# src/api/routers/account_health.py
# ============================================================
# FastAPI router for Task 2 — Account Health endpoint.
#
# Endpoints:
#   POST /api/v1/account-health          — Analyse account health
#   GET  /api/v1/account-health/accounts — List all account IDs
#   GET  /api/v1/account-health/example  — Return example payload
# ============================================================

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from src.agents.account_health_agent import (
    AccountHealthAgent,
    AccountHealthAgentError,
)
from src.config.settings import Settings, get_settings
from src.data.account_repository import AccountRepository, get_account_repository
from src.data.ticket_repository import TicketRepository, get_ticket_repository
from src.models.account_models import (
    AccountHealthRequest,
    AccountHealthResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# ============================================================
# Dependency Injection
# ============================================================

def get_account_health_agent(
    settings: Settings = Depends(get_settings),
    account_repo: AccountRepository = Depends(get_account_repository),
    ticket_repo: TicketRepository = Depends(get_ticket_repository),
) -> AccountHealthAgent:
    """
    FastAPI dependency that returns a configured AccountHealthAgent.
    Injects repositories and settings.
    """

    return AccountHealthAgent(
        account_repo=account_repo,
        ticket_repo=ticket_repo,
        settings=settings,
    )


# ============================================================
# Endpoints
# ============================================================

@router.post(
    "/account-health",
    response_model=AccountHealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyse Account Health",
    response_description="Structured account health report with risks, escalations, and talking points",
)
async def analyse_account_health(
    request: AccountHealthRequest,
    agent: AccountHealthAgent = Depends(get_account_health_agent),
) -> AccountHealthResponse:
    """
    Generate a comprehensive account health report for a TAM.

    ## What this endpoint does
    1. **Loads** the account record from `accounts.json`
    2. **Loads** the last N days of tickets from `tickets.json` (sorted by date)
    3. **Chain 1**: Generates a 3–5 sentence executive summary
    4. **Chain 2**: Identifies open risks and escalation signals with verbatim quotes
    5. **Chain 3**: Generates prioritised TAM talking points

    ## Input
    ```json
    {
        "account_id": "ACC-0001",
        "analysis_window_days": 90
    }
    ```

    ## Output
    Fully structured JSON including:
    - Executive summary (3–5 sentences)
    - Open risks with verbatim ticket quotes
    - Escalation signals with recommended actions
    - Churn risk assessment
    - Prioritised TAM talking points

    ## Notes
    - All findings are grounded in verbatim quotes from ticket bodies
    - Tickets are sorted by `created_at` descending before analysis
    - All LLM calls use `temperature=0` for deterministic output
    - Uses prompt chaining (3 sequential LLM calls)
    """
    logger.info(
        f"POST /account-health | "
        f"account_id={request.account_id} | "
        f"window={request.analysis_window_days}d"
    )

    try:
        result = agent.analyse(
            account_id=request.account_id,
            analysis_window_days=request.analysis_window_days,
        )

        logger.info(
            f"Account health success | {result.summary_line()}"
        )
        return result

    except AccountHealthAgentError as e:
        error_str = str(e)
        logger.error(f"Account health agent error: {error_str}")

        # Distinguish between not found and other errors
        if "not found" in error_str.lower():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error_code": "ACCOUNT_NOT_FOUND",
                    "error_message": error_str,
                    "account_id": request.account_id,
                },
            )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "ACCOUNT_HEALTH_AGENT_ERROR",
                "error_message": error_str,
                "account_id": request.account_id,
            },
        )

    except Exception as e:
        logger.error(
            f"Unexpected error in account health endpoint: "
            f"{type(e).__name__}: {e}",
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error_code": "INTERNAL_ERROR",
                "error_message": (
                    "An unexpected error occurred during account health analysis."
                ),
                "account_id": request.account_id,
            },
        )


@router.get(
    "/account-health/accounts",
    tags=["Account Health"],
    summary="List All Account IDs",
    response_description="List of all available account IDs and basic info",
)
async def list_accounts(
    account_repo: AccountRepository = Depends(get_account_repository),
) -> dict[str, Any]:
    """
    Return all available account IDs with basic metadata.

    Useful for discovering valid account IDs before calling
    the `/account-health` endpoint.
    """
    accounts = account_repo.get_all()

    return {
        "total_accounts": len(accounts),
        "accounts": [
            {
                "account_id": a.account_id,
                "company": a.company,
                "plan_tier": a.plan_tier,
                "health_status": a.health_status,
                "arr_usd": a.arr_usd,
                "tam": a.tam,
            }
            for a in accounts
        ],
    }


@router.get(
    "/account-health/accounts/{account_id}",
    tags=["Account Health"],
    summary="Get Account Summary",
    response_description="Basic account metadata without full health analysis",
)
async def get_account_summary(
    account_id: str,
    account_repo: AccountRepository = Depends(get_account_repository),
    ticket_repo: TicketRepository = Depends(get_ticket_repository),
) -> dict[str, Any]:
    """
    Return basic account metadata and ticket statistics.

    Lightweight alternative to the full `/account-health` endpoint.
    Does not make any LLM calls.
    """
    account = account_repo.get_by_id(account_id)

    if account is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error_code": "ACCOUNT_NOT_FOUND",
                "error_message": (
                    f"Account '{account_id}' not found. "
                    "Use GET /api/v1/account-health/accounts to list valid IDs."
                ),
            },
        )

    # Load ticket statistics
    tickets_90d  = ticket_repo.get_by_account(account_id, days=90)
    open_tickets = ticket_repo.get_open_by_account(account_id)
    p1_tickets   = ticket_repo.get_p1_by_account(account_id, days=30)
    status_counts = ticket_repo.count_by_account(account_id)

    return {
        "account_id": account.account_id,
        "company": account.company,
        "tam": account.tam,
        "plan_tier": account.plan_tier,
        "arr_usd": account.arr_usd,
        "health_status": account.health_status,
        "usage_trend": account.usage_trend,
        "nps_score": account.nps_score,
        "renewal_date": account.renewal_date,
        "days_until_renewal": account.days_until_renewal,
        "region": account.region,
        "industry": account.industry,
        "products": account.products,
        "integrations_active": account.integrations_active,
        "escalation_notes": account.escalation_notes,
        "ticket_statistics": {
            "tickets_last_90_days": len(tickets_90d),
            "open_tickets": len(open_tickets),
            "p1_tickets_last_30_days": len(p1_tickets),
            "status_breakdown": status_counts,
        },
    }


@router.get(
    "/account-health/example",
    tags=["Account Health"],
    summary="Get Example Account Health Request",
    response_description="Example request payload for the account health endpoint",
)
async def get_account_health_example(
    account_repo: AccountRepository = Depends(get_account_repository),
) -> dict[str, Any]:
    """
    Returns an example request payload for the `/account-health` endpoint.

    Also shows the first available account ID from the loaded data
    so you can immediately test the endpoint.
    """
    available_ids = account_repo.all_account_ids[:3]

    return {
        "description": "Example payload for POST /api/v1/account-health",
        "example_request": {
            "account_id": available_ids[0] if available_ids else "ACC-0001",
            "analysis_window_days": 90,
        },
        "available_account_ids_sample": available_ids,
        "notes": {
            "account_id": "Must exist in accounts.json",
            "analysis_window_days": "Number of days of ticket history (1-365, default 90)",
        },
    }