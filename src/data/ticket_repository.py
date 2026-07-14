# ============================================================
# src/data/ticket_repository.py
# ============================================================
# Data access layer for tickets.json.
# Responsible for loading, caching, and querying ticket records.
# No business logic lives here — only data access.
# ============================================================

import json
import logging
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Optional

from src.config.settings import get_settings
from src.models.account_models import TicketRecord

logger = logging.getLogger(__name__)


class TicketRepository:
    """
    Repository for loading and querying ticket records from tickets.json.

    Implements a simple in-memory cache — the file is read once
    at construction time and held in memory for the process lifetime.

    Usage:
        repo = TicketRepository()
        tickets = repo.get_by_account("ACC-0001", days=90)
    """

    def __init__(self, data_path: Optional[Path] = None) -> None:
        """
        Initialise the repository and load all tickets into memory.

        Args:
            data_path: Override path to tickets.json.
                       Defaults to settings.tickets_data_path.
        """
        self._settings = get_settings()
        self._path = data_path or self._settings.tickets_data_path
        self._tickets: list[TicketRecord] = []
        self._load()

    # ----------------------------------------------------------
    # Private
    # ----------------------------------------------------------

    def _load(self) -> None:
        """
        Load tickets.json from disk and parse into TicketRecord objects.
        Logs a warning for any record that fails validation.
        """
        if not self._path.exists():
            raise FileNotFoundError(
                f"Tickets data file not found: {self._path}"
            )

        logger.info(f"Loading tickets from {self._path}")

        with open(self._path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        if not isinstance(raw_data, list):
            raise ValueError(
                f"Expected a JSON array in {self._path}, "
                f"got {type(raw_data).__name__}"
            )

        loaded, skipped = 0, 0
        for idx, record in enumerate(raw_data):
            try:
                self._tickets.append(TicketRecord(**record))
                loaded += 1
            except Exception as e:
                skipped += 1
                logger.warning(
                    f"Skipping ticket at index {idx} due to "
                    f"validation error: {e}"
                )

        logger.info(
            f"Tickets loaded: {loaded} valid, {skipped} skipped "
            f"(total in file: {len(raw_data)})"
        )

    # ----------------------------------------------------------
    # Public Query Methods
    # ----------------------------------------------------------

    def get_all(self) -> list[TicketRecord]:
        """Return all loaded ticket records."""
        return list(self._tickets)

    def get_by_id(self, ticket_id: str) -> Optional[TicketRecord]:
        """
        Find a single ticket by its ticket_id.

        Args:
            ticket_id: The ticket ID to look up (e.g. 'TKT-0001').

        Returns:
            The matching TicketRecord or None if not found.
        """
        for ticket in self._tickets:
            if ticket.ticket_id == ticket_id:
                return ticket
        logger.debug(f"Ticket not found: {ticket_id}")
        return None

    def get_by_account(
        self,
        account_id: str,
        days: Optional[int] = None,
    ) -> list[TicketRecord]:
        """
        Return all tickets for a given account, optionally filtered
        to the last N days based on created_at.

        Tickets are returned sorted by created_at descending
        (most recent first) as required by Task 2.

        Args:
            account_id: The account ID to filter by.
            days: If provided, only return tickets created within
                  the last N days. Default is None (all tickets).

        Returns:
            Sorted list of matching TicketRecord objects.
        """
        results = [
            t for t in self._tickets
            if t.account_id == account_id
        ]

        if days is not None:
            cutoff = datetime.now(tz=timezone.utc) - timedelta(days=days)
            filtered = []
            for ticket in results:
                parsed = ticket.created_at_parsed
                if parsed is None:
                    # Include tickets with unparseable dates to avoid
                    # silently dropping data
                    filtered.append(ticket)
                    continue
                # Make parsed timezone-aware if naive
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                if parsed >= cutoff:
                    filtered.append(ticket)
            results = filtered

        # Sort by created_at descending (most recent first)
        results.sort(
            key=lambda t: t.created_at_parsed or datetime.min.replace(tzinfo=timezone.utc),
            reverse=True,
        )

        logger.debug(
            f"get_by_account(account_id={account_id}, days={days}) "
            f"→ {len(results)} tickets"
        )
        return results

    def get_open_by_account(self, account_id: str) -> list[TicketRecord]:
        """
        Return only open/in-progress tickets for a given account.

        Args:
            account_id: The account ID to filter by.

        Returns:
            List of open TicketRecord objects.
        """
        return [
            t for t in self.get_by_account(account_id)
            if t.is_open
        ]

    def get_p1_by_account(
        self,
        account_id: str,
        days: Optional[int] = 30,
    ) -> list[TicketRecord]:
        """
        Return P1 tickets for a given account within a time window.

        Args:
            account_id: The account ID to filter by.
            days: Look-back window in days. Default 30.

        Returns:
            List of P1 TicketRecord objects.
        """
        return [
            t for t in self.get_by_account(account_id, days=days)
            if t.is_critical
        ]

    def count_by_account(self, account_id: str) -> dict[str, int]:
        """
        Return ticket counts by status for a given account.

        Args:
            account_id: The account ID to count tickets for.

        Returns:
            Dict mapping status → count.
        """
        tickets = self.get_by_account(account_id)
        counts: dict[str, int] = {}
        for ticket in tickets:
            status = ticket.status or "unknown"
            counts[status] = counts.get(status, 0) + 1
        return counts

    def search_by_subject(self, query: str) -> list[TicketRecord]:
        """
        Simple case-insensitive substring search on ticket subjects.

        Args:
            query: Search string.

        Returns:
            List of matching TicketRecord objects.
        """
        query_lower = query.lower()
        return [
            t for t in self._tickets
            if query_lower in (t.subject or "").lower()
        ]

    @property
    def total_count(self) -> int:
        """Total number of loaded tickets."""
        return len(self._tickets)

    @property
    def unique_account_ids(self) -> list[str]:
        """All unique account IDs present in the ticket data."""
        return list({t.account_id for t in self._tickets if t.account_id})


# ============================================================
# Singleton factory
# ============================================================

@lru_cache(maxsize=1)
def get_ticket_repository() -> TicketRepository:
    """
    Return a singleton TicketRepository instance.
    The JSON file is read only once per process.
    """
    return TicketRepository()


# ============================================================
# Quick self-test
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TicketRepository — Self Test")
    print("=" * 60)

    repo = get_ticket_repository()

    print(f"\nTotal tickets loaded : {repo.total_count}")
    print(f"Unique accounts      : {len(repo.unique_account_ids)}")

    if repo.unique_account_ids:
        sample_id = repo.unique_account_ids[0]
        tickets_90d = repo.get_by_account(sample_id, days=90)
        open_tickets = repo.get_open_by_account(sample_id)
        p1_tickets   = repo.get_p1_by_account(sample_id)
        counts       = repo.count_by_account(sample_id)

        print(f"\nSample account       : {sample_id}")
        print(f"  Tickets (90d)      : {len(tickets_90d)}")
        print(f"  Open tickets       : {len(open_tickets)}")
        print(f"  P1 tickets (30d)   : {len(p1_tickets)}")
        print(f"  Status counts      : {counts}")

        if tickets_90d:
            print(f"\nMost recent ticket   : {tickets_90d[0].short_summary()}")

    print("\n" + "=" * 60)
    print("✅ TicketRepository self-test complete")
    print("=" * 60)