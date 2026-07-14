# ============================================================
# src/data/account_repository.py
# ============================================================
# Data access layer for accounts.json.
# Responsible for loading, caching, and querying account records.
# ============================================================

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

from src.config.settings import get_settings
from src.models.account_models import AccountRecord

logger = logging.getLogger(__name__)


class AccountRepository:
    """
    Repository for loading and querying account records from accounts.json.

    Usage:
        repo = AccountRepository()
        account = repo.get_by_id("ACC-0001")
    """

    def __init__(self, data_path: Optional[Path] = None) -> None:
        """
        Initialise and load all accounts into memory.

        Args:
            data_path: Override path to accounts.json.
        """
        self._settings = get_settings()
        self._path = data_path or self._settings.accounts_data_path
        self._accounts: dict[str, AccountRecord] = {}
        self._load()

    # ----------------------------------------------------------
    # Private
    # ----------------------------------------------------------

    def _load(self) -> None:
        """
        Load accounts.json and parse into AccountRecord objects.
        Uses account_id as the dict key for O(1) lookups.
        """
        if not self._path.exists():
            raise FileNotFoundError(
                f"Accounts data file not found: {self._path}"
            )

        logger.info(f"Loading accounts from {self._path}")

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
                account = AccountRecord(**record)
                self._accounts[account.account_id] = account
                loaded += 1
            except Exception as e:
                skipped += 1
                logger.warning(
                    f"Skipping account at index {idx} due to "
                    f"validation error: {e}"
                )

        logger.info(
            f"Accounts loaded: {loaded} valid, {skipped} skipped "
            f"(total in file: {len(raw_data)})"
        )

    # ----------------------------------------------------------
    # Public Query Methods
    # ----------------------------------------------------------

    def get_all(self) -> list[AccountRecord]:
        """Return all loaded account records."""
        return list(self._accounts.values())

    def get_by_id(self, account_id: str) -> Optional[AccountRecord]:
        """
        Retrieve a single account by account_id.

        Args:
            account_id: The account ID to look up.

        Returns:
            The matching AccountRecord or None if not found.
        """
        account = self._accounts.get(account_id)
        if account is None:
            logger.warning(f"Account not found: {account_id}")
        return account

    def get_by_company(self, company_name: str) -> Optional[AccountRecord]:
        """
        Find an account by company name (case-insensitive).

        Args:
            company_name: Company name to search.

        Returns:
            First matching AccountRecord or None.
        """
        company_lower = company_name.lower()
        for account in self._accounts.values():
            if account.company.lower() == company_lower:
                return account
        return None

    def get_by_health_status(self, status: str) -> list[AccountRecord]:
        """
        Return all accounts with a given health status.

        Args:
            status: Health status to filter by (e.g. 'at_risk').

        Returns:
            List of matching AccountRecord objects.
        """
        return [
            a for a in self._accounts.values()
            if (a.health_status or "").lower() == status.lower()
        ]

    def get_at_risk_accounts(self) -> list[AccountRecord]:
        """Return all accounts with health_status = at_risk or critical."""
        return [
            a for a in self._accounts.values()
            if (a.health_status or "").lower() in ("at_risk", "critical")
        ]

    def get_by_plan_tier(self, tier: str) -> list[AccountRecord]:
        """
        Return all accounts on a given plan tier.

        Args:
            tier: Plan tier to filter by (e.g. 'enterprise').

        Returns:
            List of matching AccountRecord objects.
        """
        return [
            a for a in self._accounts.values()
            if (a.plan_tier or "").lower() == tier.lower()
        ]

    def exists(self, account_id: str) -> bool:
        """
        Check if an account ID exists in the repository.

        Args:
            account_id: Account ID to check.

        Returns:
            True if the account exists, False otherwise.
        """
        return account_id in self._accounts

    @property
    def total_count(self) -> int:
        """Total number of loaded accounts."""
        return len(self._accounts)

    @property
    def all_account_ids(self) -> list[str]:
        """All account IDs in the repository."""
        return list(self._accounts.keys())


# ============================================================
# Singleton factory
# ============================================================

@lru_cache(maxsize=1)
def get_account_repository() -> AccountRepository:
    """
    Return a singleton AccountRepository instance.
    The JSON file is read only once per process.
    """
    return AccountRepository()


# ============================================================
# Quick self-test
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("AccountRepository — Self Test")
    print("=" * 60)

    repo = get_account_repository()

    print(f"\nTotal accounts loaded : {repo.total_count}")
    print(f"All account IDs       : {repo.all_account_ids[:5]} ...")

    if repo.all_account_ids:
        sample_id = repo.all_account_ids[0]
        account = repo.get_by_id(sample_id)
        if account:
            print(f"\nSample account:")
            print(f"  ID             : {account.account_id}")
            print(f"  Company        : {account.company}")
            print(f"  TAM            : {account.tam}")
            print(f"  Plan           : {account.plan_tier}")
            print(f"  ARR            : {account.arr_formatted}")
            print(f"  Health         : {account.health_status}")
            print(f"  Usage Trend    : {account.usage_trend}")
            print(f"  NPS            : {account.nps_score}")
            print(f"  Days to Renewal: {account.days_until_renewal}")

    at_risk = repo.get_at_risk_accounts()
    print(f"\nAt-risk accounts      : {len(at_risk)}")

    missing = repo.get_by_id("ACC-DOES-NOT-EXIST")
    print(f"Missing account lookup: {missing} (expected None)")

    print("\n" + "=" * 60)
    print("✅ AccountRepository self-test complete")
    print("=" * 60)