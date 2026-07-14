# ============================================================
# eval/test_cases_task2.py
# ============================================================
# Test cases for Task 2 — TAM Account Health Summarizer.
#
# Contains 8 test cases covering:
#   - Normal cases (healthy, at-risk, critical accounts)
#   - Adversarial cases:
#       * Missing account (account ID does not exist)
#       * Account with zero tickets in window
#       * Account with only P1 tickets (extreme case)
#       * Account near renewal with churn signals
#
# Each test case defines:
#   - Input account_id and analysis window
#   - Expected output signals for rule checks
#   - Adversarial flag and description
#
# All test cases are run by eval/run_eval.py
# ============================================================

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from src.agents.account_health_agent import (
    AccountHealthAgent,
    AccountHealthAgentError,
)
from src.config.settings import get_settings
from src.data.account_repository import get_account_repository
from src.data.ticket_repository import get_ticket_repository
from eval.evaluator import CompositeEvaluator, EvalResult

logger = logging.getLogger(__name__)


# ============================================================
# Test Case Definition
# ============================================================

@dataclass
class AccountHealthTestCase:
    """
    Definition of a single account health test case.

    Attributes:
        test_id              : Unique identifier (e.g. 'TC2-001').
        test_name            : Human-readable name.
        account_id           : Account ID to analyse.
        analysis_window_days : Days of ticket history to include.
        expect_escalation    : Whether escalation signals are expected.
        expect_churn_risk    : Expected churn risk level (optional).
        expect_risks         : Whether open risks are expected.
        expect_min_tickets   : Minimum tickets expected in window.
        is_adversarial       : Whether this is an adversarial case.
        adversarial_type     : Type of adversarial case if applicable.
        expect_error         : Whether we expect the agent to raise an error.
        expected_error_type  : Expected error class name if error expected.
        description          : What this test case is verifying.
    """
    test_id: str
    test_name: str
    account_id: str
    analysis_window_days: int = 90
    expect_escalation: bool = False
    expect_churn_risk: Optional[str] = None
    expect_risks: bool = False
    expect_min_tickets: int = 0
    is_adversarial: bool = False
    adversarial_type: Optional[str] = None
    expect_error: bool = False
    expected_error_type: Optional[str] = None
    description: str = ""


# ============================================================
# Dynamic Account ID Resolution
# ============================================================

def _resolve_account_ids() -> dict[str, str]:
    """
    Load the account repository and resolve account IDs dynamically
    based on health_status fields.

    This ensures test cases work with any version of accounts.json
    without hardcoding specific IDs.

    Returns:
        Dict mapping role → account_id.
        Keys: 'at_risk', 'critical', 'healthy', 'any', 'first', 'second'
    """
    try:
        repo     = get_account_repository()
        accounts = repo.get_all()

        resolved: dict[str, str] = {}

        # Find accounts by health status
        at_risk_accounts  = [
            a for a in accounts
            if (a.health_status or "").lower() == "at_risk"
        ]
        critical_accounts = [
            a for a in accounts
            if (a.health_status or "").lower() == "critical"
        ]
        healthy_accounts  = [
            a for a in accounts
            if (a.health_status or "").lower() == "healthy"
        ]

        # Assign with fallbacks
        resolved["at_risk"]  = (
            at_risk_accounts[0].account_id
            if at_risk_accounts
            else accounts[0].account_id
        )
        resolved["critical"] = (
            critical_accounts[0].account_id
            if critical_accounts
            else accounts[1].account_id if len(accounts) > 1
            else accounts[0].account_id
        )
        resolved["healthy"]  = (
            healthy_accounts[0].account_id
            if healthy_accounts
            else accounts[2].account_id if len(accounts) > 2
            else accounts[0].account_id
        )

        # Find account with most P1 tickets
        ticket_repo = get_ticket_repository()
        p1_counts   = {}
        for account in accounts:
            p1_tickets = ticket_repo.get_p1_by_account(
                account.account_id, days=30
            )
            p1_counts[account.account_id] = len(p1_tickets)

        most_p1_id = max(p1_counts, key=p1_counts.get) if p1_counts else accounts[0].account_id
        resolved["most_p1"] = most_p1_id

        # Find account near renewal (if any)
        near_renewal = [
            a for a in accounts
            if a.days_until_renewal is not None
            and 0 < a.days_until_renewal <= 60
        ]
        resolved["near_renewal"] = (
            near_renewal[0].account_id
            if near_renewal
            else accounts[3].account_id if len(accounts) > 3
            else accounts[0].account_id
        )

        # Find account with most open tickets
        open_counts = {}
        for account in accounts:
            open_tickets = ticket_repo.get_open_by_account(account.account_id)
            open_counts[account.account_id] = len(open_tickets)

        most_open_id = max(open_counts, key=open_counts.get) if open_counts else accounts[0].account_id
        resolved["most_open"] = most_open_id

        # General fallbacks
        resolved["first"]  = accounts[0].account_id
        resolved["second"] = accounts[1].account_id if len(accounts) > 1 else accounts[0].account_id
        resolved["third"]  = accounts[2].account_id if len(accounts) > 2 else accounts[0].account_id
        resolved["any"]    = accounts[0].account_id

        logger.info(
            f"Resolved account IDs: "
            f"at_risk={resolved['at_risk']} | "
            f"critical={resolved['critical']} | "
            f"healthy={resolved['healthy']} | "
            f"most_p1={resolved['most_p1']} | "
            f"near_renewal={resolved['near_renewal']}"
        )

        return resolved

    except Exception as e:
        logger.warning(
            f"Could not resolve account IDs dynamically: {e}. "
            "Using placeholder IDs."
        )
        return {
            "at_risk": "ACC-0001",
            "critical": "ACC-0002",
            "healthy": "ACC-0003",
            "most_p1": "ACC-0004",
            "near_renewal": "ACC-0005",
            "most_open": "ACC-0006",
            "first": "ACC-0001",
            "second": "ACC-0002",
            "third": "ACC-0003",
            "any": "ACC-0001",
        }


def build_test_cases() -> list[AccountHealthTestCase]:
    """
    Dynamically build the test case list using resolved account IDs.

    Called once at module level — resolves IDs from the actual
    accounts.json data so test cases always use valid IDs.

    Returns:
        List of AccountHealthTestCase objects.
    """
    ids = _resolve_account_ids()

    return [

        # ----------------------------------------------------------
        # TC2-001: At-risk account — full 90-day window
        # Core case: account with health_status=at_risk
        # ----------------------------------------------------------
        AccountHealthTestCase(
            test_id="TC2-001",
            test_name="At-Risk Account — Full 90-Day Analysis",
            account_id=ids["at_risk"],
            analysis_window_days=90,
            expect_escalation=False,   # Flexible — depends on data
            expect_churn_risk=None,    # Flexible
            expect_risks=True,         # At-risk account should have risks
            expect_min_tickets=0,      # Flexible — depends on data
            is_adversarial=False,
            description=(
                "Standard analysis of an account flagged as at_risk "
                "in accounts.json. Verifies that risks are identified, "
                "executive summary is substantive, and talking points "
                "are generated for the TAM."
            ),
        ),

        # ----------------------------------------------------------
        # TC2-002: Critical account — 90-day window
        # High-stakes case: account in critical health
        # ----------------------------------------------------------
        AccountHealthTestCase(
            test_id="TC2-002",
            test_name="Critical Account — Escalation Expected",
            account_id=ids["critical"],
            analysis_window_days=90,
            expect_escalation=True,    # Critical accounts should escalate
            expect_churn_risk=None,    # Likely high/very_high
            expect_risks=True,
            expect_min_tickets=0,
            is_adversarial=False,
            description=(
                "Analysis of an account in critical health status. "
                "Verifies that escalation signals are detected, "
                "churn risk is elevated, and the executive summary "
                "reflects the severity of the situation."
            ),
        ),

        # ----------------------------------------------------------
        # TC2-003: Healthy account — baseline case
        # Verifies the agent handles positive accounts correctly
        # ----------------------------------------------------------
        AccountHealthTestCase(
            test_id="TC2-003",
            test_name="Healthy Account — Baseline Analysis",
            account_id=ids["healthy"],
            analysis_window_days=90,
            expect_escalation=False,
            expect_churn_risk=None,    # Likely low/medium
            expect_risks=False,        # Healthy account may have no risks
            expect_min_tickets=0,
            is_adversarial=False,
            description=(
                "Analysis of a healthy account. Verifies that the agent "
                "does not over-report risks for accounts that are in "
                "good standing. Executive summary should reflect positive "
                "health signals."
            ),
        ),

        # ----------------------------------------------------------
        # TC2-004: Account with most P1 tickets — 30-day window
        # Tests short analysis window and P1-heavy account
        # ----------------------------------------------------------
        AccountHealthTestCase(
            test_id="TC2-004",
            test_name="P1-Heavy Account — 30-Day Window",
            account_id=ids["most_p1"],
            analysis_window_days=30,
            expect_escalation=True,    # P1-heavy = likely escalation
            expect_churn_risk=None,
            expect_risks=True,
            expect_min_tickets=0,
            is_adversarial=False,
            description=(
                "Analysis of the account with the most P1 tickets in the "
                "last 30 days, using a 30-day analysis window. "
                "Verifies that the agent correctly identifies P1 tickets "
                "as escalation signals and captures verbatim quotes."
            ),
        ),

        # ----------------------------------------------------------
        # TC2-005: Account near renewal — 60-day window
        # Tests renewal risk detection
        # ----------------------------------------------------------
        AccountHealthTestCase(
            test_id="TC2-005",
            test_name="Near-Renewal Account — 60-Day Window",
            account_id=ids["near_renewal"],
            analysis_window_days=60,
            expect_escalation=False,   # Flexible
            expect_churn_risk=None,    # Depends on account health
            expect_risks=False,        # Flexible
            expect_min_tickets=0,
            is_adversarial=False,
            description=(
                "Analysis of an account with an upcoming renewal date "
                "within 60 days. Verifies that the agent identifies "
                "renewal proximity as a talking point and includes "
                "renewal-related context in the executive summary."
            ),
        ),

        # ----------------------------------------------------------
        # TC2-006: ADVERSARIAL — Missing account
        # Account ID does not exist in accounts.json
        # ----------------------------------------------------------
        AccountHealthTestCase(
            test_id="TC2-006",
            test_name="ADVERSARIAL: Missing Account ID",
            account_id="ACC-DOES-NOT-EXIST-99999",
            analysis_window_days=90,
            expect_error=True,
            expected_error_type="AccountHealthAgentError",
            is_adversarial=True,
            adversarial_type="missing_account",
            description=(
                "Passes a completely invalid account ID that does not "
                "exist in accounts.json. Verifies that the agent raises "
                "AccountHealthAgentError gracefully and does not crash "
                "or return partial data."
            ),
        ),

        # ----------------------------------------------------------
        # TC2-007: ADVERSARIAL — Account with very short window
        # 1-day window may return zero tickets
        # ----------------------------------------------------------
        AccountHealthTestCase(
            test_id="TC2-007",
            test_name="ADVERSARIAL: Minimal Analysis Window (1 Day)",
            account_id=ids["first"],
            analysis_window_days=1,
            expect_escalation=False,
            expect_churn_risk=None,
            expect_risks=False,        # Likely no tickets in 1 day
            expect_min_tickets=0,
            is_adversarial=True,
            adversarial_type="minimal_window",
            description=(
                "Uses an extreme 1-day analysis window which will likely "
                "return zero tickets. Verifies that the agent handles "
                "zero-ticket accounts gracefully, still produces an "
                "executive summary based on account metadata alone, "
                "and does not crash or produce empty output."
            ),
        ),

        # ----------------------------------------------------------
        # TC2-008: ADVERSARIAL — Account with most open tickets
        # Stress test: maximum ticket volume
        # ----------------------------------------------------------
        AccountHealthTestCase(
            test_id="TC2-008",
            test_name="ADVERSARIAL: High Ticket Volume Account",
            account_id=ids["most_open"],
            analysis_window_days=90,
            expect_escalation=False,   # Flexible
            expect_churn_risk=None,
            expect_risks=True,         # Many open tickets = risks
            expect_min_tickets=0,
            is_adversarial=True,
            adversarial_type="high_ticket_volume",
            description=(
                "Analysis of the account with the most open tickets. "
                "Stress tests the prompt chaining with a large amount "
                "of ticket data. Verifies that the agent handles "
                "high-volume data correctly and still produces coherent, "
                "grounded output without token limit failures."
            ),
        ),
    ]


# Build test cases at module level
ACCOUNT_HEALTH_TEST_CASES: list[AccountHealthTestCase] = build_test_cases()


# ============================================================
# Test Runner
# ============================================================

class Task2TestRunner:
    """
    Runs all Task 2 test cases and returns EvalResult objects.

    Handles both expected-success and expected-error cases.

    Usage:
        runner = Task2TestRunner()
        results = runner.run_all()
    """

    def __init__(self) -> None:
        self._settings  = get_settings()
        self._agent     = AccountHealthAgent()
        self._evaluator = CompositeEvaluator()

    def run_all(
        self,
        test_cases: Optional[list[AccountHealthTestCase]] = None,
    ) -> list[EvalResult]:
        """
        Run all test cases and return evaluation results.

        Args:
            test_cases: Override list. Defaults to ACCOUNT_HEALTH_TEST_CASES.

        Returns:
            List of EvalResult objects.
        """
        cases   = test_cases or ACCOUNT_HEALTH_TEST_CASES
        results = []

        logger.info(
            f"Task2TestRunner: running {len(cases)} test cases"
        )

        for case in cases:
            result = self.run_one(case)
            results.append(result)

            icon = "✅ PASS" if result.passed else "❌ FAIL"
            logger.info(
                f"{icon} | {case.test_id} | "
                f"score={result.composite_score:.3f} | "
                f"{case.test_name}"
            )

        passed = sum(1 for r in results if r.passed)
        logger.info(
            f"Task2 complete: {passed}/{len(cases)} passed"
        )

        return results

    def run_one(self, case: AccountHealthTestCase) -> EvalResult:
        """
        Run a single test case.

        Handles two scenarios:
        1. expect_error=True  → agent must raise exception to pass
        2. expect_error=False → agent must return valid response to pass

        Args:
            case: The AccountHealthTestCase to run.

        Returns:
            EvalResult with full evaluation.
        """
        logger.info(
            f"Running {case.test_id}: {case.test_name}"
            + (" [ADVERSARIAL]" if case.is_adversarial else "")
            + (" [EXPECT ERROR]" if case.expect_error else "")
        )

        start = time.time()

        # ── Case: we EXPECT an error ──────────────────────────
        if case.expect_error:
            return self._run_expected_error_case(case, start)

        # ── Case: we expect a valid response ─────────────────
        return self._run_expected_success_case(case, start)

    # ----------------------------------------------------------
    # Case Runners
    # ----------------------------------------------------------

    def _run_expected_success_case(
        self,
        case: AccountHealthTestCase,
        start: float,
    ) -> EvalResult:
        """
        Run a test case that should succeed and produce a response.

        Args:
            case  : The test case.
            start : Start time for duration calculation.

        Returns:
            EvalResult.
        """
        try:
            response = self._agent.analyse(
                account_id=case.account_id,
                analysis_window_days=case.analysis_window_days,
            )
            duration = time.time() - start

            # Count actual tickets in window for the rule check
            ticket_repo     = get_ticket_repository()
            tickets_in_window = len(
                ticket_repo.get_by_account(
                    case.account_id,
                    days=case.analysis_window_days,
                )
            )

            result = self._evaluator.evaluate_account_health(
                test_id=case.test_id,
                test_name=case.test_name,
                response=response,
                tickets_in_window=tickets_in_window,
                expect_escalation=case.expect_escalation,
                expect_churn_risk=case.expect_churn_risk,
                duration=duration,
            )

            return result

        except AccountHealthAgentError as e:
            duration = time.time() - start
            logger.error(
                f"Unexpected AccountHealthAgentError on {case.test_id}: {e}"
            )
            return self._build_error_result(case, str(e), duration)

        except Exception as e:
            duration = time.time() - start
            logger.error(
                f"Unexpected error on {case.test_id}: "
                f"{type(e).__name__}: {e}",
                exc_info=True,
            )
            return self._build_error_result(case, str(e), duration)

    def _run_expected_error_case(
        self,
        case: AccountHealthTestCase,
        start: float,
    ) -> EvalResult:
        """
        Run a test case that is EXPECTED to raise an error.

        The test PASSES if the agent raises the expected error type.
        The test FAILS if the agent succeeds or raises a different error.

        Args:
            case  : The test case.
            start : Start time for duration calculation.

        Returns:
            EvalResult.
        """
        try:
            # This should raise an exception
            self._agent.analyse(
                account_id=case.account_id,
                analysis_window_days=case.analysis_window_days,
            )

            # If we get here — the agent DIDN'T raise. Test FAILS.
            duration = time.time() - start
            logger.warning(
                f"{case.test_id}: Expected error but agent succeeded. "
                f"account_id={case.account_id}"
            )
            return EvalResult(
                test_id=case.test_id,
                test_name=case.test_name,
                task="task2",
                input_summary=(
                    f"Account: {case.account_id} "
                    f"[expected {case.expected_error_type}]"
                ),
                passed=False,
                composite_score=0.0,
                rule_checks=[],
                llm_judge=None,
                output_summary=(
                    f"FAIL: Expected {case.expected_error_type} "
                    "but agent returned a response."
                ),
                error=(
                    f"Expected exception {case.expected_error_type} "
                    "was not raised."
                ),
                duration_seconds=round(duration, 2),
            )

        except AccountHealthAgentError as e:
            duration = time.time() - start
            expected_raised = (
                case.expected_error_type == "AccountHealthAgentError"
            )

            if expected_raised:
                logger.info(
                    f"{case.test_id}: Correctly raised "
                    f"AccountHealthAgentError: {str(e)[:80]}"
                )
                return EvalResult(
                    test_id=case.test_id,
                    test_name=case.test_name,
                    task="task2",
                    input_summary=(
                        f"Account: {case.account_id} "
                        f"[expected {case.expected_error_type}]"
                    ),
                    passed=True,
                    composite_score=1.0,
                    rule_checks=[],
                    llm_judge=None,
                    output_summary=(
                        f"PASS: Correctly raised "
                        f"AccountHealthAgentError as expected."
                    ),
                    duration_seconds=round(duration, 2),
                )
            else:
                return self._build_error_result(case, str(e), duration)

        except Exception as e:
            duration = time.time() - start
            error_type = type(e).__name__
            expected    = case.expected_error_type

            if error_type == expected:
                return EvalResult(
                    test_id=case.test_id,
                    test_name=case.test_name,
                    task="task2",
                    input_summary=f"Account: {case.account_id}",
                    passed=True,
                    composite_score=1.0,
                    rule_checks=[],
                    llm_judge=None,
                    output_summary=f"PASS: Correctly raised {error_type}.",
                    duration_seconds=round(duration, 2),
                )

            logger.error(
                f"Wrong error type on {case.test_id}: "
                f"expected={expected} got={error_type}: {e}"
            )
            return self._build_error_result(case, str(e), duration)

    # ----------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------

    def _build_error_result(
        self,
        case: AccountHealthTestCase,
        error_message: str,
        duration: float,
    ) -> EvalResult:
        """
        Build a failed EvalResult when an unexpected error occurs.

        Args:
            case         : The test case that failed.
            error_message: The error message.
            duration     : Time elapsed before failure.

        Returns:
            EvalResult with passed=False and error set.
        """
        return EvalResult(
            test_id=case.test_id,
            test_name=case.test_name,
            task="task2",
            input_summary=(
                f"Account: {case.account_id} "
                f"(window={case.analysis_window_days}d)"
            ),
            passed=False,
            composite_score=0.0,
            rule_checks=[],
            llm_judge=None,
            output_summary="Agent raised an unexpected exception",
            error=error_message,
            duration_seconds=round(duration, 2),
        )


# ============================================================
# Coverage Report Helper
# ============================================================

def build_task2_coverage(
    results: list[EvalResult],
) -> dict:
    """
    Build a coverage summary for Task 2 test results.

    Covers:
    - Account health statuses tested
    - Adversarial case types tested
    - Error handling coverage
    - Rule check coverage
    - Pass rate by case type

    Args:
        results: List of EvalResult from Task2TestRunner.

    Returns:
        Coverage dict for inclusion in EvalReport.
    """
    total       = len(results)
    passed      = sum(1 for r in results if r.passed)
    adversarial = [r for r in results if "ADVERSARIAL" in r.test_name]
    standard    = [r for r in results if "ADVERSARIAL" not in r.test_name]

    adv_passed  = sum(1 for r in adversarial if r.passed)
    std_passed  = sum(1 for r in standard if r.passed)

    # Collect all rule names that were checked
    all_rules = set()
    for result in results:
        for check in result.rule_checks:
            all_rules.add(check.rule_name)

    # Rules that passed at least once
    passing_rules = set()
    for result in results:
        for check in result.rule_checks:
            if check.passed:
                passing_rules.add(check.rule_name)

    # Error handling cases
    error_cases = [
        tc for tc in ACCOUNT_HEALTH_TEST_CASES
        if tc.expect_error
    ]
    error_results = [
        r for r in results
        if any(
            tc.test_id == r.test_id
            for tc in error_cases
        )
    ]
    error_passed = sum(1 for r in error_results if r.passed)

    return {
        "task": "task2_account_health",
        "total_cases": total,
        "standard_cases": {
            "count": len(standard),
            "passed": std_passed,
            "pass_rate": (
                f"{std_passed/len(standard):.1%}"
                if standard else "N/A"
            ),
        },
        "adversarial_cases": {
            "count": len(adversarial),
            "passed": adv_passed,
            "pass_rate": (
                f"{adv_passed/len(adversarial):.1%}"
                if adversarial else "N/A"
            ),
        },
        "error_handling_cases": {
            "count": len(error_cases),
            "passed": error_passed,
            "pass_rate": (
                f"{error_passed/len(error_cases):.1%}"
                if error_cases else "N/A"
            ),
        },
        "rule_coverage": {
            "total_rules_checked": len(all_rules),
            "rules_passing_at_least_once": len(passing_rules),
            "rules_checked": sorted(list(all_rules)),
        },
        "analysis_windows_tested": list({
            tc.analysis_window_days
            for tc in ACCOUNT_HEALTH_TEST_CASES
        }),
        "adversarial_types_tested": list({
            tc.adversarial_type
            for tc in ACCOUNT_HEALTH_TEST_CASES
            if tc.adversarial_type
        }),
    }


# ============================================================
# Quick self-test (offline — no LLM calls)
# ============================================================

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("Task 2 Test Cases — Self Test")
    print("=" * 60)

    settings = get_settings()

    # Print all resolved test cases
    print(f"\nTotal test cases defined: {len(ACCOUNT_HEALTH_TEST_CASES)}")
    print(
        f"\n{'ID':<12} {'Name':<45} "
        f"{'Adversarial':<15} {'Window':<8} {'Expect Error'}"
    )
    print("-" * 100)

    for tc in ACCOUNT_HEALTH_TEST_CASES:
        adv   = f"[{tc.adversarial_type}]" if tc.is_adversarial else "No"
        err   = "YES" if tc.expect_error else "No"
        print(
            f"{tc.test_id:<12} "
            f"{tc.test_name[:43]:<45} "
            f"{adv:<15} "
            f"{tc.analysis_window_days}d{'':<3} "
            f"{err}"
        )

    # Verify all account IDs (except adversarial) exist
    print(f"\n{'Validating account IDs':}")
    print("-" * 60)
    account_repo = get_account_repository()
    ticket_repo  = get_ticket_repository()

    all_valid = True
    for tc in ACCOUNT_HEALTH_TEST_CASES:
        if tc.expect_error:
            # This ID should NOT exist — verify that
            exists = account_repo.exists(tc.account_id)
            icon   = "✅" if not exists else "❌"
            msg    = (
                "Correctly not found (expect_error=True)"
                if not exists
                else "PROBLEM: Account exists but expect_error=True"
            )
            print(f"  {icon} {tc.test_id} [{tc.account_id}] — {msg}")
            if exists:
                all_valid = False
        else:
            # This ID SHOULD exist
            exists = account_repo.exists(tc.account_id)
            icon   = "✅" if exists else "⚠️"

            if exists:
                tickets = ticket_repo.get_by_account(
                    tc.account_id,
                    days=tc.analysis_window_days,
                )
                account = account_repo.get_by_id(tc.account_id)
                msg = (
                    f"Found | company={account.company} | "
                    f"health={account.health_status} | "
                    f"tickets_in_window={len(tickets)}"
                )
            else:
                msg = "Account NOT found in repository ⚠️"

            print(f"  {icon} {tc.test_id} [{tc.account_id}] — {msg}")

    # Coverage report (offline)
    print(f"\n{'Coverage Summary (offline)':}")
    print("-" * 60)
    dummy_results: list[EvalResult] = []
    coverage = build_task2_coverage(dummy_results)
    print(f"  Analysis windows tested : {coverage['analysis_windows_tested']}")
    print(f"  Adversarial types       : {coverage['adversarial_types_tested']}")
    print(f"  Standard cases          : {coverage['standard_cases']['count']}")
    print(f"  Adversarial cases       : {coverage['adversarial_cases']['count']}")
    print(f"  Error handling cases    : {coverage['error_handling_cases']['count']}")

    # Check LLM key before live tests
    if not settings.openai_api_key or settings.openai_api_key.startswith("sk-your"):
        print(
            "\n⚠️  OPENAI_API_KEY not set — skipping live agent tests.\n"
            "   Set your key in .env and re-run for full test execution."
        )
        sys.exit(0)

    # Run all test cases live
    print(f"\n{'Running all test cases (live LLM)':}")
    print("=" * 60)

    runner  = Task2TestRunner()
    results = runner.run_all()

    print(f"\n{'RESULTS SUMMARY':}")
    print("-" * 60)
    for result in results:
        icon = "✅" if result.passed else "❌"
        print(
            f"{icon} {result.test_id:<12} "
            f"score={result.composite_score:.3f} | "
            f"{result.output_summary[:60]}"
        )

    passed = sum(1 for r in results if r.passed)
    print(f"\nTotal: {passed}/{len(results)} passed")

    # Final coverage
    coverage = build_task2_coverage(results)
    print(f"\nFinal Coverage:")
    print(f"  Standard pass rate   : {coverage['standard_cases']['pass_rate']}")
    print(f"  Adversarial pass rate: {coverage['adversarial_cases']['pass_rate']}")
    print(f"  Error handling rate  : {coverage['error_handling_cases']['pass_rate']}")
    print(f"  Rules checked        : {coverage['rule_coverage']['total_rules_checked']}")

    print("\n" + "=" * 60)
    print("✅ Task 2 test cases complete")
    print("=" * 60)