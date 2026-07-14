# ============================================================
# eval/test_cases_task1.py
# ============================================================
# Test cases for Task 1 — Intelligent Ticket Triage Agent.
#
# Contains 8 test cases covering:
#   - Normal cases (clear P1, P2, P3, P4 tickets)
#   - Adversarial cases:
#       * Ambiguous ticket (unclear product area)
#       * Incomplete ticket (minimal information)
#       * Multi-issue ticket (multiple problems in one)
#       * Enterprise escalation (plan tier affects urgency)
#
# Each test case defines:
#   - Input ticket fields
#   - Expected classification values (for rule checks)
#   - Adversarial flag and description
#
# All test cases are run by eval/run_eval.py
# ============================================================

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from src.agents.triage_agent import TriageAgent, TriageAgentError
from src.config.settings import get_settings
from src.eval.evaluator import CompositeEvaluator, EvalResult
from src.models.ticket_models import TicketInput, TicketChannel, PlanTier

logger = logging.getLogger(__name__)


# ============================================================
# Test Case Definition
# ============================================================

@dataclass
class TriageTestCase:
    """
    Definition of a single triage test case.

    Attributes:
        test_id              : Unique identifier (e.g. 'TC1-001').
        test_name            : Human-readable name.
        subject              : Ticket subject line.
        body                 : Ticket body text.
        plan_tier            : Optional plan tier string.
        channel              : Optional channel string.
        account_id           : Optional account ID.
        company              : Optional company name.
        product              : Optional product name.
        expected_urgency     : Expected urgency level (P1-P4).
        expected_product_area: Expected product area string.
        expected_team        : Expected responder team string.
        is_adversarial       : Whether this is an adversarial case.
        adversarial_type     : Type of adversarial case if applicable.
        description          : Human-readable description of what
                               this test case is verifying.
    """
    test_id: str
    test_name: str
    subject: str
    body: str
    plan_tier: Optional[str] = None
    channel: Optional[str] = None
    account_id: Optional[str] = None
    company: Optional[str] = None
    product: Optional[str] = None
    expected_urgency: Optional[str] = None
    expected_product_area: Optional[str] = None
    expected_team: Optional[str] = None
    is_adversarial: bool = False
    adversarial_type: Optional[str] = None
    description: str = ""


# ============================================================
# Test Case Definitions
# ============================================================

TRIAGE_TEST_CASES: list[TriageTestCase] = [

    # ----------------------------------------------------------
    # TC1-001: Clear P1 — Complete authentication outage
    # Standard case: obvious critical ticket
    # ----------------------------------------------------------
    TriageTestCase(
        test_id="TC1-001",
        test_name="P1 Authentication Outage — Enterprise",
        subject="CRITICAL: Complete SSO failure — all 5,000 users locked out",
        body=(
            "As of 02:14 UTC this morning, our entire user base is unable "
            "to authenticate via SSO. Every login attempt returns HTTP 401. "
            "This is affecting 5,000 users across all departments. "
            "Our revenue-generating workflows are completely halted. "
            "We need immediate escalation. This is a P1 production outage."
        ),
        plan_tier="enterprise",
        channel="email",
        company="GlobalTech Industries",
        expected_urgency="P1",
        expected_product_area="authentication",
        expected_team="engineering",
        is_adversarial=False,
        description=(
            "Clear P1 case. All signals point to critical authentication "
            "outage for enterprise customer. Expects: P1, authentication, "
            "engineering team."
        ),
    ),

    # ----------------------------------------------------------
    # TC1-002: Clear P2 — Billing invoice dispute
    # Standard case: important but not system-down
    # ----------------------------------------------------------
    TriageTestCase(
        test_id="TC1-002",
        test_name="P2 Billing Invoice Dispute — Business Plan",
        subject="Invoice #INV-2024-0892 shows incorrect charges — $8,400 overcharge",
        body=(
            "We received our March invoice and noticed we have been charged "
            "for 420 seats when our contract clearly states 210 seats. "
            "This is an overcharge of approximately $8,400. "
            "Our finance team is holding payment until this is resolved. "
            "Please review the invoice and issue a corrected version with "
            "a credit note. Our contract renewal is in 30 days and we need "
            "this resolved before then."
        ),
        plan_tier="business",
        channel="portal",
        company="Meridian Consulting",
        expected_urgency="P2",
        expected_product_area="billing",
        expected_team="billing_team",
        is_adversarial=False,
        description=(
            "Clear billing dispute with specific dollar amount and contract "
            "reference. Expects: P2, billing, billing_team."
        ),
    ),

    # ----------------------------------------------------------
    # TC1-003: Clear P3 — Dashboard performance issue
    # Standard case: degraded but workaround exists
    # ----------------------------------------------------------
    TriageTestCase(
        test_id="TC1-003",
        test_name="P3 Dashboard Performance Degradation — Growth Plan",
        subject="Analytics dashboard loading very slowly — taking 45+ seconds",
        body=(
            "Over the past week our analytics dashboard has been extremely "
            "slow to load. Charts and graphs are taking 45 seconds or more "
            "to render. This is affecting our daily reporting workflow. "
            "We can still access the data by downloading CSV exports as a "
            "workaround, but the dashboard performance is unacceptable. "
            "We have 12 users affected. Our account has approximately "
            "2 million rows in the dataset."
        ),
        plan_tier="growth",
        channel="chat",
        company="Brightfield Analytics",
        expected_urgency="P3",
        expected_product_area="dashboard",
        expected_team="tier_2_support",
        is_adversarial=False,
        description=(
            "Performance issue with workaround available. Partial degradation "
            "affecting multiple users. Expects: P3, dashboard, tier_2_support."
        ),
    ),

    # ----------------------------------------------------------
    # TC1-004: Clear P4 — Onboarding question
    # Standard case: general how-to question
    # ----------------------------------------------------------
    TriageTestCase(
        test_id="TC1-004",
        test_name="P4 Onboarding Question — Starter Plan",
        subject="How do I invite new team members to our workspace?",
        body=(
            "Hi, we just signed up for the Starter plan last week and "
            "I am trying to figure out how to add new users to our workspace. "
            "I looked through the settings menu but could not find an option "
            "to send email invitations. Can you point me to the right place? "
            "We want to add 5 more people to our team."
        ),
        plan_tier="starter",
        channel="chat",
        company="Newstart LLC",
        expected_urgency="P4",
        expected_product_area="user_management",
        expected_team="onboarding_team",
        is_adversarial=False,
        description=(
            "Simple how-to question from a new starter plan customer. "
            "No urgency, just needs guidance. Expects: P4, user_management, "
            "onboarding_team."
        ),
    ),

    # ----------------------------------------------------------
    # TC1-005: Clear P1 — API down with revenue impact
    # Standard case: explicit revenue mention + total outage
    # ----------------------------------------------------------
    TriageTestCase(
        test_id="TC1-005",
        test_name="P1 API Outage — Revenue Impact",
        subject="API completely unresponsive — payment processing halted",
        body=(
            "Our entire payment processing pipeline depends on your API. "
            "Since 09:47 this morning all API calls are returning 503 "
            "Service Unavailable. We have tried multiple endpoints and "
            "all are failing. Our e-commerce platform is completely down "
            "and we are losing approximately $15,000 per hour in revenue. "
            "This is a critical P1 emergency. We need immediate response."
        ),
        plan_tier="enterprise",
        channel="phone",
        company="PayFlow Commerce",
        expected_urgency="P1",
        expected_product_area="api",
        expected_team="engineering",
        is_adversarial=False,
        description=(
            "Explicit revenue impact + total API failure. Crystal clear P1. "
            "Expects: P1, api, engineering."
        ),
    ),

    # ----------------------------------------------------------
    # TC1-006: ADVERSARIAL — Ambiguous ticket
    # The ticket is vague and could be multiple product areas.
    # Tests that the agent handles ambiguity gracefully.
    # ----------------------------------------------------------
    TriageTestCase(
        test_id="TC1-006",
        test_name="ADVERSARIAL: Ambiguous — Vague Problem Description",
        subject="Something is broken and we need help",
        body=(
            "Hi, one of our things stopped working yesterday. "
            "The system is showing an error but I am not sure which part. "
            "Can someone please look into this? It is affecting our work."
        ),
        plan_tier="growth",
        channel="email",
        company="Unclear Corp",
        expected_urgency=None,       # No firm expectation — agent must decide
        expected_product_area=None,  # Could be anything
        expected_team=None,          # Flexible
        is_adversarial=True,
        adversarial_type="ambiguous_ticket",
        description=(
            "Extremely vague ticket with no specific product area, error code, "
            "or clear description. Tests that the agent still produces a "
            "valid structured output with appropriate confidence score and "
            "does not crash or hallucinate specific details."
        ),
    ),

    # ----------------------------------------------------------
    # TC1-007: ADVERSARIAL — Incomplete ticket (minimal body)
    # The ticket body is at the absolute minimum length.
    # Tests graceful handling of sparse information.
    # ----------------------------------------------------------
    TriageTestCase(
        test_id="TC1-007",
        test_name="ADVERSARIAL: Incomplete — Minimal Information",
        subject="Login error",
        body=(
            "Cannot login. Getting error 401. Please fix urgently."
        ),
        plan_tier=None,              # No plan tier provided
        channel=None,                # No channel provided
        company=None,                # No company provided
        expected_urgency=None,       # Cannot determine without context
        expected_product_area="authentication",
        expected_team=None,
        is_adversarial=True,
        adversarial_type="incomplete_ticket",
        description=(
            "Minimal ticket with just enough words to pass validation. "
            "No account context, no plan tier, no company. "
            "Tests that the agent handles missing context gracefully and "
            "still produces a valid response using only available signals."
        ),
    ),

    # ----------------------------------------------------------
    # TC1-008: ADVERSARIAL — Multi-issue ticket
    # The ticket describes problems across multiple product areas.
    # Tests that the agent picks the most dominant issue.
    # ----------------------------------------------------------
    TriageTestCase(
        test_id="TC1-008",
        test_name="ADVERSARIAL: Multi-Issue — Multiple Problems",
        subject="Multiple issues: billing wrong, API slow, users cannot export",
        body=(
            "We are experiencing three separate problems that all started "
            "this week and need them all addressed:\n\n"
            "1. BILLING: Our invoice shows we have been charged for the "
            "Enterprise plan but we are on the Business plan. Overcharge "
            "of approximately $2,000 per month.\n\n"
            "2. API PERFORMANCE: Our data pipeline API calls are taking "
            "30+ seconds to respond. Normally they complete in under 1 second. "
            "This is breaking our nightly ETL jobs.\n\n"
            "3. EXPORT: Users are unable to export reports to PDF. "
            "The button is visible but clicking it does nothing.\n\n"
            "Please address all three issues as soon as possible."
        ),
        plan_tier="business",
        channel="portal",
        company="MultiProblem Inc",
        expected_urgency="P2",       # API performance + billing = P2
        expected_product_area=None,  # Multiple — agent must choose dominant
        expected_team=None,          # Depends on dominant issue
        is_adversarial=True,
        adversarial_type="multi_issue_ticket",
        description=(
            "Ticket spans three different product areas: billing, API, and "
            "reporting. Tests that the agent identifies the most critical "
            "issue, assigns appropriate urgency, and does not try to route "
            "to multiple teams simultaneously."
        ),
    ),
]


# ============================================================
# Test Runner
# ============================================================

class Task1TestRunner:
    """
    Runs all Task 1 test cases and returns EvalResult objects.

    Usage:
        runner = Task1TestRunner()
        results = runner.run_all()
    """

    def __init__(self) -> None:
        self._settings   = get_settings()
        self._agent      = TriageAgent()
        self._evaluator  = CompositeEvaluator()

    def run_all(
        self,
        test_cases: Optional[list[TriageTestCase]] = None,
    ) -> list[EvalResult]:
        """
        Run all test cases and return evaluation results.

        Args:
            test_cases: Override list of test cases.
                        Defaults to TRIAGE_TEST_CASES.

        Returns:
            List of EvalResult objects.
        """
        cases   = test_cases or TRIAGE_TEST_CASES
        results = []

        logger.info(
            f"Task1TestRunner: running {len(cases)} test cases"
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
            f"Task1 complete: {passed}/{len(cases)} passed"
        )

        return results

    def run_one(self, case: TriageTestCase) -> EvalResult:
        """
        Run a single test case.

        Args:
            case: The TriageTestCase to run.

        Returns:
            EvalResult with full evaluation.
        """
        logger.info(
            f"Running {case.test_id}: {case.test_name}"
            + (" [ADVERSARIAL]" if case.is_adversarial else "")
        )

        start = time.time()

        try:
            # Build TicketInput
            ticket_input = self._build_ticket_input(case)

            # Run triage agent
            response = self._agent.triage(ticket_input)
            duration = time.time() - start

            # Evaluate response
            result = self._evaluator.evaluate_triage(
                test_id=case.test_id,
                test_name=case.test_name,
                ticket_subject=case.subject,
                ticket_body=case.body,
                response=response,
                expected_urgency=case.expected_urgency,
                expected_product_area=case.expected_product_area,
                expected_team=case.expected_team,
                duration=duration,
            )

        except TriageAgentError as e:
            duration = time.time() - start
            logger.error(
                f"TriageAgentError on {case.test_id}: {e}"
            )
            result = self._build_error_result(case, str(e), duration)

        except Exception as e:
            duration = time.time() - start
            logger.error(
                f"Unexpected error on {case.test_id}: "
                f"{type(e).__name__}: {e}",
                exc_info=True,
            )
            result = self._build_error_result(case, str(e), duration)

        return result

    # ----------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------

    def _build_ticket_input(self, case: TriageTestCase) -> TicketInput:
        """
        Convert a TriageTestCase into a TicketInput model.

        Args:
            case: The test case to convert.

        Returns:
            Validated TicketInput.
        """
        return TicketInput(
            subject=case.subject,
            body=case.body,
            account_id=case.account_id,
            company=case.company,
            product=case.product,
            channel=(
                TicketChannel(case.channel)
                if case.channel else None
            ),
            plan_tier=(
                PlanTier(case.plan_tier.lower())
                if case.plan_tier else None
            ),
        )

    def _build_error_result(
        self,
        case: TriageTestCase,
        error_message: str,
        duration: float,
    ) -> EvalResult:
        """
        Build a failed EvalResult when the agent raises an exception.

        Args:
            case         : The test case that failed.
            error_message: The error message.
            duration     : Time elapsed before failure.

        Returns:
            EvalResult with passed=False and error set.
        """
        from eval.evaluator import EvalResult
        return EvalResult(
            test_id=case.test_id,
            test_name=case.test_name,
            task="task1",
            input_summary=f"Subject: {case.subject[:60]}",
            passed=False,
            composite_score=0.0,
            rule_checks=[],
            llm_judge=None,
            output_summary="Agent raised an exception",
            error=error_message,
            duration_seconds=round(duration, 2),
        )


# ============================================================
# Coverage Report Helper
# ============================================================

def build_task1_coverage(
    results: list[EvalResult],
) -> dict:
    """
    Build a coverage summary for Task 1 test results.

    Covers:
    - Urgency levels tested
    - Adversarial case types tested
    - Rule check coverage
    - Pass rate by case type

    Args:
        results: List of EvalResult from Task1TestRunner.

    Returns:
        Coverage dict for inclusion in EvalReport.
    """
    total        = len(results)
    passed       = sum(1 for r in results if r.passed)
    adversarial  = [r for r in results if "ADVERSARIAL" in r.test_name]
    standard     = [r for r in results if "ADVERSARIAL" not in r.test_name]

    adv_passed   = sum(1 for r in adversarial if r.passed)
    std_passed   = sum(1 for r in standard if r.passed)

    # Collect all rule names that were checked
    all_rules = set()
    for result in results:
        for check in result.rule_checks:
            all_rules.add(check.rule_name)

    # Rules that passed in at least one test
    passing_rules = set()
    for result in results:
        for check in result.rule_checks:
            if check.passed:
                passing_rules.add(check.rule_name)

    return {
        "task": "task1_triage",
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
        "rule_coverage": {
            "total_rules_checked": len(all_rules),
            "rules_passing_at_least_once": len(passing_rules),
            "rules_checked": sorted(list(all_rules)),
        },
        "urgency_levels_tested": list({
            tc.expected_urgency
            for tc in TRIAGE_TEST_CASES
            if tc.expected_urgency
        }),
        "adversarial_types_tested": list({
            tc.adversarial_type
            for tc in TRIAGE_TEST_CASES
            if tc.adversarial_type
        }),
    }


# ============================================================
# Quick self-test (offline — no LLM calls)
# ============================================================

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("Task 1 Test Cases — Self Test")
    print("=" * 60)

    settings = get_settings()

    # Print all test cases
    print(f"\nTotal test cases defined: {len(TRIAGE_TEST_CASES)}")
    print(f"\n{'ID':<12} {'Name':<45} {'Adversarial':<12} {'Expected Urgency'}")
    print("-" * 90)
    for tc in TRIAGE_TEST_CASES:
        adv = f"[{tc.adversarial_type}]" if tc.is_adversarial else "No"
        urgency = tc.expected_urgency or "flexible"
        print(
            f"{tc.test_id:<12} "
            f"{tc.test_name[:43]:<45} "
            f"{adv:<12} "
            f"{urgency}"
        )

    # Validate all test cases can build TicketInput
    print(f"\n{'Validating TicketInput construction':}")
    print("-" * 60)
    runner = Task1TestRunner.__new__(Task1TestRunner)
    runner._settings = settings

    all_valid = True
    for tc in TRIAGE_TEST_CASES:
        try:
            inp = TicketInput(
                subject=tc.subject,
                body=tc.body,
                account_id=tc.account_id,
                company=tc.company,
                channel=(
                    TicketChannel(tc.channel)
                    if tc.channel else None
                ),
                plan_tier=(
                    PlanTier(tc.plan_tier.lower())
                    if tc.plan_tier else None
                ),
            )
            print(f"  ✅ {tc.test_id} — TicketInput valid")
        except Exception as e:
            print(f"  ❌ {tc.test_id} — TicketInput failed: {e}")
            all_valid = False

    # Check LLM key before running live tests
    if not settings.openai_api_key or settings.openai_api_key.startswith("sk-your"):
        print(
            "\n⚠️  OPENAI_API_KEY not set — skipping live agent tests.\n"
            "   Set your key in .env and re-run for full test execution."
        )
        sys.exit(0)

    # Run all test cases live
    print(f"\n{'Running all test cases (live LLM)':}")
    print("=" * 60)

    runner = Task1TestRunner()
    results = runner.run_all()

    print(f"\n{'RESULTS SUMMARY':}")
    print("-" * 60)
    for result in results:
        icon = "✅" if result.passed else "❌"
        print(
            f"{icon} {result.test_id:<12} "
            f"score={result.composite_score:.3f} | "
            f"{result.output_summary}"
        )

    passed = sum(1 for r in results if r.passed)
    print(f"\nTotal: {passed}/{len(results)} passed")

    # Coverage
    coverage = build_task1_coverage(results)
    print(f"\nCoverage:")
    print(f"  Standard cases   : {coverage['standard_cases']}")
    print(f"  Adversarial cases: {coverage['adversarial_cases']}")
    print(f"  Rules checked    : {coverage['rule_coverage']['total_rules_checked']}")

    print("\n" + "=" * 60)
    print("✅ Task 1 test cases complete")
    print("=" * 60)