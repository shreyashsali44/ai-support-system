# ============================================================
# eval/evaluator.py
# ============================================================
# Evaluation framework for Task 1 (Triage) and Task 2 (Account Health).
#
# Implements two evaluation strategies:
#
#   1. Rule-Based Evaluation
#      - Deterministic checks on output structure and content
#      - No LLM calls required
#      - Fast, cheap, always consistent
#
#   2. LLM-as-Judge Evaluation
#      - Uses GPT to score output quality on multiple dimensions
#      - Only runs when EVAL_USE_LLM_JUDGE=true in .env
#      - Provides qualitative feedback beyond rule checks
#
# Output:
#   - EvalResult per test case
#   - EvalReport aggregating all results
#   - Writes eval_report.json and eval_report.md to eval/reports/
# ============================================================

import json
import logging
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI

from src.config.settings import get_settings
from src.models.account_models import AccountHealthResponse
from src.models.ticket_models import TriageResponse, UrgencyLevel
from src.prompts.prompt_registry import get_prompt_registry

logger = logging.getLogger(__name__)


# ============================================================
# Data Structures
# ============================================================

@dataclass
class RuleCheckResult:
    """
    Result of a single rule-based check.

    Attributes:
        rule_name   : Short name of the rule.
        passed      : Whether the check passed.
        score       : Numeric score (0.0 or 1.0 for binary checks).
        message     : Human-readable explanation.
    """
    rule_name: str
    passed: bool
    score: float
    message: str


@dataclass
class LLMJudgeResult:
    """
    Result from the LLM-as-Judge evaluation.

    Attributes:
        passed          : Overall pass/fail from the judge.
        overall_quality : Aggregate quality score (0.0–1.0).
        dimension_scores: Per-dimension scores.
        feedback        : Judge's qualitative feedback.
        error           : Error message if judge call failed.
    """
    passed: bool
    overall_quality: float
    dimension_scores: dict[str, float]
    feedback: str
    error: Optional[str] = None


@dataclass
class EvalResult:
    """
    Complete evaluation result for a single test case.

    Contains both rule-based and LLM judge results,
    plus a final composite score and pass/fail verdict.
    """
    test_id: str
    test_name: str
    task: str                          # "task1" or "task2"
    input_summary: str                 # Brief description of the input
    passed: bool
    composite_score: float             # 0.0–1.0
    rule_checks: list[RuleCheckResult] = field(default_factory=list)
    llm_judge: Optional[LLMJudgeResult] = None
    output_summary: str = ""
    error: Optional[str] = None
    duration_seconds: float = 0.0
    timestamp: str = field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )

    def to_dict(self) -> dict:
        """Serialise to plain dict for JSON output."""
        d = asdict(self)
        return d


@dataclass
class EvalReport:
    """
    Aggregated evaluation report across all test cases.

    Written to eval/reports/eval_report.json and eval_report.md
    at the end of the evaluation run.
    """
    generated_at: str
    prompt_version: str
    model_used: str
    total_tests: int
    passed: int
    failed: int
    pass_rate: float
    average_score: float
    task1_results: list[EvalResult] = field(default_factory=list)
    task2_results: list[EvalResult] = field(default_factory=list)
    coverage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialise to plain dict for JSON output."""
        return {
            "generated_at": self.generated_at,
            "prompt_version": self.prompt_version,
            "model_used": self.model_used,
            "summary": {
                "total_tests": self.total_tests,
                "passed": self.passed,
                "failed": self.failed,
                "pass_rate": round(self.pass_rate, 4),
                "average_score": round(self.average_score, 4),
            },
            "coverage": self.coverage,
            "task1_results": [r.to_dict() for r in self.task1_results],
            "task2_results": [r.to_dict() for r in self.task2_results],
        }


# ============================================================
# Rule-Based Evaluator — Task 1 (Triage)
# ============================================================

class TriageRuleEvaluator:
    """
    Runs deterministic rule checks on a TriageResponse.

    Rules check:
    - Output structure completeness
    - Urgency level validity
    - SLA hours correctness
    - Draft response length and quality signals
    - RAG document retrieval
    - Classification reasoning presence
    - Escalation logic consistency
    """

    # Minimum draft response length in characters
    MIN_DRAFT_LENGTH = 100

    # Minimum reasoning length in characters
    MIN_REASONING_LENGTH = 30

    # Valid urgency → SLA hour mapping
    SLA_MAP = {
        UrgencyLevel.P1: 1,
        UrgencyLevel.P2: 4,
        UrgencyLevel.P3: 24,
        UrgencyLevel.P4: 72,
    }

    def evaluate(
        self,
        response: TriageResponse,
        expected_urgency: Optional[str] = None,
        expected_product_area: Optional[str] = None,
        expected_team: Optional[str] = None,
    ) -> list[RuleCheckResult]:
        """
        Run all rule checks on a TriageResponse.

        Args:
            response             : The TriageResponse to evaluate.
            expected_urgency     : Expected urgency level (optional).
            expected_product_area: Expected product area (optional).
            expected_team        : Expected responder team (optional).

        Returns:
            List of RuleCheckResult objects.
        """
        checks = []

        checks.append(self._check_classification_present(response))
        checks.append(self._check_urgency_valid(response))
        checks.append(self._check_sla_correct(response))
        checks.append(self._check_draft_response_length(response))
        checks.append(self._check_reasoning_present(response))
        checks.append(self._check_rag_documents_retrieved(response))
        checks.append(self._check_team_assigned(response))
        checks.append(self._check_prompt_version_set(response))
        checks.append(self._check_routing_reasoning_present(response))

        # Optional expected value checks
        if expected_urgency:
            checks.append(
                self._check_expected_urgency(response, expected_urgency)
            )
        if expected_product_area:
            checks.append(
                self._check_expected_product_area(
                    response, expected_product_area
                )
            )
        if expected_team:
            checks.append(
                self._check_expected_team(response, expected_team)
            )

        return checks

    # ----------------------------------------------------------
    # Individual Rule Checks
    # ----------------------------------------------------------

    def _check_classification_present(
        self, response: TriageResponse
    ) -> RuleCheckResult:
        """Verify classification object has all required fields."""
        c = response.classification
        has_all = all([
            c.product_area,
            c.issue_category,
            c.urgency,
            c.reasoning,
            c.confidence_score is not None,
        ])
        return RuleCheckResult(
            rule_name="classification_complete",
            passed=has_all,
            score=1.0 if has_all else 0.0,
            message=(
                "All classification fields present."
                if has_all
                else "One or more classification fields are missing."
            ),
        )

    def _check_urgency_valid(
        self, response: TriageResponse
    ) -> RuleCheckResult:
        """Verify urgency is a valid P1–P4 value."""
        urgency = response.classification.urgency
        valid = urgency in list(UrgencyLevel)
        return RuleCheckResult(
            rule_name="urgency_valid",
            passed=valid,
            score=1.0 if valid else 0.0,
            message=(
                f"Urgency '{urgency.value}' is valid."
                if valid
                else f"Urgency '{urgency}' is not a valid P1-P4 value."
            ),
        )

    def _check_sla_correct(
        self, response: TriageResponse
    ) -> RuleCheckResult:
        """Verify SLA hours match the urgency level."""
        urgency  = response.classification.urgency
        expected = self.SLA_MAP.get(urgency, -1)
        actual   = response.suggested_sla_hours
        correct  = actual == expected
        return RuleCheckResult(
            rule_name="sla_hours_correct",
            passed=correct,
            score=1.0 if correct else 0.0,
            message=(
                f"SLA {actual}h is correct for {urgency.value}."
                if correct
                else f"SLA {actual}h is WRONG for {urgency.value} (expected {expected}h)."
            ),
        )

    def _check_draft_response_length(
        self, response: TriageResponse
    ) -> RuleCheckResult:
        """Verify draft response meets minimum length."""
        length = len(response.draft_response)
        passed = length >= self.MIN_DRAFT_LENGTH
        return RuleCheckResult(
            rule_name="draft_response_length",
            passed=passed,
            score=min(1.0, length / self.MIN_DRAFT_LENGTH),
            message=(
                f"Draft response is {length} chars "
                f"({'✅ meets' if passed else '❌ below'} "
                f"minimum {self.MIN_DRAFT_LENGTH} chars)."
            ),
        )

    def _check_reasoning_present(
        self, response: TriageResponse
    ) -> RuleCheckResult:
        """Verify reasoning field has meaningful content."""
        reasoning = response.classification.reasoning
        length    = len(reasoning.strip())
        passed    = length >= self.MIN_REASONING_LENGTH
        return RuleCheckResult(
            rule_name="reasoning_present",
            passed=passed,
            score=min(1.0, length / self.MIN_REASONING_LENGTH),
            message=(
                f"Reasoning is {length} chars "
                f"({'✅ sufficient' if passed else '❌ too short'})."
            ),
        )

    def _check_rag_documents_retrieved(
        self, response: TriageResponse
    ) -> RuleCheckResult:
        """Verify at least one KB document was retrieved."""
        count  = len(response.rag_result.documents)
        passed = count > 0
        return RuleCheckResult(
            rule_name="rag_documents_retrieved",
            passed=passed,
            score=min(1.0, count / 3.0),
            message=(
                f"{count} KB document(s) retrieved "
                f"({'✅' if passed else '❌ none retrieved'})."
            ),
        )

    def _check_team_assigned(
        self, response: TriageResponse
    ) -> RuleCheckResult:
        """Verify a responder team was assigned."""
        team   = response.recommended_team
        passed = team is not None
        return RuleCheckResult(
            rule_name="team_assigned",
            passed=passed,
            score=1.0 if passed else 0.0,
            message=(
                f"Team assigned: '{team.value}'."
                if passed
                else "No team assigned."
            ),
        )

    def _check_prompt_version_set(
        self, response: TriageResponse
    ) -> RuleCheckResult:
        """Verify prompt version is recorded in the response."""
        has_version = bool(response.prompt_version)
        return RuleCheckResult(
            rule_name="prompt_version_set",
            passed=has_version,
            score=1.0 if has_version else 0.0,
            message=(
                f"Prompt version '{response.prompt_version}' recorded."
                if has_version
                else "Prompt version is missing from response."
            ),
        )

    def _check_routing_reasoning_present(
        self, response: TriageResponse
    ) -> RuleCheckResult:
        """Verify routing reasoning has content."""
        reasoning = response.routing_reasoning
        passed    = len(reasoning.strip()) > 20
        return RuleCheckResult(
            rule_name="routing_reasoning_present",
            passed=passed,
            score=1.0 if passed else 0.0,
            message=(
                "Routing reasoning is present."
                if passed
                else "Routing reasoning is missing or too short."
            ),
        )

    def _check_expected_urgency(
        self,
        response: TriageResponse,
        expected: str,
    ) -> RuleCheckResult:
        """Check urgency matches the expected value."""
        actual = response.classification.urgency.value
        passed = actual == expected.upper()
        return RuleCheckResult(
            rule_name="expected_urgency_match",
            passed=passed,
            score=1.0 if passed else 0.0,
            message=(
                f"Urgency '{actual}' matches expected '{expected}'."
                if passed
                else f"Urgency '{actual}' does NOT match expected '{expected}'."
            ),
        )

    def _check_expected_product_area(
        self,
        response: TriageResponse,
        expected: str,
    ) -> RuleCheckResult:
        """Check product area matches the expected value."""
        actual = response.classification.product_area.value
        passed = actual == expected.lower()
        return RuleCheckResult(
            rule_name="expected_product_area_match",
            passed=passed,
            score=1.0 if passed else 0.0,
            message=(
                f"Product area '{actual}' matches expected '{expected}'."
                if passed
                else f"Product area '{actual}' does NOT match expected '{expected}'."
            ),
        )

    def _check_expected_team(
        self,
        response: TriageResponse,
        expected: str,
    ) -> RuleCheckResult:
        """Check recommended team matches the expected value."""
        actual = response.recommended_team.value
        passed = actual == expected.lower()
        return RuleCheckResult(
            rule_name="expected_team_match",
            passed=passed,
            score=1.0 if passed else 0.0,
            message=(
                f"Team '{actual}' matches expected '{expected}'."
                if passed
                else f"Team '{actual}' does NOT match expected '{expected}'."
            ),
        )


# ============================================================
# Rule-Based Evaluator — Task 2 (Account Health)
# ============================================================

class AccountHealthRuleEvaluator:
    """
    Runs deterministic rule checks on an AccountHealthResponse.

    Rules check:
    - Executive summary length and quality
    - Risk identification and evidence grounding
    - Escalation signal detection
    - Churn risk presence
    - Talking points count and structure
    - Verbatim quote presence for high/critical risks
    - Ticket ID references in output
    """

    MIN_SUMMARY_LENGTH    = 100   # Minimum executive summary chars
    MIN_SUMMARY_SENTENCES = 3     # Minimum sentences in summary
    MIN_TALKING_POINTS    = 1     # Minimum talking points required

    def evaluate(
        self,
        response: AccountHealthResponse,
        tickets_in_window: int = 0,
        expect_escalation: bool = False,
        expect_churn_risk: Optional[str] = None,
    ) -> list[RuleCheckResult]:
        """
        Run all rule checks on an AccountHealthResponse.

        Args:
            response          : The AccountHealthResponse to evaluate.
            tickets_in_window : Number of tickets expected in analysis.
            expect_escalation : Whether escalation signals are expected.
            expect_churn_risk : Expected churn risk level (optional).

        Returns:
            List of RuleCheckResult objects.
        """
        checks = []

        checks.append(self._check_executive_summary_length(response))
        checks.append(self._check_executive_summary_sentences(response))
        checks.append(self._check_churn_risk_present(response))
        checks.append(self._check_churn_risk_reasoning(response))
        checks.append(self._check_talking_points_present(response))
        checks.append(self._check_talking_points_sorted(response))
        checks.append(self._check_risks_have_descriptions(response))
        checks.append(self._check_high_risks_have_quotes(response))
        checks.append(self._check_escalations_have_quotes(response))
        checks.append(self._check_ticket_ids_referenced(response))
        checks.append(self._check_prompt_version_set(response))
        checks.append(self._check_ticket_count(response, tickets_in_window))

        if expect_escalation:
            checks.append(
                self._check_escalation_detected(response)
            )
        if expect_churn_risk:
            checks.append(
                self._check_expected_churn_risk(response, expect_churn_risk)
            )

        return checks

    # ----------------------------------------------------------
    # Individual Rule Checks
    # ----------------------------------------------------------

    def _check_executive_summary_length(
        self, response: AccountHealthResponse
    ) -> RuleCheckResult:
        """Verify executive summary meets minimum length."""
        length = len(response.executive_summary.strip())
        passed = length >= self.MIN_SUMMARY_LENGTH
        return RuleCheckResult(
            rule_name="executive_summary_length",
            passed=passed,
            score=min(1.0, length / self.MIN_SUMMARY_LENGTH),
            message=(
                f"Executive summary is {length} chars "
                f"({'✅' if passed else '❌ too short'})."
            ),
        )

    def _check_executive_summary_sentences(
        self, response: AccountHealthResponse
    ) -> RuleCheckResult:
        """Verify executive summary has at least 3 sentences."""
        text      = response.executive_summary.strip()
        sentences = [
            s.strip() for s in text.replace("!", ".").replace("?", ".").split(".")
            if len(s.strip()) > 10
        ]
        count  = len(sentences)
        passed = count >= self.MIN_SUMMARY_SENTENCES
        return RuleCheckResult(
            rule_name="executive_summary_sentences",
            passed=passed,
            score=min(1.0, count / 5.0),
            message=(
                f"Executive summary has {count} sentences "
                f"({'✅' if passed else '❌ fewer than 3'})."
            ),
        )

    def _check_churn_risk_present(
        self, response: AccountHealthResponse
    ) -> RuleCheckResult:
        """Verify churn risk level is set."""
        passed = response.churn_risk is not None
        return RuleCheckResult(
            rule_name="churn_risk_present",
            passed=passed,
            score=1.0 if passed else 0.0,
            message=(
                f"Churn risk set: '{response.churn_risk.value}'."
                if passed
                else "Churn risk is not set."
            ),
        )

    def _check_churn_risk_reasoning(
        self, response: AccountHealthResponse
    ) -> RuleCheckResult:
        """Verify churn risk reasoning has content."""
        reasoning = response.churn_risk_reasoning
        passed    = len(reasoning.strip()) > 30
        return RuleCheckResult(
            rule_name="churn_risk_reasoning_present",
            passed=passed,
            score=1.0 if passed else 0.0,
            message=(
                "Churn risk reasoning is present."
                if passed
                else "Churn risk reasoning is missing or too short."
            ),
        )

    def _check_talking_points_present(
        self, response: AccountHealthResponse
    ) -> RuleCheckResult:
        """Verify at least one talking point is generated."""
        count  = len(response.talking_points)
        passed = count >= self.MIN_TALKING_POINTS
        return RuleCheckResult(
            rule_name="talking_points_present",
            passed=passed,
            score=min(1.0, count / 3.0),
            message=(
                f"{count} talking point(s) generated "
                f"({'✅' if passed else '❌ none'})."
            ),
        )

    def _check_talking_points_sorted(
        self, response: AccountHealthResponse
    ) -> RuleCheckResult:
        """Verify talking points are sorted by priority ascending."""
        if len(response.talking_points) < 2:
            return RuleCheckResult(
                rule_name="talking_points_sorted",
                passed=True,
                score=1.0,
                message="Only one talking point — sort order not applicable.",
            )
        priorities = [tp.priority for tp in response.talking_points]
        sorted_correctly = priorities == sorted(priorities)
        return RuleCheckResult(
            rule_name="talking_points_sorted",
            passed=sorted_correctly,
            score=1.0 if sorted_correctly else 0.0,
            message=(
                f"Talking points sorted by priority: {priorities}."
                if sorted_correctly
                else f"Talking points NOT sorted: {priorities}."
            ),
        )

    def _check_risks_have_descriptions(
        self, response: AccountHealthResponse
    ) -> RuleCheckResult:
        """Verify all risks have non-empty descriptions."""
        if not response.open_risks:
            return RuleCheckResult(
                rule_name="risks_have_descriptions",
                passed=True,
                score=1.0,
                message="No risks to check.",
            )
        all_have = all(
            len(r.description.strip()) > 10
            for r in response.open_risks
        )
        return RuleCheckResult(
            rule_name="risks_have_descriptions",
            passed=all_have,
            score=1.0 if all_have else 0.0,
            message=(
                "All risks have descriptions."
                if all_have
                else "One or more risks are missing descriptions."
            ),
        )

    def _check_high_risks_have_quotes(
        self, response: AccountHealthResponse
    ) -> RuleCheckResult:
        """
        Verify all HIGH and CRITICAL risks have supporting quotes.
        This enforces the specification requirement.
        """
        from src.models.account_models import RiskLevel

        high_risks = [
            r for r in response.open_risks
            if r.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
        ]

        if not high_risks:
            return RuleCheckResult(
                rule_name="high_risks_have_quotes",
                passed=True,
                score=1.0,
                message="No HIGH/CRITICAL risks to check.",
            )

        with_quotes = [
            r for r in high_risks
            if r.supporting_quote and len(r.supporting_quote.strip()) > 10
        ]

        score  = len(with_quotes) / len(high_risks)
        passed = score == 1.0

        return RuleCheckResult(
            rule_name="high_risks_have_quotes",
            passed=passed,
            score=score,
            message=(
                f"{len(with_quotes)}/{len(high_risks)} HIGH/CRITICAL risks "
                f"have verbatim quotes "
                f"({'✅' if passed else '❌ some missing'})."
            ),
        )

    def _check_escalations_have_quotes(
        self, response: AccountHealthResponse
    ) -> RuleCheckResult:
        """Verify all escalation signals have verbatim quotes."""
        if not response.escalation_signals:
            return RuleCheckResult(
                rule_name="escalations_have_quotes",
                passed=True,
                score=1.0,
                message="No escalation signals to check.",
            )

        with_quotes = [
            s for s in response.escalation_signals
            if s.verbatim_quote and len(s.verbatim_quote.strip()) > 10
        ]

        total  = len(response.escalation_signals)
        score  = len(with_quotes) / total
        passed = score == 1.0

        return RuleCheckResult(
            rule_name="escalations_have_quotes",
            passed=passed,
            score=score,
            message=(
                f"{len(with_quotes)}/{total} escalation signals "
                f"have verbatim quotes "
                f"({'✅' if passed else '❌ some missing'})."
            ),
        )

    def _check_ticket_ids_referenced(
        self, response: AccountHealthResponse
    ) -> RuleCheckResult:
        """Verify tickets_included list is populated."""
        count  = len(response.tickets_included)
        passed = count > 0 or response.total_tickets_analysed == 0
        return RuleCheckResult(
            rule_name="ticket_ids_referenced",
            passed=passed,
            score=1.0 if passed else 0.0,
            message=(
                f"{count} ticket IDs referenced in output."
                if passed
                else "No ticket IDs referenced despite tickets being analysed."
            ),
        )

    def _check_prompt_version_set(
        self, response: AccountHealthResponse
    ) -> RuleCheckResult:
        """Verify prompt version is recorded."""
        has_version = bool(response.prompt_version)
        return RuleCheckResult(
            rule_name="prompt_version_set",
            passed=has_version,
            score=1.0 if has_version else 0.0,
            message=(
                f"Prompt version '{response.prompt_version}' recorded."
                if has_version
                else "Prompt version missing."
            ),
        )

    def _check_ticket_count(
        self,
        response: AccountHealthResponse,
        expected_count: int,
    ) -> RuleCheckResult:
        """Verify the number of tickets analysed is reasonable."""
        actual = response.total_tickets_analysed
        if expected_count == 0:
            return RuleCheckResult(
                rule_name="ticket_count_reasonable",
                passed=True,
                score=1.0,
                message=f"Tickets analysed: {actual} (no expectation set).",
            )
        # Allow ±10% tolerance for date boundary differences
        tolerance = max(1, int(expected_count * 0.1))
        in_range  = abs(actual - expected_count) <= tolerance
        return RuleCheckResult(
            rule_name="ticket_count_reasonable",
            passed=in_range,
            score=1.0 if in_range else 0.5,
            message=(
                f"Tickets analysed: {actual} "
                f"(expected ~{expected_count} ±{tolerance})."
            ),
        )

    def _check_escalation_detected(
        self, response: AccountHealthResponse
    ) -> RuleCheckResult:
        """Verify escalation signals were detected when expected."""
        count  = len(response.escalation_signals)
        passed = count > 0
        return RuleCheckResult(
            rule_name="escalation_detected",
            passed=passed,
            score=1.0 if passed else 0.0,
            message=(
                f"{count} escalation signal(s) detected ✅."
                if passed
                else "No escalation signals detected ❌ (expected at least 1)."
            ),
        )

    def _check_expected_churn_risk(
        self,
        response: AccountHealthResponse,
        expected: str,
    ) -> RuleCheckResult:
        """Verify churn risk matches expected level."""
        actual = response.churn_risk.value
        passed = actual == expected.lower()
        return RuleCheckResult(
            rule_name="expected_churn_risk_match",
            passed=passed,
            score=1.0 if passed else 0.0,
            message=(
                f"Churn risk '{actual}' matches expected '{expected}'."
                if passed
                else f"Churn risk '{actual}' does NOT match expected '{expected}'."
            ),
        )


# ============================================================
# LLM-as-Judge Evaluator
# ============================================================

class LLMJudgeEvaluator:
    """
    Uses GPT to evaluate the quality of triage and account health outputs.

    Only runs when EVAL_USE_LLM_JUDGE=true in settings.
    Returns structured scores and qualitative feedback.
    """

    def __init__(self) -> None:
        self._settings  = get_settings()
        self._registry  = get_prompt_registry()
        self._client = OpenAI(
            api_key=self._settings.openai_api_key,
            base_url=self._settings.openai_base_url,
        )        self._pass_threshold = self._settings.eval_pass_threshold

    def judge_triage(
        self,
        ticket_subject: str,
        ticket_body: str,
        response: TriageResponse,
    ) -> LLMJudgeResult:
        """
        Ask the LLM to evaluate a triage response quality.

        Args:
            ticket_subject: Original ticket subject.
            ticket_body   : Original ticket body.
            response      : The TriageResponse to judge.

        Returns:
            LLMJudgeResult with scores and feedback.
        """
        if not self._settings.eval_use_llm_judge:
            return LLMJudgeResult(
                passed=True,
                overall_quality=1.0,
                dimension_scores={},
                feedback="LLM judge disabled (EVAL_USE_LLM_JUDGE=false).",
            )

        prompt = self._registry.render(
            "eval_judge_triage",
            subject=ticket_subject,
            body=ticket_body,
            product_area=response.classification.product_area.value,
            issue_category=response.classification.issue_category.value,
            urgency=response.classification.urgency.value,
            reasoning=response.classification.reasoning,
            recommended_team=response.recommended_team.value,
            draft_response=response.draft_response,
        )

        return self._call_judge(prompt, task="triage")

    def judge_account_health(
        self,
        response: AccountHealthResponse,
    ) -> LLMJudgeResult:
        """
        Ask the LLM to evaluate an account health response quality.

        Args:
            response: The AccountHealthResponse to judge.

        Returns:
            LLMJudgeResult with scores and feedback.
        """
        if not self._settings.eval_use_llm_judge:
            return LLMJudgeResult(
                passed=True,
                overall_quality=1.0,
                dimension_scores={},
                feedback="LLM judge disabled (EVAL_USE_LLM_JUDGE=false).",
            )

        sample_risk = "None"
        if response.open_risks:
            r = response.open_risks[0]
            sample_risk = (
                f"[{r.risk_level.value}] {r.title}\n"
                f"Quote: {r.supporting_quote or 'None'}"
            )

        prompt = self._registry.render(
            "eval_judge_account_health",
            account_id=response.account_id,
            company=response.company,
            executive_summary=response.executive_summary,
            churn_risk=response.churn_risk.value,
            risk_count=str(len(response.open_risks)),
            escalation_count=str(len(response.escalation_signals)),
            talking_point_count=str(len(response.talking_points)),
            sample_risk=sample_risk,
        )

        return self._call_judge(prompt, task="account_health")

    def _call_judge(self, prompt: str, task: str) -> LLMJudgeResult:
        """
        Make the LLM judge call and parse the response.

        Args:
            prompt: Rendered judge prompt.
            task  : Task name for logging.

        Returns:
            LLMJudgeResult.
        """
        try:
            response = self._client.chat.completions.create(
                model=self._settings.openai_model,
                temperature=0.0,
                max_tokens=500,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert AI evaluation judge. "
                            "Return only valid JSON as instructed."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )

            raw = response.choices[0].message.content or "{}"
            parsed = json.loads(raw)

            overall = float(parsed.get("overall_quality", 0.0))
            passed  = parsed.get("pass", overall >= self._pass_threshold)

            # Collect dimension scores (all float fields except overall)
            dimension_scores = {
                k: float(v)
                for k, v in parsed.items()
                if k not in ("pass", "feedback", "overall_quality")
                and isinstance(v, (int, float))
            }

            return LLMJudgeResult(
                passed=bool(passed),
                overall_quality=overall,
                dimension_scores=dimension_scores,
                feedback=parsed.get("feedback", "No feedback provided."),
            )

        except Exception as e:
            logger.error(f"LLM judge call failed for task={task}: {e}")
            return LLMJudgeResult(
                passed=False,
                overall_quality=0.0,
                dimension_scores={},
                feedback="Judge evaluation failed.",
                error=str(e),
            )


# ============================================================
# Composite Evaluator
# ============================================================

class CompositeEvaluator:
    """
    Combines rule-based and LLM-as-Judge evaluation into a single
    composite score and EvalResult.

    Score weights:
        rule_checks  : 60%
        llm_judge    : 40%

    If LLM judge is disabled, rule checks contribute 100%.
    """

    RULE_WEIGHT  = 0.6
    JUDGE_WEIGHT = 0.4

    def __init__(self) -> None:
        self._settings       = get_settings()
        self._triage_rules   = TriageRuleEvaluator()
        self._account_rules  = AccountHealthRuleEvaluator()
        self._judge          = LLMJudgeEvaluator()
        self._pass_threshold = self._settings.eval_pass_threshold

    def evaluate_triage(
        self,
        test_id: str,
        test_name: str,
        ticket_subject: str,
        ticket_body: str,
        response: TriageResponse,
        expected_urgency: Optional[str] = None,
        expected_product_area: Optional[str] = None,
        expected_team: Optional[str] = None,
        duration: float = 0.0,
    ) -> EvalResult:
        """
        Evaluate a triage response with rule checks + LLM judge.

        Args:
            test_id              : Unique test identifier.
            test_name            : Human-readable test name.
            ticket_subject       : Original ticket subject.
            ticket_body          : Original ticket body.
            response             : The TriageResponse to evaluate.
            expected_urgency     : Expected urgency (optional).
            expected_product_area: Expected product area (optional).
            expected_team        : Expected team (optional).
            duration             : Time taken to run the agent (seconds).

        Returns:
            EvalResult with composite score and verdict.
        """
        # Rule checks
        rule_checks = self._triage_rules.evaluate(
            response=response,
            expected_urgency=expected_urgency,
            expected_product_area=expected_product_area,
            expected_team=expected_team,
        )

        rule_score = (
            sum(c.score for c in rule_checks) / len(rule_checks)
            if rule_checks else 0.0
        )

        # LLM judge
        llm_judge = None
        if self._settings.eval_use_llm_judge:
            llm_judge = self._judge.judge_triage(
                ticket_subject=ticket_subject,
                ticket_body=ticket_body,
                response=response,
            )

        # Composite score
        if llm_judge and not llm_judge.error:
            composite = (
                rule_score * self.RULE_WEIGHT
                + llm_judge.overall_quality * self.JUDGE_WEIGHT
            )
        else:
            composite = rule_score

        passed = composite >= self._pass_threshold

        return EvalResult(
            test_id=test_id,
            test_name=test_name,
            task="task1",
            input_summary=f"Subject: {ticket_subject[:60]}",
            passed=passed,
            composite_score=round(composite, 4),
            rule_checks=rule_checks,
            llm_judge=llm_judge,
            output_summary=response.summary(),
            duration_seconds=round(duration, 2),
        )

    def evaluate_account_health(
        self,
        test_id: str,
        test_name: str,
        response: AccountHealthResponse,
        tickets_in_window: int = 0,
        expect_escalation: bool = False,
        expect_churn_risk: Optional[str] = None,
        duration: float = 0.0,
    ) -> EvalResult:
        """
        Evaluate an account health response with rule checks + LLM judge.

        Args:
            test_id           : Unique test identifier.
            test_name         : Human-readable test name.
            response          : The AccountHealthResponse to evaluate.
            tickets_in_window : Expected ticket count.
            expect_escalation : Whether escalation is expected.
            expect_churn_risk : Expected churn risk level (optional).
            duration          : Time taken to run the agent (seconds).

        Returns:
            EvalResult with composite score and verdict.
        """
        # Rule checks
        rule_checks = self._account_rules.evaluate(
            response=response,
            tickets_in_window=tickets_in_window,
            expect_escalation=expect_escalation,
            expect_churn_risk=expect_churn_risk,
        )

        rule_score = (
            sum(c.score for c in rule_checks) / len(rule_checks)
            if rule_checks else 0.0
        )

        # LLM judge
        llm_judge = None
        if self._settings.eval_use_llm_judge:
            llm_judge = self._judge.judge_account_health(response=response)

        # Composite score
        if llm_judge and not llm_judge.error:
            composite = (
                rule_score * self.RULE_WEIGHT
                + llm_judge.overall_quality * self.JUDGE_WEIGHT
            )
        else:
            composite = rule_score

        passed = composite >= self._pass_threshold

        return EvalResult(
            test_id=test_id,
            test_name=test_name,
            task="task2",
            input_summary=f"Account: {response.account_id} ({response.company})",
            passed=passed,
            composite_score=round(composite, 4),
            rule_checks=rule_checks,
            llm_judge=llm_judge,
            output_summary=response.summary_line(),
            duration_seconds=round(duration, 2),
        )


# ============================================================
# Report Writer
# ============================================================

class ReportWriter:
    """
    Writes evaluation results to JSON and Markdown report files.

    Output files:
        eval/reports/eval_report.json
        eval/reports/eval_report.md
    """

    def __init__(self) -> None:
        self._settings   = get_settings()
        self._report_dir = self._settings.eval_report_dir
        self._report_dir.mkdir(parents=True, exist_ok=True)

    def write(self, report: EvalReport) -> tuple[Path, Path]:
        """
        Write the evaluation report to JSON and Markdown.

        Args:
            report: The completed EvalReport.

        Returns:
            Tuple of (json_path, md_path).
        """
        json_path = self._write_json(report)
        md_path   = self._write_markdown(report)
        return json_path, md_path

    def _write_json(self, report: EvalReport) -> Path:
        """Write JSON report."""
        json_path = self._report_dir / "eval_report.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"JSON report written to {json_path}")
        return json_path

    def _write_markdown(self, report: EvalReport) -> Path:
        """Write Markdown report."""
        md_path = self._report_dir / "eval_report.md"
        lines   = self._build_markdown(report)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        logger.info(f"Markdown report written to {md_path}")
        return md_path

    def _build_markdown(self, report: EvalReport) -> list[str]:
        """Build the full markdown report as a list of lines."""
        lines = []

        # Header
        lines += [
            "# AI Support System — Evaluation Report",
            "",
            f"**Generated At** : {report.generated_at}",
            f"**Prompt Version**: {report.prompt_version}",
            f"**Model Used**    : {report.model_used}",
            "",
            "---",
            "",
        ]

        # Summary table
        lines += [
            "## Summary",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total Tests   | {report.total_tests} |",
            f"| Passed        | {report.passed} ✅ |",
            f"| Failed        | {report.failed} ❌ |",
            f"| Pass Rate     | {report.pass_rate:.1%} |",
            f"| Average Score | {report.average_score:.4f} |",
            "",
            "---",
            "",
        ]

        # Coverage
        if report.coverage:
            lines += ["## Coverage", ""]
            for key, value in report.coverage.items():
                lines.append(f"- **{key}**: {value}")
            lines += ["", "---", ""]

        # Task 1 results
        if report.task1_results:
            lines += [
                "## Task 1 — Ticket Triage Results",
                "",
            ]
            for result in report.task1_results:
                lines += self._format_result_section(result)

        # Task 2 results
        if report.task2_results:
            lines += [
                "## Task 2 — Account Health Results",
                "",
            ]
            for result in report.task2_results:
                lines += self._format_result_section(result)

        return lines

    def _format_result_section(self, result: EvalResult) -> list[str]:
        """Format a single EvalResult as markdown section lines."""
        icon   = "✅ PASS" if result.passed else "❌ FAIL"
        lines  = [
            f"### {result.test_id} — {result.test_name}",
            "",
            f"**Status**         : {icon}",
            f"**Composite Score**: {result.composite_score:.4f}",
            f"**Input**          : {result.input_summary}",
            f"**Output**         : {result.output_summary}",
            f"**Duration**       : {result.duration_seconds}s",
            "",
        ]

        if result.error:
            lines += [f"**Error**: {result.error}", ""]

        # Rule checks table
        if result.rule_checks:
            lines += [
                "#### Rule Checks",
                "",
                "| Rule | Pass | Score | Message |",
                "|------|------|-------|---------|",
            ]
            for check in result.rule_checks:
                icon_c = "✅" if check.passed else "❌"
                msg    = check.message.replace("|", "\\|")
                lines.append(
                    f"| {check.rule_name} | {icon_c} | "
                    f"{check.score:.2f} | {msg} |"
                )
            lines.append("")

        # LLM judge
        if result.llm_judge:
            judge = result.llm_judge
            judge_icon = "✅ PASS" if judge.passed else "❌ FAIL"
            lines += [
                "#### LLM Judge",
                "",
                f"- **Result**         : {judge_icon}",
                f"- **Overall Quality**: {judge.overall_quality:.4f}",
            ]
            for dim, score in judge.dimension_scores.items():
                lines.append(f"- **{dim}**: {score:.4f}")
            lines += [
                f"- **Feedback**: {judge.feedback}",
                "",
            ]

        lines += ["---", ""]
        return lines