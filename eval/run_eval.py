# ============================================================
# eval/run_eval.py
# ============================================================
# Master evaluation runner for the AI Support System.
#
# Orchestrates:
#   1. Task 1 test cases  (Ticket Triage)
#   2. Task 2 test cases  (Account Health)
#   3. Aggregates results into EvalReport
#   4. Writes eval_report.json and eval_report.md
#   5. Prints formatted console summary
#   6. Returns exit code 1 if any tests fail (for CI/CD)
#
# Usage:
#   python eval/run_eval.py                 # Run all tests
#   python eval/run_eval.py --task 1        # Run Task 1 only
#   python eval/run_eval.py --task 2        # Run Task 2 only
#   python eval/run_eval.py --no-llm-judge  # Skip LLM judge
#   python eval/run_eval.py --dry-run       # Validate setup only
# ============================================================

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Ensure project root is on sys.path ───────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import get_settings
from eval.evaluator import (
    CompositeEvaluator,
    EvalReport,
    EvalResult,
    ReportWriter,
)
from eval.test_cases_task1 import (
    TRIAGE_TEST_CASES,
    Task1TestRunner,
    build_task1_coverage,
)
from eval.test_cases_task2 import (
    ACCOUNT_HEALTH_TEST_CASES,
    Task2TestRunner,
    build_task2_coverage,
)

logger = logging.getLogger(__name__)


# ============================================================
# Console Formatting Helpers
# ============================================================

def _separator(char: str = "=", width: int = 70) -> str:
    """Return a separator line."""
    return char * width


def _print_header(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{_separator()}")
    print(f"  {title}")
    print(_separator())


def _print_result_row(result: EvalResult) -> None:
    """Print a single test result row to console."""
    icon   = "✅ PASS" if result.passed else "❌ FAIL"
    adv    = " [ADV]" if "ADVERSARIAL" in result.test_name else ""
    error  = f" ERROR: {result.error[:40]}..." if result.error else ""

    print(
        f"  {icon} | {result.test_id:<12} | "
        f"score={result.composite_score:.3f} | "
        f"{result.duration_seconds:.1f}s"
        f"{adv}{error}"
    )

    if result.output_summary:
        print(f"         → {result.output_summary[:65]}")


def _print_rule_breakdown(result: EvalResult) -> None:
    """Print detailed rule check breakdown for a result."""
    if not result.rule_checks:
        return
    for check in result.rule_checks:
        icon = "  ✓" if check.passed else "  ✗"
        print(
            f"{icon} [{check.rule_name:<40}] "
            f"score={check.score:.2f} | {check.message[:50]}"
        )


def _print_summary_table(
    results: list[EvalResult],
    task_name: str,
) -> None:
    """Print a summary table for a set of results."""
    total   = len(results)
    passed  = sum(1 for r in results if r.passed)
    failed  = total - passed
    avg_score = (
        sum(r.composite_score for r in results) / total
        if total else 0.0
    )
    pass_rate = passed / total if total else 0.0

    print(f"\n  {task_name} Summary:")
    print(f"  {'─' * 40}")
    print(f"  Total Tests   : {total}")
    print(f"  Passed        : {passed} ✅")
    print(f"  Failed        : {failed} ❌")
    print(f"  Pass Rate     : {pass_rate:.1%}")
    print(f"  Average Score : {avg_score:.4f}")


# ============================================================
# Dry Run — validate setup without making LLM calls
# ============================================================

def run_dry_run() -> int:
    """
    Validate the evaluation setup without making any LLM calls.

    Checks:
    - Settings loaded correctly
    - Data files exist
    - Repositories load successfully
    - FAISS index is ready
    - All test case inputs are valid
    - Report directory is writable

    Returns:
        Exit code (0 = success, 1 = failure).
    """
    _print_header("DRY RUN — Setup Validation")
    settings = get_settings()
    errors   = []

    # Check settings
    print("\n[1] Settings...")
    print(f"    Model          : {settings.openai_model}")
    print(f"    Prompt Version : {settings.prompt_version}")
    print(f"    LLM Judge      : {settings.eval_use_llm_judge}")
    print(f"    Pass Threshold : {settings.eval_pass_threshold}")
    print(f"    Report Dir     : {settings.eval_report_dir}")

    openai_ok = bool(
        settings.openai_api_key
        and not settings.openai_api_key.startswith("sk-your")
    )
    print(
        f"    OpenAI Key     : "
        f"{'✅ Configured' if openai_ok else '⚠️  Not configured'}"
    )

    # Check data files
    print("\n[2] Data files...")
    file_errors = settings.validate_data_files_exist()
    if file_errors:
        for err in file_errors:
            print(f"    ❌ {err}")
            errors.append(err)
    else:
        print(f"    ✅ tickets.json found")
        print(f"    ✅ accounts.json found")
        print(f"    ✅ knowledge-base found")

    # Check repositories
    print("\n[3] Repositories...")
    try:
        from src.data.ticket_repository import get_ticket_repository
        from src.data.account_repository import get_account_repository

        ticket_repo  = get_ticket_repository()
        account_repo = get_account_repository()
        print(f"    ✅ Tickets  : {ticket_repo.total_count} loaded")
        print(f"    ✅ Accounts : {account_repo.total_count} loaded")
    except Exception as e:
        msg = f"Repository error: {e}"
        print(f"    ❌ {msg}")
        errors.append(msg)

    # Check FAISS index
    print("\n[4] FAISS Index...")
    try:
        from src.rag.embedder import get_embedder
        embedder = get_embedder()
        print(
            f"    ✅ Index ready | "
            f"{embedder.document_count} documents indexed"
        )
    except Exception as e:
        msg = f"FAISS error: {e}"
        print(f"    ❌ {msg}")
        errors.append(msg)

    # Validate Task 1 test cases
    print(f"\n[5] Task 1 Test Cases ({len(TRIAGE_TEST_CASES)} cases)...")
    from src.models.ticket_models import TicketInput, TicketChannel, PlanTier

    for tc in TRIAGE_TEST_CASES:
        try:
            TicketInput(
                subject=tc.subject,
                body=tc.body,
                channel=TicketChannel(tc.channel) if tc.channel else None,
                plan_tier=PlanTier(tc.plan_tier.lower()) if tc.plan_tier else None,
            )
            print(f"    ✅ {tc.test_id} input valid")
        except Exception as e:
            msg = f"{tc.test_id} input invalid: {e}"
            print(f"    ❌ {msg}")
            errors.append(msg)

    # Validate Task 2 test cases
    print(f"\n[6] Task 2 Test Cases ({len(ACCOUNT_HEALTH_TEST_CASES)} cases)...")
    try:
        account_repo = get_account_repository()
        for tc in ACCOUNT_HEALTH_TEST_CASES:
            if tc.expect_error:
                exists = account_repo.exists(tc.account_id)
                if exists:
                    msg = (
                        f"{tc.test_id}: expect_error=True but "
                        f"account {tc.account_id} exists"
                    )
                    print(f"    ⚠️  {msg}")
                else:
                    print(
                        f"    ✅ {tc.test_id} "
                        f"[{tc.account_id}] correctly not found"
                    )
            else:
                exists = account_repo.exists(tc.account_id)
                if not exists:
                    msg = (
                        f"{tc.test_id}: account {tc.account_id} "
                        "not found in repository"
                    )
                    print(f"    ⚠️  {msg}")
                else:
                    print(f"    ✅ {tc.test_id} [{tc.account_id}] found")
    except Exception as e:
        msg = f"Task 2 validation error: {e}"
        print(f"    ❌ {msg}")
        errors.append(msg)

    # Check report directory
    print(f"\n[7] Report Directory...")
    try:
        report_dir = settings.eval_report_dir
        report_dir.mkdir(parents=True, exist_ok=True)
        test_file  = report_dir / ".write_test"
        test_file.write_text("ok")
        test_file.unlink()
        print(f"    ✅ Writable: {report_dir}")
    except Exception as e:
        msg = f"Report directory not writable: {e}"
        print(f"    ❌ {msg}")
        errors.append(msg)

    # Final verdict
    print(f"\n{_separator()}")
    if errors:
        print(f"❌ DRY RUN FAILED — {len(errors)} error(s):")
        for err in errors:
            print(f"   • {err}")
        print(_separator())
        return 1
    else:
        print("✅ DRY RUN PASSED — All checks passed")
        if not openai_ok:
            print(
                "⚠️  Warning: OPENAI_API_KEY not configured. "
                "LLM features will not work."
            )
        print(_separator())
        return 0


# ============================================================
# Main Evaluation Runner
# ============================================================

def run_evaluation(
    run_task1: bool = True,
    run_task2: bool = True,
    verbose: bool = False,
) -> int:
    """
    Run the full evaluation harness.

    Args:
        run_task1: Whether to run Task 1 (triage) tests.
        run_task2: Whether to run Task 2 (account health) tests.
        verbose  : Whether to print detailed rule check breakdowns.

    Returns:
        Exit code (0 = all passed, 1 = one or more failed).
    """
    settings   = get_settings()
    start_time = time.time()

    _print_header("AI Support System — Evaluation Harness")

    print(f"\n  Model          : {settings.openai_model}")
    print(f"  Prompt Version : {settings.prompt_version}")
    print(f"  LLM Judge      : {settings.eval_use_llm_judge}")
    print(f"  Pass Threshold : {settings.eval_pass_threshold}")
    print(f"  Timestamp      : {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")

    task1_results: list[EvalResult] = []
    task2_results: list[EvalResult] = []

    # ── Task 1 ────────────────────────────────────────────────
    if run_task1:
        _print_header(
            f"Task 1 — Ticket Triage "
            f"({len(TRIAGE_TEST_CASES)} test cases)"
        )

        try:
            runner1       = Task1TestRunner()
            task1_results = runner1.run_all()

            for result in task1_results:
                _print_result_row(result)
                if verbose and result.rule_checks:
                    _print_rule_breakdown(result)

            _print_summary_table(task1_results, "Task 1")

        except Exception as e:
            logger.error(f"Task 1 runner failed: {e}", exc_info=True)
            print(f"\n❌ Task 1 runner crashed: {e}")

    # ── Task 2 ────────────────────────────────────────────────
    if run_task2:
        _print_header(
            f"Task 2 — Account Health "
            f"({len(ACCOUNT_HEALTH_TEST_CASES)} test cases)"
        )

        try:
            runner2       = Task2TestRunner()
            task2_results = runner2.run_all()

            for result in task2_results:
                _print_result_row(result)
                if verbose and result.rule_checks:
                    _print_rule_breakdown(result)

            _print_summary_table(task2_results, "Task 2")

        except Exception as e:
            logger.error(f"Task 2 runner failed: {e}", exc_info=True)
            print(f"\n❌ Task 2 runner crashed: {e}")

    # ── Aggregate Results ─────────────────────────────────────
    all_results = task1_results + task2_results
    total       = len(all_results)
    passed      = sum(1 for r in all_results if r.passed)
    failed      = total - passed
    pass_rate   = passed / total if total else 0.0
    avg_score   = (
        sum(r.composite_score for r in all_results) / total
        if total else 0.0
    )
    elapsed     = time.time() - start_time

    # ── Build Coverage ────────────────────────────────────────
    coverage: dict = {}

    if run_task1 and task1_results:
        coverage["task1"] = build_task1_coverage(task1_results)

    if run_task2 and task2_results:
        coverage["task2"] = build_task2_coverage(task2_results)

    # ── Build Report ──────────────────────────────────────────
    report = EvalReport(
        generated_at=datetime.utcnow().isoformat(),
        prompt_version=settings.prompt_version,
        model_used=settings.openai_model,
        total_tests=total,
        passed=passed,
        failed=failed,
        pass_rate=pass_rate,
        average_score=avg_score,
        task1_results=task1_results,
        task2_results=task2_results,
        coverage=coverage,
    )

    # ── Write Reports ─────────────────────────────────────────
    _print_header("Writing Reports")

    try:
        writer   = ReportWriter()
        json_path, md_path = writer.write(report)
        print(f"\n  ✅ JSON report : {json_path}")
        print(f"  ✅ MD report   : {md_path}")
    except Exception as e:
        logger.error(f"Failed to write reports: {e}")
        print(f"\n  ❌ Report writing failed: {e}")

    # ── Final Console Summary ─────────────────────────────────
    _print_header("FINAL EVALUATION SUMMARY")

    print(f"\n  Total Tests   : {total}")
    print(f"  Passed        : {passed} ✅")
    print(f"  Failed        : {failed} ❌")
    print(f"  Pass Rate     : {pass_rate:.1%}")
    print(f"  Average Score : {avg_score:.4f}")
    print(f"  Duration      : {elapsed:.1f}s")
    print(f"  Prompt Version: {settings.prompt_version}")
    print(f"  Model         : {settings.openai_model}")

    if coverage:
        print(f"\n  Coverage:")
        if "task1" in coverage:
            c1 = coverage["task1"]
            print(
                f"    Task 1 Standard   : "
                f"{c1['standard_cases']['pass_rate']}"
            )
            print(
                f"    Task 1 Adversarial: "
                f"{c1['adversarial_cases']['pass_rate']}"
            )
            print(
                f"    Task 1 Rules      : "
                f"{c1['rule_coverage']['total_rules_checked']} checked"
            )
        if "task2" in coverage:
            c2 = coverage["task2"]
            print(
                f"    Task 2 Standard   : "
                f"{c2['standard_cases']['pass_rate']}"
            )
            print(
                f"    Task 2 Adversarial: "
                f"{c2['adversarial_cases']['pass_rate']}"
            )
            print(
                f"    Task 2 Error Cases: "
                f"{c2['error_handling_cases']['pass_rate']}"
            )

    # ── Failed Test Detail ────────────────────────────────────
    failed_results = [r for r in all_results if not r.passed]
    if failed_results:
        print(f"\n  Failed Tests:")
        print(f"  {'─' * 50}")
        for result in failed_results:
            print(f"  ❌ {result.test_id} — {result.test_name}")
            if result.error:
                print(f"     Error: {result.error[:80]}")
            failing_rules = [
                c for c in result.rule_checks if not c.passed
            ]
            for rule in failing_rules[:3]:
                print(f"     Rule failed: {rule.rule_name} — {rule.message[:60]}")

    # ── Verdict ───────────────────────────────────────────────
    print(f"\n{_separator()}")
    if failed == 0:
        print("✅ ALL TESTS PASSED")
    else:
        print(
            f"❌ {failed} TEST(S) FAILED — "
            f"see eval/reports/eval_report.md for details"
        )
    print(_separator())

    # CI/CD exit code
    return 0 if failed == 0 else 1


# ============================================================
# CLI Entry Point
# ============================================================

def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description=(
            "AI Support System — Evaluation Harness\n"
            "Runs Task 1 (Triage) and Task 2 (Account Health) test cases."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python eval/run_eval.py                  # Run all tests\n"
            "  python eval/run_eval.py --task 1         # Task 1 only\n"
            "  python eval/run_eval.py --task 2         # Task 2 only\n"
            "  python eval/run_eval.py --verbose        # Detailed output\n"
            "  python eval/run_eval.py --no-llm-judge   # Skip LLM judge\n"
            "  python eval/run_eval.py --dry-run        # Validate setup\n"
        ),
    )

    parser.add_argument(
        "--task",
        type=int,
        choices=[1, 2],
        default=None,
        help="Run only Task 1 or Task 2. Default: run both.",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Print detailed rule check breakdowns for each test.",
    )

    parser.add_argument(
        "--no-llm-judge",
        action="store_true",
        default=False,
        dest="no_llm_judge",
        help=(
            "Disable LLM-as-Judge evaluation. "
            "Only rule-based checks will run."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        dest="dry_run",
        help=(
            "Validate the evaluation setup without making any LLM calls. "
            "Checks data files, repositories, FAISS index, and test cases."
        ),
    )

    return parser.parse_args()


# ============================================================
# Main Entry Point
# ============================================================

if __name__ == "__main__":
    args = parse_args()

    # ── Override LLM judge via CLI flag ──────────────────────
    if args.no_llm_judge:
        os.environ["EVAL_USE_LLM_JUDGE"] = "false"
        # Clear lru_cache so settings reload with new env var
        from src.config.settings import get_settings
        get_settings.cache_clear()
        print("⚠️  LLM Judge disabled via --no-llm-judge flag")

    # ── Dry run ───────────────────────────────────────────────
    if args.dry_run:
        exit_code = run_dry_run()
        sys.exit(exit_code)

    # ── Check OpenAI key ──────────────────────────────────────
    settings = get_settings()
    if (
        not settings.openai_api_key
        or settings.openai_api_key.startswith("sk-your")
    ):
        print(
            "\n⚠️  WARNING: OPENAI_API_KEY is not configured.\n"
            "   LLM calls will fail. Set your key in .env and retry.\n"
            "   Running dry-run mode instead...\n"
        )
        exit_code = run_dry_run()
        sys.exit(exit_code)

    # ── Determine which tasks to run ──────────────────────────
    run_task1 = args.task in (None, 1)
    run_task2 = args.task in (None, 2)

    # ── Run evaluation ────────────────────────────────────────
    exit_code = run_evaluation(
        run_task1=run_task1,
        run_task2=run_task2,
        verbose=args.verbose,
    )

    sys.exit(exit_code)