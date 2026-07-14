# ============================================================
# src/prompts/prompt_registry.py
# ============================================================
# Centralised, versioned prompt registry.
#
# ALL prompts live here — no prompt strings scattered in agent code.
# Each prompt is tagged with a version string tracked in
# PROMPT_CHANGELOG.md.
#
# Design:
#   - Prompts are plain Python strings with {placeholder} variables
#   - get_prompt() resolves the correct version from settings
#   - PromptRegistry is a singleton
# ============================================================

import logging
from dataclasses import dataclass
from functools import lru_cache
from string import Formatter
from typing import Optional

from src.config.settings import get_settings

logger = logging.getLogger(__name__)


# ============================================================
# Prompt data structure
# ============================================================

@dataclass(frozen=True)
class Prompt:
    """
    Immutable prompt definition.

    Attributes:
        name        : Unique prompt name (e.g. 'triage_system').
        version     : Semantic version string (e.g. '1.0.0').
        template    : Prompt text with {placeholder} variables.
        description : Human-readable description of what this prompt does.
    """
    name: str
    version: str
    template: str
    description: str

    def format(self, **kwargs) -> str:
        """
        Render the prompt template with provided variables.

        Args:
            **kwargs: Values for each {placeholder} in the template.

        Returns:
            Fully rendered prompt string.

        Raises:
            KeyError: If a required placeholder is missing.
        """
        try:
            return self.template.format(**kwargs)
        except KeyError as e:
            missing_key = str(e).strip("'")
            raise KeyError(
                f"Prompt '{self.name}' v{self.version} requires "
                f"placeholder '{{{missing_key}}}' but it was not provided. "
                f"Available keys: {list(kwargs.keys())}"
            ) from e

    def required_variables(self) -> list[str]:
        """Return list of all placeholder variable names in the template."""
        formatter = Formatter()
        return [
            field_name
            for _, field_name, _, _ in formatter.parse(self.template)
            if field_name is not None
        ]


# ============================================================
# All prompts — version 1.0.0
# ============================================================

_PROMPTS_V1: dict[str, Prompt] = {

    # ----------------------------------------------------------
    # TASK 1 — Ticket Triage Agent
    # ----------------------------------------------------------

    "triage_system": Prompt(
        name="triage_system",
        version="1.0.0",
        description=(
            "System prompt for the ticket triage agent. Sets the role, "
            "responsibilities, and output format expectations."
        ),
        template="""You are an expert AI support triage specialist working inside an enterprise B2B SaaS company.

Your job is to analyse incoming customer support tickets and produce a precise, structured triage output.

You have deep knowledge of:
- Software product support across authentication, billing, APIs, dashboards, analytics, integrations, data pipelines, and workflows
- SLA prioritisation frameworks (P1 through P4)
- Customer success and escalation best practices
- Internal routing to the correct support team

CLASSIFICATION RULES:
- P1 (Critical): System completely down, data loss, security breach, revenue impact, all users affected
- P2 (High): Major feature broken, significant degradation, key workflow blocked for multiple users
- P3 (Medium): Partial degradation, workaround exists, single user affected, non-urgent question
- P4 (Low): General question, feature request, minor cosmetic issue, documentation request

PLAN TIER ESCALATION:
- Enterprise customers: escalate urgency by one level if borderline
- P1 tickets for any plan tier always require immediate routing to engineering or tier-2

OUTPUT REQUIREMENTS:
- Be specific — reference exact signals from the ticket text
- Never guess — if uncertain, classify as P3 and note the uncertainty
- Draft responses must be professional, empathetic, and actionable
- Always recommend ONE specific responder team

Current prompt version: {prompt_version}""",
    ),

    "triage_classification": Prompt(
        name="triage_classification",
        version="1.0.0",
        description=(
            "User prompt for classifying a ticket. Returns structured JSON "
            "with product_area, issue_category, urgency, and reasoning."
        ),
        template="""Analyse the following support ticket and classify it.

TICKET INFORMATION:
-------------------
Ticket ID   : {ticket_id}
Account ID  : {account_id}
Company     : {company}
Plan Tier   : {plan_tier}
Channel     : {channel}
Subject     : {subject}
Body:
{body}

KNOWLEDGE BASE CONTEXT:
-----------------------
{rag_context}

CLASSIFICATION TASK:
Return a JSON object with exactly these fields:

{{
  "product_area": "<one of: analytics|api|authentication|billing|dashboard|data_pipeline|integrations|notifications|reporting|security|storage|user_management|workflows|other>",
  "issue_category": "<one of: billing|technical|onboarding|feature_request|bug|integration|performance|security|access|other>",
  "urgency": "<one of: P1|P2|P3|P4>",
  "reasoning": "<step-by-step explanation referencing specific signals from the ticket>",
  "confidence_score": <float between 0.0 and 1.0>,
  "escalation_recommended": <true|false>
}}

Return ONLY the JSON object. No markdown code blocks. No additional text.""",
    ),

    "triage_routing": Prompt(
        name="triage_routing",
        version="1.0.0",
        description=(
            "Prompt to determine the best responder team based on "
            "classification results and plan tier."
        ),
        template="""Based on the ticket classification below, recommend the best internal team to handle this ticket.

TICKET SUMMARY:
---------------
Subject      : {subject}
Plan Tier    : {plan_tier}
Product Area : {product_area}
Issue Category: {issue_category}
Urgency      : {urgency}
Escalation   : {escalation_recommended}

AVAILABLE TEAMS:
- tier_1_support    : General questions, P3/P4 issues, first-line triage
- tier_2_support    : Complex technical issues, P2 issues, escalated tickets
- engineering       : P1 outages, bugs requiring code fixes, system failures
- billing_team      : Invoice disputes, payment issues, subscription changes
- security_team     : Security incidents, access breaches, compliance issues
- customer_success  : Churn risk, renewal conversations, relationship management
- onboarding_team   : New user setup, initial configuration, training requests
- tam               : Enterprise escalations, executive involvement, QBR preparation

Return a JSON object with exactly these fields:

{{
  "recommended_team": "<team name from list above>",
  "routing_reasoning": "<explanation of why this team is the best fit>"
}}

Return ONLY the JSON object. No markdown. No additional text.""",
    ),

    "triage_draft_response": Prompt(
        name="triage_draft_response",
        version="1.0.0",
        description=(
            "Prompt to generate a professional first-response email draft "
            "for the customer."
        ),
        template="""Write a professional first-response to the customer support ticket below.

TICKET DETAILS:
---------------
Company      : {company}
Subject      : {subject}
Plan Tier    : {plan_tier}
Urgency      : {urgency}
Product Area : {product_area}

CUSTOMER MESSAGE:
-----------------
{body}

RELEVANT KNOWLEDGE BASE CONTENT:
---------------------------------
{rag_context}

RESPONSE REQUIREMENTS:
- Open with a polite acknowledgement of the issue
- Show empathy — validate the customer's frustration if appropriate
- Provide a concrete next step or initial troubleshooting guidance
- Reference the knowledge base content where relevant
- For P1/P2: confirm urgency and that it is being escalated immediately
- For P3/P4: set clear expectations on response time
- Close professionally
- Keep the response between 150-300 words
- Do NOT include subject line — write only the email body
- Do NOT use placeholders like [Agent Name] — write as a real human agent

Write the email body now:""",
    ),

    # ----------------------------------------------------------
    # TASK 2 — TAM Account Health Summarizer
    # ----------------------------------------------------------

    "account_health_system": Prompt(
        name="account_health_system",
        version="1.0.0",
        description=(
            "System prompt for the TAM account health summarizer. "
            "Sets the role and analytical framework."
        ),
        template="""You are a Senior Technical Account Manager (TAM) analyst with expertise in B2B SaaS customer health assessment.

Your job is to analyse an account's support ticket history and account metadata to produce an authoritative health summary for use in executive briefings and customer calls.

ANALYTICAL FRAMEWORK:
You must assess:
1. Support ticket volume and severity trends
2. Unresolved critical issues and their business impact
3. Escalation signals (churn threats, data loss, SLA breaches, executive involvement)
4. Account health indicators (NPS, usage trend, ARR, renewal proximity)
5. Recommended actions for the TAM

EVIDENCE REQUIREMENTS:
- Every identified risk must be supported by a direct verbatim quote from a ticket body
- Quote format: 'exact words from ticket' [ticket_id]
- Never paraphrase or generalise without citing specific ticket evidence
- If no evidence exists for a claim, do not make it

TONE:
- Executive-level: concise, factual, business-focused
- No fluff — every sentence must add value
- Use specific numbers, dates, and ticket IDs

Current prompt version: {prompt_version}""",
    ),

    "account_health_summary": Prompt(
        name="account_health_summary",
        version="1.0.0",
        description=(
            "Prompt to generate the executive summary section of the "
            "account health report."
        ),
        template="""Generate an executive summary for the following account.

ACCOUNT INFORMATION:
--------------------
Account ID     : {account_id}
Company        : {company}
TAM            : {tam}
Plan Tier      : {plan_tier}
ARR            : {arr_usd}
Health Status  : {health_status}
Usage Trend    : {usage_trend}
NPS Score      : {nps_score}
Open Tickets   : {open_tickets}
P1 Tickets(30d): {p1_tickets_last_30d}
Renewal Date   : {renewal_date}
Days to Renewal: {days_until_renewal}
Escalation Notes: {escalation_notes}

RECENT TICKET HISTORY ({analysis_window_days} days):
--------------------
{ticket_summaries}

Write a 3-5 sentence executive summary that:
1. States the overall account health in business terms
2. Highlights the most critical support issues with ticket references
3. Mentions renewal risk if applicable
4. Provides the single most important action the TAM should take

Return ONLY the summary paragraph. No headers. No bullet points. No JSON.""",
    ),

    "account_health_risks": Prompt(
        name="account_health_risks",
        version="1.0.0",
        description=(
            "Prompt to identify and structure open risks and escalation signals."
        ),
        template="""Identify all open risks and escalation signals for the following account.

ACCOUNT SNAPSHOT:
-----------------
Account ID   : {account_id}
Company      : {company}
Plan Tier    : {plan_tier}
Health Status: {health_status}
Usage Trend  : {usage_trend}
NPS Score    : {nps_score}
Days to Renewal: {days_until_renewal}
Escalation Notes: {escalation_notes}

FULL TICKET DATA ({analysis_window_days} days, sorted by date descending):
--------------------------------------------------------------------------
{full_ticket_data}

TASK:
Return a JSON object with exactly these fields:

{{
  "open_risks": [
    {{
      "risk_id": "RISK-001",
      "risk_level": "<low|medium|high|critical>",
      "title": "<brief risk title>",
      "description": "<detailed description of risk and business impact>",
      "supporting_quote": "<verbatim quote from ticket body>",
      "source_ticket_ids": ["TKT-XXXX"]
    }}
  ],
  "escalation_signals": [
    {{
      "signal_type": "<churn_threat|data_loss|sla_breach|executive_involvement|legal_threat|security_breach|revenue_impact>",
      "severity": "<low|medium|high|critical>",
      "detected_in_ticket": "TKT-XXXX",
      "verbatim_quote": "<exact quote from ticket body>",
      "recommended_action": "<specific action the TAM should take>"
    }}
  ],
  "churn_risk": "<low|medium|high|very_high>",
  "churn_risk_reasoning": "<explanation citing specific data points>"
}}

IMPORTANT:
- supporting_quote and verbatim_quote must be EXACT text from the ticket bodies above
- If no escalation signals exist, return empty arrays
- source_ticket_ids must reference real ticket IDs from the data

Return ONLY the JSON object. No markdown. No additional text.""",
    ),

    "account_health_talking_points": Prompt(
        name="account_health_talking_points",
        version="1.0.0",
        description=(
            "Prompt to generate TAM talking points for the next customer call."
        ),
        template="""Generate recommended talking points for the TAM's next call with this customer.

ACCOUNT CONTEXT:
----------------
Company        : {company}
Plan Tier      : {plan_tier}
Health Status  : {health_status}
Churn Risk     : {churn_risk}
Days to Renewal: {days_until_renewal}
Open Risks     : {open_risks_summary}
Escalation Signals: {escalation_summary}

EXECUTIVE SUMMARY:
------------------
{executive_summary}

Generate 3-5 talking points sorted by priority (1 = most urgent).

Return a JSON array:

[
  {{
    "priority": 1,
    "topic": "<short headline>",
    "context": "<background context for TAM preparation>",
    "suggested_talking_points": [
      "<specific thing to say or ask>",
      "<specific thing to say or ask>"
    ]
  }}
]

Return ONLY the JSON array. No markdown. No additional text.""",
    ),

    # ----------------------------------------------------------
    # EVALUATION — LLM-as-Judge
    # ----------------------------------------------------------

    "eval_judge_triage": Prompt(
        name="eval_judge_triage",
        version="1.0.0",
        description=(
            "LLM-as-Judge prompt for evaluating triage output quality."
        ),
        template="""You are an expert evaluator assessing the quality of an AI ticket triage system.

ORIGINAL TICKET:
Subject: {subject}
Body: {body}

AI TRIAGE OUTPUT:
Product Area    : {product_area}
Issue Category  : {issue_category}
Urgency         : {urgency}
Reasoning       : {reasoning}
Recommended Team: {recommended_team}
Draft Response  :
{draft_response}

Evaluate the triage output on these dimensions (score each 0.0 to 1.0):

1. classification_accuracy : Are product_area, category, and urgency correct?
2. reasoning_quality       : Is the reasoning specific and evidence-based?
3. routing_appropriateness : Is the recommended team the right choice?
4. draft_response_quality  : Is the draft professional, empathetic, and actionable?
5. overall_quality         : Overall assessment of the triage output

Return a JSON object:

{{
  "classification_accuracy": <float>,
  "reasoning_quality": <float>,
  "routing_appropriateness": <float>,
  "draft_response_quality": <float>,
  "overall_quality": <float>,
  "pass": <true|false>,
  "feedback": "<brief explanation of scores>"
}}

Return ONLY the JSON object.""",
    ),

    "eval_judge_account_health": Prompt(
        name="eval_judge_account_health",
        version="1.0.0",
        description=(
            "LLM-as-Judge prompt for evaluating account health summary quality."
        ),
        template="""You are an expert evaluator assessing the quality of a TAM Account Health Summary.

ACCOUNT ID: {account_id}
COMPANY: {company}

AI GENERATED SUMMARY:
Executive Summary    : {executive_summary}
Churn Risk           : {churn_risk}
Number of Risks      : {risk_count}
Number of Escalations: {escalation_count}
Number of Talking Points: {talking_point_count}

SAMPLE RISK (if any):
{sample_risk}

Evaluate on these dimensions (score each 0.0 to 1.0):

1. summary_quality      : Is the executive summary concise, factual, and executive-ready?
2. risk_identification  : Are risks well-identified with proper evidence?
3. quote_grounding      : Are verbatim quotes used to support findings?
4. actionability        : Are talking points and recommendations actionable?
5. overall_quality      : Overall assessment

Return a JSON object:

{{
  "summary_quality": <float>,
  "risk_identification": <float>,
  "quote_grounding": <float>,
  "actionability": <float>,
  "overall_quality": <float>,
  "pass": <true|false>,
  "feedback": "<brief explanation>"
}}

Return ONLY the JSON object.""",
    ),
}


# ============================================================
# Registry
# ============================================================

class PromptRegistry:
    """
    Central registry for all versioned prompts.

    Prompts are selected based on the active prompt version
    from settings. Falls back to v1.0.0 if version not found.

    Usage:
        registry = get_prompt_registry()
        prompt = registry.get("triage_system")
        rendered = prompt.format(prompt_version="1.0.0")
    """

    _VERSION_MAP: dict[str, dict[str, Prompt]] = {
        "1.0.0": _PROMPTS_V1,
    }

    def __init__(self, version: Optional[str] = None) -> None:
        """
        Initialise the registry with a specific version.

        Args:
            version: Prompt version string. Defaults to settings.prompt_version.
        """
        self._settings = get_settings()
        self._version = version or self._settings.prompt_version
        self._prompts = self._resolve_version(self._version)
        logger.info(f"PromptRegistry initialised with version {self._version}")

    def get(self, name: str) -> Prompt:
        """
        Retrieve a prompt by name.

        Args:
            name: The prompt name (e.g. 'triage_system').

        Returns:
            The Prompt object for the active version.

        Raises:
            KeyError: If the prompt name does not exist.
        """
        if name not in self._prompts:
            available = list(self._prompts.keys())
            raise KeyError(
                f"Prompt '{name}' not found in version {self._version}. "
                f"Available prompts: {available}"
            )
        return self._prompts[name]

    def render(self, name: str, **kwargs) -> str:
        """
        Retrieve and render a prompt in one call.

        Args:
            name    : Prompt name.
            **kwargs: Template variables.

        Returns:
            Fully rendered prompt string.
        """
        return self.get(name).format(**kwargs)

    def list_prompts(self) -> list[str]:
        """Return names of all available prompts for the active version."""
        return list(self._prompts.keys())

    @property
    def version(self) -> str:
        """The active prompt version."""
        return self._version

    def _resolve_version(self, version: str) -> dict[str, Prompt]:
        """
        Resolve prompt set for the given version.
        Falls back to latest available version if not found.

        Args:
            version: Requested version string.

        Returns:
            Dict of prompt name → Prompt.
        """
        if version in self._VERSION_MAP:
            return self._VERSION_MAP[version]

        # Fallback: use latest available version
        available = sorted(self._VERSION_MAP.keys())
        fallback = available[-1]
        logger.warning(
            f"Prompt version '{version}' not found. "
            f"Falling back to '{fallback}'. "
            f"Available versions: {available}"
        )
        return self._VERSION_MAP[fallback]


# ============================================================
# Singleton factory
# ============================================================

@lru_cache(maxsize=1)
def get_prompt_registry() -> PromptRegistry:
    """Return a singleton PromptRegistry instance."""
    return PromptRegistry()


# ============================================================
# Quick self-test
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("PromptRegistry — Self Test")
    print("=" * 60)

    registry = get_prompt_registry()

    print(f"\nActive version : {registry.version}")
    print(f"Total prompts  : {len(registry.list_prompts())}")
    print(f"\nAvailable prompts:")
    for name in registry.list_prompts():
        p = registry.get(name)
        vars_ = p.required_variables()
        print(f"  {name:<40} vars={vars_}")

    print("\n[Test] Rendering triage_system prompt...")
    rendered = registry.render(
        "triage_system",
        prompt_version="1.0.0",
    )
    print(f"  Length: {len(rendered)} chars")
    print(f"  First 100 chars: {rendered[:100]}...")

    print("\n[Test] Rendering triage_classification prompt...")
    rendered2 = registry.render(
        "triage_classification",
        ticket_id="TKT-0001",
        account_id="ACC-0001",
        company="Acme Corp",
        plan_tier="enterprise",
        channel="email",
        subject="Login broken for all users",
        body="Nobody can log in since 9am. Getting 401 errors.",
        rag_context="No KB articles found.",
    )
    print(f"  Length: {len(rendered2)} chars ✅")

    print("\n[Test] Missing variable error...")
    try:
        registry.render("triage_system")  # Missing prompt_version
    except KeyError as e:
        print(f"  ✅ Correctly raised KeyError: {e}")

    print("\n" + "=" * 60)
    print("✅ PromptRegistry self-test complete")
    print("=" * 60)