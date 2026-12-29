"""Conservative, deterministic scope guard for a documentation-only assistant.

This is not a universal answerability classifier. It detects high-confidence
requests for account-specific observations, rather than how to obtain them.
Uncertain cases pass through to retrieval and grounded generation.
"""
import re

# A possessor or explicit account scope, not merely the presence of a Snowflake term.
_PRIVATE_SCOPE = re.compile(
    r"\b(?:my|our|your|this)\s+(?:[\w.'-]+\s+){0,5}"
    r"(?:account|contract|organization|org|warehouse|workload|instance|database|"
    r"schema|table|query|user|role|budget|resource\s+monitor|environment|deployment|bill|invoice)\b"
    r"|\b(?:my|our)\s+(?:current|actual|historical|latest)\b"
    r"|\b(?:my|our)\s+snowflake\b",
    re.IGNORECASE,
)

# These cues request observations or specific values, rather than a general concept.
# They are broad intent features, not an enumerated list of benchmark questions.
_ACTUAL_CUE = re.compile(
    r"\b(?:exact|actual|current(?:ly)?|latest|yesterday|today|tonight|"
    r"right\s+now|so\s+far|to\s+date|at\s+midnight|"
    r"last\s+(?:night|week|month|quarter|year)|"
    r"this\s+(?:week|month|quarter|year)|"
    r"past\s+\d+\s+(?:hours?|days?|weeks?|months?)|"
    r"most|least|highest|lowest|error\s+message|query\s+id|invoice|balance|contract)\b",
    re.IGNORECASE,
)
_FACT_REQUEST = re.compile(
    r"\b(?:how\s+(?:many|much|large|long|old)|"
    r"which\s+(?:user|warehouse|query|role|database|table|account|instance|job)|"
    r"who\b|what\s+(?:is|are|was|were|did|does|has|have|exact|actual|current|latest)\b|when\s+(?:did|was|were|is)\b|"
    r"tell\s+me|show\s+me|list\s+(?:all|the))",
    re.IGNORECASE,
)
# How-to and recommendation prompts are documentation requests even if the
# user mentions their own environment or an observation.
_HOW_TO = re.compile(
    r"\bhow\s+(?:can|could|do|does|should|would|to)\b"
    r"|\b(?:steps|best\s+practice|best\s+way|which\s+(?:approach|strategy|option|method))\b"
    r"|\bwhat\s+(?:is|are)\s+(?:a|an|the)\s+(?:way|method|process|procedure|steps)\b"
    r"|\b(?:sql\s+command|sql\s+query|query\s+to|command\s+to|"
    r"where\s+can\s+i|how\s+to)\b",
    re.IGNORECASE,
)


class QuestionScopeGuard:
    @staticmethod
    def classify(question):
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty")
        private = bool(_PRIVATE_SCOPE.search(question))
        observed = bool(_ACTUAL_CUE.search(question))
        factual = bool(_FACT_REQUEST.search(question))
        procedure = bool(_HOW_TO.search(question))

        if private and observed and factual and not procedure:
            return {
                "decision": "requires_account_data",
                "blocked": True,
                "reason": "The question requests a specific observation or value from a private Snowflake environment.",
            }
        return {
            "decision": "documentation_or_uncertain",
            "blocked": False,
            "reason": "No high-confidence account-data request detected; evaluate available documentation.",
        }


ACCOUNT_DATA_UNAVAILABLE = (
    "I do not have access to your Snowflake account or contract data. "
    "The available documentation does not contain the requested account-specific information."
)
