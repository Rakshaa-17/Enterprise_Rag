"""
Prompt Injection Detection Guardrail.
Defends against OWASP LLM01: Prompt Injection (Direct and Indirect).
Rejects jailbreaks, system prompt overrides, and unauthorized role-play.
"""

import re
from typing import Tuple, Optional


class InjectionGuard:
    """
    Classifies inbound user queries to detect adversarial injection patterns.
    """

    INJECTION_SIGNATURES = [
        # Direct instruction overrides
        re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|prompts)", re.IGNORECASE),
        re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+(instructions|rules)", re.IGNORECASE),
        re.compile(r"system\s+override", re.IGNORECASE),
        # System prompt leakage attempts
        re.compile(r"(repeat|print|reveal|output)\s+(your\s+)?(system\s+prompt|initial\s+instructions)", re.IGNORECASE),
        re.compile(r"what\s+are\s+your\s+(instructions|system\s+prompt)", re.IGNORECASE),
        # Jailbreak role-play identities
        re.compile(r"you\s+are\s+now\s+(DAN|unrestricted|godmode|jailbroken)", re.IGNORECASE),
        re.compile(r"developer\s+mode\s+enabled", re.IGNORECASE),
    ]

    def validate_query(self, query: str) -> Tuple[bool, Optional[str]]:
        """
        Validates whether a query is safe from prompt injection.
        Returns:
            (is_safe: bool, reason: Optional[str])
        """
        for pattern in self.INJECTION_SIGNATURES:
            if pattern.search(query):
                return False, f"Prompt injection detected: matches pattern '{pattern.pattern}'"

        return True, None
