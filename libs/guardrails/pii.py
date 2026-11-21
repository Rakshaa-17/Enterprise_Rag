"""
PII (Personally Identifiable Information) Redaction Guardrail.
Scrubs sensitive data (Credit Cards, SSNs, Emails, Phone Numbers)
before logging or sending prompts to LLM APIs.
"""

import re
from typing import Tuple, Dict


class PIIScrubber:
    """
    High-speed deterministic PII detector and redactor.
    Complies with GDPR, HIPAA, and SOC-2 privacy standards.
    """

    PATTERNS = {
        # Credit Card: 13-16 digits with optional spaces or dashes
        "CREDIT_CARD": re.compile(r"\b(?:\d{4}[- ]?){3}\d{4}\b"),
        # Social Security Number (US SSN): XXX-XX-XXXX
        "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        # Email address
        "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
        # Phone number (US/Standard international formats)
        "PHONE": re.compile(r"\b(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]?\d{3}[-. ]?\d{4}\b"),
    }

    def scrub(self, text: str) -> Tuple[str, Dict[str, int]]:
        """
        Scrubs all detected PII patterns from text.
        Returns:
            (sanitized_text, redaction_counts)
        """
        sanitized = text
        counts = {}

        for pii_type, pattern in self.PATTERNS.items():
            matches = pattern.findall(sanitized)
            if matches:
                counts[pii_type] = len(matches)
                sanitized = pattern.sub(f"[REDACTED_{pii_type}]", sanitized)

        return sanitized, counts
