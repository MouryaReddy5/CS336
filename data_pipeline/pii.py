"""Mask email addresses, US phone numbers and IPv4 addresses with regular expressions.

Each function returns ``(masked_text, number_of_replacements)``. The replacement strings
are the ones the assignment specifies.

These are deliberately simple patterns. Regexes cannot tell a phone number from any other
10-digit number, or an IPv4 address from a four-part version string ("1.2.3.4"), so
both kinds of false positive are expected; the README reports how often they happened in
a sample. Masking a non-PII number is a cheap error for pre-training data; missing real
PII is the more costly one, so the patterns lean towards recall.
"""

from __future__ import annotations

import re

EMAIL_TOKEN = "|||EMAIL_ADDRESS|||"
PHONE_TOKEN = "|||PHONE_NUMBER|||"
IP_TOKEN = "|||IP_ADDRESS|||"

# local part: the characters RFC 5322 allows in practice (no quoted strings);
# domain: one or more dot-separated labels, ending in an alphabetic TLD. Requiring the
# match to end on TLD letters means a sentence-final period is not swallowed.
_EMAIL = re.compile(
    r"(?<![\w.+-])"  # don't start in the middle of a longer token
    r"[A-Za-z0-9][A-Za-z0-9._%+-]*"
    r"@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,24}"
    r"(?![\w-])"
)

# US/NANP numbers: optional +1 / 1 country code, a 3-digit area code (optionally in
# parentheses), then 3 + 4 digits, with optional single separators (space, dot, dash).
# The look-arounds stop it from firing inside longer digit runs such as 16-digit card
# numbers or timestamps. NANP rules (area code and exchange cannot start with 0 or 1) are
# *not* enforced: many real-world strings, and the assignment's own examples, break them.
_PHONE = re.compile(
    r"(?<![\w+])"
    r"(?:\+?1[\s.-]?)?"
    r"(?:\(\d{3}\)|\d{3})"
    r"[\s.-]?\d{3}[\s.-]?\d{4}"
    r"(?![\w])"
)

_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
# four octets; not preceded by a digit or "digit." and not followed by a digit or ".digit",
# so "1.2.3.4.5" and "11.2.3.4" fragments are not matched but "at 1.2.3.4." is.
_IPV4 = re.compile(rf"(?<![\d.])(?<!\d\.){_OCTET}(?:\.{_OCTET}){{3}}(?!\d|\.\d)")


def mask_emails(text: str) -> tuple[str, int]:
    return _EMAIL.subn(EMAIL_TOKEN, text)


def mask_phone_numbers(text: str) -> tuple[str, int]:
    return _PHONE.subn(PHONE_TOKEN, text)


def mask_ips(text: str) -> tuple[str, int]:
    return _IPV4.subn(IP_TOKEN, text)


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    """All three, emails first (an address can contain digit runs that look like a phone
    number), then IPs (so a dotted quad is never half-eaten by the phone pattern)."""
    text, ne = mask_emails(text)
    text, ni = mask_ips(text)
    text, np_ = mask_phone_numbers(text)
    return text, {"email": ne, "ip": ni, "phone": np_}


def find_pii(text: str) -> dict[str, list[str]]:
    """The raw matches, for spot-checking false positives."""
    return {"email": _EMAIL.findall(text), "ip": _IPV4.findall(text), "phone": _PHONE.findall(text)}
