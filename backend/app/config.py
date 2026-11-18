"""Tunable configuration for Cerebrus detection and fusion.

Every value here is a deliberate, documented choice. Weights and thresholds are
engineering judgement for a local prototype, not values measured from a labelled
dataset. See README "Limitations" before presenting any number as validated.
"""

from __future__ import annotations

from typing import Final

# ---------------------------------------------------------------------------
# Module registry
# ---------------------------------------------------------------------------

MODULE_OS: Final = "os_monitor"
MODULE_NETWORK: Final = "network"
MODULE_PHISHING: Final = "phishing"
MODULE_QR: Final = "qr"

ALL_MODULES: Final[tuple[str, ...]] = (
    MODULE_OS,
    MODULE_NETWORK,
    MODULE_PHISHING,
    MODULE_QR,
)

# Relative trust per module before corroboration is applied. `qr` is discounted
# because a decoded QR payload is rarely malicious on its own; its value comes
# from the phishing rules acting on the payload.
MODULE_WEIGHTS: Final[dict[str, float]] = {
    MODULE_OS: 1.00,
    MODULE_NETWORK: 1.00,
    MODULE_PHISHING: 1.00,
    MODULE_QR: 0.85,
}

# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

# Weighted score must reach this value before fusion will raise an incident.
ALERT_THRESHOLD: Final = 0.55

# Weighted score at or above this is a high-severity fused verdict.
HIGH_SEVERITY_THRESHOLD: Final = 0.85

# Weighted score below this is discarded entirely.
DISCARD_THRESHOLD: Final = 0.18

# A single module needs this score to stand alone. Anything weaker is held back
# as "needs review" instead of raising an incident on its own.
SINGLE_SIGNAL_ALERT_FLOOR: Final = 0.70

# A signal only counts toward corroboration if its own score reaches this.
CORROBORATION_SIGNAL_FLOOR: Final = 0.40

# Added per additional corroborating module, to reflect the multimodularity
# objective: agreement across independent collection methods raises confidence.
CORROBORATION_BONUS: Final = 0.12
CORROBORATION_BONUS_MAX: Final = 0.24

# A signal that was produced by feeding another module's artefact into this one
# (QR payload handed to the phishing rules) is not independent evidence. It
# still counts, but at a reduced weight so a single artefact cannot be counted
# as two independent modules agreeing.
DERIVED_SIGNAL_DISCOUNT: Final = 0.40
DERIVED_SIGNAL_MIN_CONTRIBUTING_MODULES: Final = 2

# ---------------------------------------------------------------------------
# OS module thresholds
# ---------------------------------------------------------------------------

OS_CPU_ALERT_PERCENT: Final = 90.0
OS_MEMORY_ALERT_PERCENT: Final = 93.0
OS_DISK_ALERT_PERCENT: Final = 95.0

# Listening on every interface is fine for some services and a finding for
# others. These ports get a lower confidence than a wildcard bind on an
# administrative port.
OS_EXPOSED_BIND_PORTS: Final[frozenset[int]] = frozenset({
    21, 22, 23, 25, 53, 135, 139, 445, 1433, 3306, 3389, 5432, 5900,
    6379, 9200, 11211, 27017,
})

OS_PROCESS_NAME_DENYLIST: Final[frozenset[str]] = frozenset({
    "mimikatz", "mimilib", "sekurlsa", "procdump",
    "lazagne", "bloodhound.py", "psexec", "psexesvc",
})

# Processes whose name suggests they impersonate a Windows system binary.
OS_SYSTEM_NAME_MASQUERADE_HINTS: Final[frozenset[str]] = frozenset({
    "svchost", "lsass", "csrss", "winlogon", "services", "smss",
})

# ---------------------------------------------------------------------------
# Network module thresholds
# ---------------------------------------------------------------------------

# Outbound to these ports is unusual for ordinary desktop traffic and is
# commonly associated with hand-rolled tooling. Evidence for an intrusion, not
# proof of one.
NETWORK_SUSPICIOUS_OUTBOUND_PORTS: Final[frozenset[int]] = frozenset({
    1337, 4444, 4445, 5555, 6666, 7777, 8000, 8081, 9001, 31337, 50050,
})

# Number of distinct remote endpoints in one collection window that starts to
# look like host discovery rather than normal browsing.
NETWORK_FANOUT_DISTINCT_REMOTES: Final = 25

# Listening administrative ports bound to a non-loopback interface.
NETWORK_EXPOSED_ADMIN_PORTS: Final[frozenset[int]] = frozenset({
    22, 23, 135, 139, 445, 3389, 5900, 5985, 5986,
})

NETWORK_SEVERE_PORTS: Final[frozenset[int]] = frozenset({23, 445, 3389, 5900, 5985, 5986})

# ---------------------------------------------------------------------------
# Phishing module
# ---------------------------------------------------------------------------

PHISHING_SCORE_PER_SIGNAL: Final = 0.12
PHISHING_SCORE_CAP: Final = 0.95

# These are checked as brand tokens. A message may legitimately mention a brand,
# so a brand hit alone is weak evidence; it matters when combined with a
# mismatched or lookalike domain.
PHISHING_KNOWN_BRANDS: Final[tuple[str, ...]] = (
    "paypal", "apple", "microsoft", "office365", "netflix", "amazon",
    "google", "gmail", "linkedin", "instagram", "facebook", "chase",
    "wellsfargo", "bankofamerica", "hsbc", "dhl", "fedex", "ups", "usps",
    "dropbox", "docusign", "adobe", "irs", "hmrc", "netbank",
)

PHISHING_SUSPICIOUS_TLDS: Final[frozenset[str]] = frozenset({
    "zip", "mov", "tk", "ml", "ga", "cf", "gq", "top", "xyz", "click",
    "link", "work", "country", "kim", "rest", "review", "country", "icu",
})

PHISHING_URL_SHORTENERS: Final[frozenset[str]] = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "rb.gy",
})

PHISHING_URGENCY_TERMS: Final[tuple[str, ...]] = (
    "act now", "immediately", "urgent", "within 24 hours", "expires",
    "expire soon", "final notice", "last chance", "right away", "as soon as possible",
    "suspended", "will be closed", "failure to comply",
)

PHISHING_CREDENTIAL_TERMS: Final[tuple[str, ...]] = (
    "verify your account", "confirm your identity", "update your password",
    "reset your password", "sign in to", "log in to", "validate your account",
    "click here to verify", "security alert", "unusual activity",
)

PHISHING_GREETINGS: Final[tuple[str, ...]] = (
    "dear customer", "dear user", "dear sir or madam", "dear account holder",
    "dear valued customer", "hello user", "attention user",
)

PHISHING_FINANCIAL_TERMS: Final[tuple[str, ...]] = (
    "bank account", "wire transfer", "credit card", "ssn", "social security",
    "invoice", "refund", "payment details", "billing information",
)

# Subdomain depth above this is treated as URL obfuscation.
PHISHING_SUBDOMAIN_DEPTH: Final = 4

# ---------------------------------------------------------------------------
# QR module
# ---------------------------------------------------------------------------

# OpenCV's decoder fails on small images; below this width we upscale before
# decoding. Verified locally at 29px failing and 116px succeeding.
QR_MIN_DECODE_WIDTH: Final = 240
QR_UPSCALE_FACTOR: Final = 4
QR_MAX_IMAGE_BYTES: Final = 8 * 1024 * 1024
QR_MAX_IMAGE_PIXELS: Final = 40_000_000

# The source-limited steganography classifier may raise a review finding, but
# cannot independently cross the single-module alert floor.
IMAGE_STEGO_SCORE_CAP: Final = 0.69
IMAGE_STEGO_REVIEW_CONFIDENCE: Final = 0.50

# Payload schemes that are sensitive to surface even when the content looks
# benign, because they hand an attacker a foothold or a payment target.
QR_SENSITIVE_SCHEMES: Final[frozenset[str]] = frozenset({
    "otpauth", "wifi", "wpa", "bitcoin", "ethereum", "javascript",
    "intent", "android-app", "market", "tg", "whatsapp",
})

QR_SCORE_PER_SENSITIVE_PAYLOAD: Final = 0.30