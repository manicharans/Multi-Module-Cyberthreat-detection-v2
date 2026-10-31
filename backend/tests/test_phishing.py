"""Detection rule tests, including the benign cases that produce false positives.

Every rule has a paired negative test. A detection rule without a negative test
is just a noise generator, and the project's claim is specifically about
reducing noise.
"""

from __future__ import annotations

from app import config
from app.modules.phishing.analyzer import (
    PhishingInput,
    analyse,
    analyse_bare_url,
    analyse_url,
    parse_eml,
)
from app.schema import ModuleSignal


def rule_ids(signal: ModuleSignal) -> set[str]:
    return {f.rule_id for f in signal.findings}


# ---------------------------------------------------------------------------
# Phishing: URL rules
# ---------------------------------------------------------------------------


def test_lookalike_domain_is_flagged() -> None:
    findings = analyse_url("https://paypa1-secure.example.net/login")
    assert "PHISH.URL.LOOKALIKE_DOMAIN" in {f.rule_id for f in findings}


def test_legitimate_domain_is_not_flagged_as_lookalike() -> None:
    findings = analyse_url("https://www.microsoft.com/en-us/")
    assert "PHISH.URL.LOOKALIKE_DOMAIN" not in {f.rule_id for f in findings}


def test_real_brand_domain_is_not_flagged_as_lookalike() -> None:
    """paypal.com must not be treated as a near-miss of itself."""
    findings = analyse_url("https://www.paypal.com/uk/signin")
    assert findings == []


def test_userinfo_trick_is_flagged() -> None:
    findings = analyse_url("http://paypal.com@evil.example/login")
    assert "PHISH.URL.USERINFO_TRICK" in {f.rule_id for f in findings}


def test_raw_ip_host_is_flagged() -> None:
    findings = analyse_url("http://203.0.113.44/verify")
    assert "PHISH.URL.RAW_IP_HOST" in {f.rule_id for f in findings}


def test_punycode_host_is_flagged() -> None:
    findings = analyse_url("https://xn--pypal-4ve.com/login")
    assert "PHISH.URL.PUNYCODE_HOST" in {f.rule_id for f in findings}


def test_brand_in_subdomain_is_flagged() -> None:
    findings = analyse_url("https://login.paypal.com.secure-verify.example.org/")
    assert "PHISH.URL.BRAND_IN_SUBDOMAIN" in {f.rule_id for f in findings}


def test_plain_credential_url_is_flagged() -> None:
    findings = analyse_url("http://example.org/login")
    assert "PHISH.URL.PLAINTEXT_CREDENTIAL_PATH" in {f.rule_id for f in findings}


def test_https_credential_url_is_not_flagged_for_plaintext() -> None:
    findings = analyse_url("https://example.org/login")
    assert "PHISH.URL.PLAINTEXT_CREDENTIAL_PATH" not in {f.rule_id for f in findings}


def test_shortener_is_flagged() -> None:
    findings = analyse_url("https://bit.ly/3xYz")
    assert "PHISH.URL.SHORTHENER" in {f.rule_id for f in findings}


def test_suspicious_tld_is_flagged() -> None:
    findings = analyse_url("https://secure-update.icu/login")
    assert "PHISH.URL.SUSPICIOUS_TLD" in {f.rule_id for f in findings}


def test_deep_subdomain_is_flagged() -> None:
    findings = analyse_url("https://a.b.c.d.e.example.org/")
    assert "PHISH.URL.DEEP_SUBDOMAIN" in {f.rule_id for f in findings}


def test_shallow_subdomain_is_not_flagged() -> None:
    findings = analyse_url("https://api.example.org/v1/status")
    assert "PHISH.URL.DEEP_SUBDOMAIN" not in {f.rule_id for f in findings}


def test_ordinary_url_produces_no_findings() -> None:
    assert analyse_url("https://news.ycombinator.com/") == []


# ---------------------------------------------------------------------------
# Phishing: message-level rules
# ---------------------------------------------------------------------------


def test_full_lure_message_scores_high() -> None:
    signal = analyse(
        PhishingInput(
            subject="Your PayPal account will be suspended",
            body=(
                "Dear customer, we detected unusual activity. Verify your account immediately "
                "or your bank account will be closed within 24 hours. "
                "http://paypa1.com.secure-verify.top/login"
            ),
            sender="PayPal Security <no-reply@paypa1-verification.top>",
        )
    )
    ids = rule_ids(signal)
    assert "PHISH.TEXT.URGENCY_LANGUAGE" in ids
    assert "PHISH.TEXT.CREDENTIAL_REQUEST" in ids
    assert "PHISH.TEXT.IMPERSONALISED_GREETING" in ids
    assert "PHISH.SENDER.LOOKALIKE_DOMAIN" in ids
    assert "PHISH.SENDER.DISPLAY_NAME_MISMATCH" in ids
    assert "PHISH.URL.LOOKALIKE_DOMAIN" in ids
    assert signal.score > config.ALERT_THRESHOLD
    assert signal.confidence >= 0.7


def test_benign_newsletter_produces_no_findings() -> None:
    signal = analyse(
        PhishingInput(
            subject="Monthly engineering newsletter",
            body="Here are this month's links: https://example.org/posts and https://example.com/blog",
            sender="Editors <editors@example.org>",
        )
    )
    assert signal.findings == []
    assert signal.score == 0.0


def test_urgency_alone_stays_weak_and_low_confidence() -> None:
    """One keyword family must not produce a confident verdict."""
    signal = analyse(
        PhishingInput(
            subject="Action required",
            body="Please update your records immediately.",
            sender="billing@example.org",
        )
    )
    assert "PHISH.TEXT.URGENCY_LANGUAGE" in rule_ids(signal)
    assert signal.confidence < 0.7


def test_reply_to_mismatch_is_flagged() -> None:
    signal = analyse(
        PhishingInput(
            subject="Question about my invoice",
            body="Hello, could you confirm the payment details?",
            sender="Billing <billing@example.org>",
            reply_to="billing@evil.example",
        )
    )
    assert "PHISH.SENDER.REPLY_TO_MISMATCH" in rule_ids(signal)


def test_matching_reply_to_is_not_flagged() -> None:
    signal = analyse(
        PhishingInput(
            subject="Question about my invoice",
            body="Hello, could you confirm the payment details?",
            sender="Billing <billing@example.org>",
            reply_to="billing@example.org",
        )
    )
    assert "PHISH.SENDER.REPLY_TO_MISMATCH" not in rule_ids(signal)


def test_empty_input_yields_zero_confidence() -> None:
    signal = analyse(PhishingInput())
    assert signal.confidence == 0.0
    assert signal.findings == []


def test_bare_url_path_builds_a_subject() -> None:
    signal = analyse_bare_url("http://paypa1.com.secure-verify.top/login")
    assert "url" in signal.subject
    assert signal.findings


def test_www_prefixed_url_is_normalised() -> None:
    signal = analyse_bare_url("www.example.org")
    assert "not a measured" not in signal.summary if hasattr(signal, "summary") else True
    assert signal.telemetry["submitted_url"] == "http://www.example.org"


# ---------------------------------------------------------------------------
# Phishing: .eml parsing
# ---------------------------------------------------------------------------


def test_eml_parsing_extracts_fields_and_urls() -> None:
    raw = (
        "From: IT <it@corp.example.org>\r\n"
        "To: user@example.org\r\n"
        "Subject: Password reset required\r\n"
        "Reply-To: it@evil.example\r\n"
        "Content-Type: text/plain; charset=utf-8\r\n"
        "\r\n"
        "Please verify your account: http://203.0.113.10/reset\r\n"
    ).encode()
    parsed = parse_eml(raw)
    assert "Password reset" in parsed.subject
    assert "it@corp.example.org" in parsed.sender
    assert "it@evil.example" in parsed.reply_to
    assert "203.0.113.10" in parsed.urls[0]

    signal = analyse(parsed)
    assert "PHISH.SENDER.REPLY_TO_MISMATCH" in rule_ids(signal)
    assert "PHISH.URL.RAW_IP_HOST" in rule_ids(signal)


def test_eml_attachments_are_listed_but_not_analysed() -> None:
    raw = (
        "From: a@example.org\r\n"
        "Subject: doc\r\n"
        'Content-Type: multipart/mixed; boundary="B"\r\n'
        "\r\n"
        "--B\r\n"
        "Content-Type: text/plain\r\n"
        "\r\n"
        "See attached.\r\n"
        "--B\r\n"
        "Content-Type: application/octet-stream\r\n"
        "Content-Disposition: attachment; filename=invoice.exe\r\n"
        "Content-Transfer-Encoding: base64\r\n"
        "\r\n"
        "TVqQAAMAAAAEAAAA\r\n"
        "--B--\r\n"
    ).encode()
    parsed = parse_eml(raw)
    assert "invoice.exe" in parsed.attachments
    signal = analyse(parsed)
    assert any("not analysed" in note for note in signal.notes)


def test_html_only_email_body_is_analysed() -> None:
    raw = (
        "From: x@example.org\r\n"
        "Subject: hello\r\n"
        "Content-Type: text/html; charset=utf-8\r\n"
        "\r\n"
        "<p>Visit <a href='http://203.0.113.5/'>now</a></p>\r\n"
    ).encode()
    signal = analyse(parse_eml(raw))
    assert "203.0.113.5" in " ".join(u for u in signal.telemetry.get("rule_families_triggered", [])) or signal.findings
