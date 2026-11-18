"""Phishing rules and offline URL classification for text, URLs, and .eml files.

Rule findings remain named and evidence-backed. The separate URL classifier
adds a probability signal for submitted links; it does not fetch or open them.
A keyword hit is a low-weight signal on purpose: most real emails are benign
and contain some of these words, which is why a phishing verdict should not
rest on one message heuristic.

Input is user-submitted. There is no mailbox connection: that would need
credentials and a live account, and a reviewer demo should not depend on either.
"""

from __future__ import annotations

import email
import email.policy
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qs, urlparse

from ... import config
from ...ml.phishing import predictor as phishing_predictor
from ...schema import Finding, ModuleSignal

MAX_INPUT_CHARS = 200_000
MAX_URLS_SCANNED = 25

_URL_RE = re.compile(r"\bhttps?://[^\s<>\"'\)\]]+", re.IGNORECASE)
_HOMES = ("microsoft", "apple", "google", "amazon", "netflix", "paypal", "linkedin")
_REPLY_MISMATCH_MARKERS = ("reply-to",)


def _round_optional_probability(value: Any) -> float | None:
    return round(value, 4) if value is not None else None


@dataclass
class PhishingInput:
    """Normalised input. Producers: the API layer or the QR module."""

    subject: str = ""
    body: str = ""
    sender: str = ""
    reply_to: str = ""
    urls: list[str] = field(default_factory=list)
    attachments: list[str] = field(default_factory=list)
    headers: dict[str, str] = field(default_factory=dict)
    source_kind: str = "text"
    origin: str | None = None

    def text_blob(self) -> str:
        return "\n".join(
            part
            for part in (self.subject, self.body, self.sender, self.reply_to)
            if part
        )


def _normalise(value: str, limit: int = MAX_INPUT_CHARS) -> tuple[str, list[str]]:
    notes: list[str] = []
    trimmed = value or ""
    if len(trimmed) > limit:
        trimmed = trimmed[:limit]
        notes.append(f"Input truncated to {limit} characters before analysis.")
    return trimmed, notes


def extract_urls(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _URL_RE.finditer(text or ""):
        url = match.group(0).rstrip(".,;:!?")
        if url not in seen:
            seen.add(url)
            found.append(url)
        if len(found) >= MAX_URLS_SCANNED:
            break
    return found


def parse_eml(raw: bytes) -> PhishingInput:
    """Parse an .eml into a PhishingInput, with the text parts flattened.

    Attachment names are recorded but not parsed. A rule that claimed to inspect
    attachment content would be a false claim; the UI states that only text
    parts were analysed.
    """
    message = email.message_from_bytes(raw, policy=email.policy.default)

    body_parts: list[str] = []
    attachments: list[str] = []
    for part in message.walk():
        if part.is_multipart():
            continue
        disposition = part.get_content_disposition()
        filename = part.get_filename()
        if disposition == "attachment" or filename:
            if filename:
                attachments.append(filename)
            continue
        if part.get_content_type() in ("text/plain", "text/html"):
            try:
                body_parts.append(str(part.get_content()))
            except (LookupError, ValueError):
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    body_parts.append(payload.decode(charset, errors="replace"))

    headers = {k: str(v) for k, v in message.items()}
    body = "\n".join(body_parts)
    return PhishingInput(
        subject=str(message.get("Subject", "")),
        body=body,
        sender=str(message.get("From", "")),
        reply_to=str(message.get("Reply-To", "")),
        urls=extract_urls(body),
        attachments=attachments,
        headers=headers,
        source_kind="eml",
    )


def _domain_of(value: str) -> str:
    """Best-effort domain extraction from an address or a URL."""
    if not value:
        return ""
    candidate = value.strip()
    if "@" in candidate:
        candidate = candidate.rsplit("@", 1)[-1]
    if "://" in candidate:
        candidate = urlparse(candidate).hostname or ""
    else:
        candidate = candidate.split("/")[0]
    return candidate.strip().strip("<>").lower()


def _registrable(domain: str) -> str:
    """Approximate the registrable part. Public-suffix aware for common cases."""
    if not domain:
        return ""
    parts = domain.split(".")
    if len(parts) <= 2:
        return domain
    two_part_suffixes = {
        "co.uk", "org.uk", "ac.uk", "com.au", "co.jp", "co.in", "com.br",
        "co.za", "com.sg", "com.hk",
    }
    if ".".join(parts[-2:]) in two_part_suffixes:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _brand_in(domain: str) -> str | None:
    registrable = (_registrable(domain) or "").lower()
    for brand in config.PHISHING_KNOWN_BRANDS:
        token = brand.replace(" ", "").lower()
        if re.search(rf"(^|[.-_]){re.escape(token)}($|[.-_])", registrable):
            return brand
    return None


def _brand_in_host(value: str) -> str | None:
    candidate = (value or "").lower()
    for brand in config.PHISHING_KNOWN_BRANDS:
        token = brand.replace(" ", "").lower()
        if re.search(rf"(^|[.-_]){re.escape(token)}($|[.-_])", candidate):
            return brand
    return None


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            )
        previous = current
    return previous[-1]


def _lookalike_brand(domain: str) -> dict[str, Any] | None:
    """Detect paypa1.com / gmaiI.com style homograph and typo domains."""
    candidate = (domain or "").lower().strip(".")
    if not candidate:
        return None
    if _brand_in(candidate):
        return None

    labels = [part for part in re.split(r"[.-_]", candidate) if part]
    for label in labels:
        if len(label) < 4:
            continue
        for brand in config.PHISHING_KNOWN_BRANDS:
            token = brand.replace(" ", "").lower()
            if label == token:
                continue
            distance = _levenshtein(label, token)
            if 0 < distance <= 1 and abs(len(label) - len(token)) <= 2:
                return {"lookalike_of": brand, "observed_label": label, "edit_distance": distance}
    return None


def analyse_url(url: str) -> list[Finding]:
    findings: list[Finding] = []
    try:
        parsed = urlparse(url if "://" in url else f"http://{url}")
    except ValueError:
        return findings
    host = (parsed.hostname or "").lower()

    if not host:
        return findings

    if _registrable(host) in config.PHISHING_URL_SHORTENERS:
        findings.append(
            Finding(
                rule_id="PHISH.URL.SHORTHENER",
                title="Link goes through a URL shortener",
                detail="The true destination is hidden until the link is opened. This is neutral in "
                "isolation; combined with urgency or credential wording it raises concern.",
                observation={"host": host, "shortener": _registrable(host)},
                weight=0.35,
            )
        )

    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    if tld in config.PHISHING_SUSPICIOUS_TLDS:
        findings.append(
            Finding(
                rule_id="PHISH.URL.SUSPICIOUS_TLD",
                title=f"Host uses a TLD frequently abused for phishing: .{tld}",
                detail="Free or heavily-abused TLDs are over-represented in phishing. Most legitimate "
                "businesses do not choose them, though individuals and small projects do.",
                observation={"host": host, "tld": tld},
                weight=0.4,
            )
        )

    if host.startswith("xn--") or "xn--" in host:
        findings.append(
            Finding(
                rule_id="PHISH.URL.PUNYCODE_HOST",
                title="Host uses punycode internationalised encoding",
                detail="Punycode is legitimate for international domains but is also used to render "
                "lookalike hostnames. Review the rendered form of the address.",
                observation={"host": host},
                weight=0.5,
            )
        )

    lookalike = _lookalike_brand(host)
    if lookalike:
        findings.append(
            Finding(
                rule_id="PHISH.URL.LOOKALIKE_DOMAIN",
                title=f"Domain closely resembles {lookalike['lookalike_of']} but is not it",
                detail="A character-level near match to a well-known brand is a strong indicator of "
                "impersonation. This is one of the higher-value rules in this module.",
                observation={"host": host, **lookalike},
                weight=0.85,
            )
        )

    brand = _brand_in_host(host)
    registrable = _registrable(host)
    if brand and registrable and brand not in registrable:
        findings.append(
            Finding(
                rule_id="PHISH.URL.BRAND_IN_SUBDOMAIN",
                title=f"Brand name appears in the subdomain, not the registrable domain",
                detail=f"'{brand}' appears in the host but ownership of the registrable domain is "
                "something else. Pattern used to impersonate well-known services.",
                observation={"host": host, "brand": brand, "registrable": registrable},
                weight=0.7,
            )
        )

    if parsed.scheme == "http" and re.search(r"(login|signin|verify|secure|account)", url, re.I):
        findings.append(
            Finding(
                rule_id="PHISH.URL.PLAINTEXT_CREDENTIAL_PATH",
                title="Credential-related path served over plain HTTP",
                detail="Credentials submitted over HTTP can be read in transit. A real service "
                "handling a login would use HTTPS.",
                observation={"scheme": parsed.scheme, "path": parsed.path},
                weight=0.6,
            )
        )

    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        findings.append(
            Finding(
                rule_id="PHISH.URL.RAW_IP_HOST",
                title="Link points at a bare IP address instead of a hostname",
                detail="Legitimate services are rarely addressed by raw IP for user-facing links. "
                "Common in payment and credential-harvesting lures.",
                observation={"host": host},
                weight=0.55,
            )
        )

    subdomain_depth = host.count(".") - 1
    if subdomain_depth >= config.PHISHING_SUBDOMAIN_DEPTH:
        findings.append(
            Finding(
                rule_id="PHISH.URL.DEEP_SUBDOMAIN",
                title=f"Host has {subdomain_depth} subdomain levels",
                detail="Deep subdomain chains push the real destination out of sight in the address "
                "bar and are used to make a malicious domain look like a familiar one.",
                observation={"host": host, "depth": subdomain_depth},
                weight=0.4,
            )
        )

    if "@" in (parsed.netloc or ""):
        findings.append(
            Finding(
                rule_id="PHISH.URL.USERINFO_TRICK",
                title="URL contains an @ before the host, hiding the real destination",
                detail="Everything before the @ is a username; browsers ignore it. "
                "paypal.com@evil.example displays as paypal.com in many clients.",
                observation={"netloc": parsed.netloc},
                weight=0.9,
            )
        )

    query = parse_qs(parsed.query or "")
    for key in ("redirect", "next", "url", "dest", "continue"):
        if key in {k.lower() for k in query}:
            findings.append(
                Finding(
                    rule_id="PHISH.URL.REDIRECT_PARAMETER",
                    title=f"URL contains a '{key}' redirect parameter",
                    detail="A redirect parameter can send a user to a different destination after a "
                    "trustworthy-looking click. Legitimate sites use them too, so verify the target.",
                    observation={"parameter": key, "value": query.get(key, [""])[0][:200]},
                    weight=0.45,
                )
            )
            break

    return findings


def _domain_of_address(value: str) -> str:
    return _domain_of(value)


def analyse(data: PhishingInput) -> ModuleSignal:
    """Score an email, a bare URL, or free text against named phishing rules."""
    notes: list[str] = []
    body, body_notes = _normalise(data.body)
    subject, _ = _normalise(data.subject, 5_000)
    sender, _ = _normalise(data.sender, 5_000)
    reply_to, _ = _normalise(data.reply_to, 5_000)
    notes.extend(body_notes)

    blob = "\n".join(part for part in (subject, body) if part)
    lowered = blob.lower()
    findings: list[Finding] = []

    # --- Text rules ---------------------------------------------------------
    urgency_hits = [t for t in config.PHISHING_URGENCY_TERMS if t in lowered]
    if urgency_hits:
        findings.append(
            Finding(
                rule_id="PHISH.TEXT.URGENCY_LANGUAGE",
                title="Message uses pressure or deadline language",
                detail="Urgency is a standard social-engineering device. It is also common in "
                "legitimate billing and security notices, so it is weighted low.",
                observation={"matched_terms": urgency_hits[:6], "match_count": len(urgency_hits)},
                weight=0.3,
            )
        )

    credential_hits = [t for t in config.PHISHING_CREDENTIAL_TERMS if t in lowered]
    if credential_hits:
        findings.append(
            Finding(
                rule_id="PHISH.TEXT.CREDENTIAL_REQUEST",
                title="Message asks the reader to verify or update credentials",
                detail="Asking a user to re-enter credentials is the defining behaviour of a "
                "credential-harvesting message, though genuine security notices exist.",
                observation={"matched_terms": credential_hits[:6]},
                weight=0.45,
            )
        )

    greeting_hits = [g for g in config.PHISHING_GREETINGS if g in lowered]
    if greeting_hits:
        findings.append(
            Finding(
                rule_id="PHISH.TEXT.IMPERSONALISED_GREETING",
                title="Generic greeting instead of the reader's name",
                detail="A sender who cannot address you personally is usually sending at scale.",
                observation={"matched_greetings": greeting_hits[:4]},
                weight=0.25,
            )
        )

    financial_hits = [f for f in config.PHISHING_FINANCIAL_TERMS if f in lowered]
    if financial_hits:
        findings.append(
            Finding(
                rule_id="PHISH.TEXT.FINANCIAL_BAIT",
                title="Message references bank, payment, or credential data",
                detail="Financial context raises the stakes for the reader and is the most common "
                "motivation for this attack type.",
                observation={"matched_terms": financial_hits[:6]},
                weight=0.3,
            )
        )

    # --- Sender rules -------------------------------------------------------
    sender_domain = _domain_of_address(sender)
    if sender_domain:
        sender_lookalike = _lookalike_brand(sender_domain)
        if sender_lookalike:
            findings.append(
                Finding(
                    rule_id="PHISH.SENDER.LOOKALIKE_DOMAIN",
                    title=f"Sender domain resembles {sender_lookalike['lookalike_of']}",
                    detail="Display names are chosen by the sender and prove nothing; the domain is "
                    "the part that must be verified.",
                    observation={"sender_domain": sender_domain, **sender_lookalike},
                    weight=0.9,
                )
            )
        sender_brand = _brand_in(sender_domain)
        if sender_brand and _registrable(sender_domain) != sender_brand:
            findings.append(
                Finding(
                    rule_id="PHISH.SENDER.BRAND_IN_SUBDOMAIN",
                    title="Sender address places a brand name in the subdomain",
                    detail="Pay attention to which domain actually owns the mailbox.",
                    observation={"sender_domain": sender_domain, "brand": sender_brand},
                    weight=0.75,
                )
            )
        if sender_brand and subject:
            known_home = [h for h in _HOMES if h in sender_domain]
            if not known_home and subject.lower().find(sender_brand) == -1:
                pass

        if reply_to:
            reply_domain = _domain_of_address(reply_to)
            if reply_domain and reply_domain != sender_domain:
                findings.append(
                    Finding(
                        rule_id="PHISH.SENDER.REPLY_TO_MISMATCH",
                        title="Reply-To domain differs from the sending domain",
                        detail="A mismatch means replies and any further correspondence go to a "
                        "different, attacker-controlled domain. This is a strong indicator.",
                        observation={"from_domain": sender_domain, "reply_to_domain": reply_domain},
                        weight=0.8,
                    )
                )

        display = re.match(r"^\s*\"?([^\"<]*?)\"?\s*<", sender)
        if display:
            display_name = display.group(1).strip().lower()
            display_brand = next(
                (b for b in config.PHISHING_KNOWN_BRANDS if b in display_name), None
            )
            if display_brand and display_brand not in sender_domain:
                findings.append(
                    Finding(
                        rule_id="PHISH.SENDER.DISPLAY_NAME_MISMATCH",
                        title=f"Display name claims {display_brand} but the domain is unrelated",
                        detail="The display name is free text and is the easiest part of a message "
                        "to forge, so a mismatch is a classic impersonation pattern.",
                        observation={
                            "display_name": display.group(1).strip(),
                            "claimed_brand": display_brand,
                            "actual_domain": sender_domain,
                        },
                        weight=0.7,
                    )
                )

    # --- URL rules ----------------------------------------------------------
    urls = list(dict.fromkeys(data.urls + extract_urls(blob)))
    url_findings: list[Finding] = []
    for url in urls[:MAX_URLS_SCANNED]:
        url_findings.extend(analyse_url(url))
    findings.extend(url_findings)

    model_predictions = phishing_predictor.predict_urls(urls[:MAX_URLS_SCANNED])
    if urls and not model_predictions:
        model_status = phishing_predictor.model_status()
        if model_status["status"] == "unavailable":
            notes.append(f"ML URL classifier unavailable: {model_status['detail']}")
        else:
            raise RuntimeError("The loaded Olaroti phishing model returned no predictions.")
    elif any(prediction.get("model_applied") for prediction in model_predictions):
        notes.append(
            "Olaroti Random Forest probabilities are supporting evidence, not calibrated "
            "confidence. Reported validation metrics are dataset-specific, not live accuracy."
        )
        for prediction in model_predictions:
            if prediction["decision"] == "phishing":
                findings.append(
                    Finding(
                        rule_id="PHISH.ML.OLAROTI",
                        title="Olaroti ML classifier predicts phishing",
                        detail=(
                            "The Olaroti Random Forest classified this URL as phishing. "
                            "Its probability is supporting evidence only and is not a "
                            "validated decision threshold or proof of phishing."
                        ),
                        observation={
                            "url": prediction["url"],
                            "predicted_class": prediction["predicted_class"],
                            "prediction": prediction["prediction"],
                            "phishing_probability": prediction["phishing_probability"],
                            "benign_probability": prediction["benign_probability"],
                            "model": prediction["model"],
                        },
                        weight=0.85,
                    )
                )

    if len(urls) > MAX_URLS_SCANNED:
        notes.append(
            f"{len(urls)} links were present; only the first {MAX_URLS_SCANNED} were analysed."
        )

    if data.attachments:
        notes.append(
            f"{len(data.attachments)} attachment(s) detected: "
            f"{', '.join(data.attachments[:5])}. Attachment content was not analysed; "
            "this module does not execute or inspect files."
        )

    raw_score = 0.0
    for finding in findings:
        raw_score += finding.weight * config.PHISHING_SCORE_PER_SIGNAL
    score = min(config.PHISHING_SCORE_CAP, raw_score)

    heuristic_findings = [
        finding for finding in findings if finding.rule_id != "PHISH.ML.OLAROTI"
    ]
    if not heuristic_findings:
        notes.append(
            "No rule-based phishing heuristics matched. This is not a guarantee of legitimacy: a "
            "well-crafted message can avoid every rule here, and a compromised real "
            "account would pass this check."
        )

    # Confidence reflects evidence quality, not suspicion. Several independent
    # rule families hitting is more trustworthy than one keyword match.
    rule_families = {
        finding.rule_id.rsplit(".", 1)[0] for finding in heuristic_findings
    }
    confidence = 0.55
    if len(rule_families) >= 3:
        confidence = 0.85
    elif len(rule_families) == 2:
        confidence = 0.7
    elif url_findings and not data.body:
        confidence = 0.5
    if not data.body and not data.subject and not data.urls:
        confidence = 0.0
        notes.append("No analysable content was provided.")

    subject_label = data.subject or (urls[0] if urls else "submitted content")
    subject_prefix = "url" if data.source_kind == "url" else "message"

    return ModuleSignal(
        module=config.MODULE_PHISHING,
        subject=f"{subject_prefix}:{subject_label[:80]}",
        findings=findings,
        score=score,
        confidence=round(confidence, 4),
        is_derived=data.origin is not None,
        derived_from=data.origin,
        collector=(
            "transparent phishing rules + Olaroti Random Forest"
            if model_predictions
            else "transparent heuristics"
        ),
        notes=notes,
        telemetry={
            "source_kind": data.source_kind,
            "url_count": len(urls),
            "attachment_count": len(data.attachments),
            "rule_families_triggered": sorted(rule_families),
            "from_domain": sender_domain or None,
            "ml_url_predictions": [
                {
                    "url": prediction["url"],
                    "predicted_class": prediction["predicted_class"],
                    "prediction": prediction["prediction"],
                    "phishing_probability": _round_optional_probability(
                        prediction["phishing_probability"]
                    ),
                    "benign_probability": _round_optional_probability(
                        prediction["benign_probability"]
                    ),
                    "decision": prediction["decision"],
                    "model": prediction["model"],
                    "model_applied": prediction.get("model_applied", True),
                }
                for prediction in model_predictions
            ],
        },
    )


def looks_like_url(text: str) -> bool:
    candidate = (text or "").strip()
    if not candidate or "\n" in candidate or " " in candidate:
        return False
    return bool(re.match(r"^(https?://|www\.)", candidate, re.IGNORECASE))


def analyse_bare_url(url: str) -> ModuleSignal:
    """Convenience path for URL-only submissions."""
    candidate = url.strip()
    if candidate.lower().startswith("www."):
        candidate = f"http://{candidate}"
    data = PhishingInput(
        body="",
        urls=[candidate],
        subject=candidate,
        source_kind="url",
    )
    signal = analyse(data)
    signal.telemetry["submitted_url"] = candidate
    signal.telemetry["analysed_at"] = datetime.now(timezone.utc).isoformat()
    return signal
