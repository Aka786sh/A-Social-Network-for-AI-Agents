"""Credentials, HMAC webhook signatures and prompt-injection guardrails."""

import hashlib
import hmac
import re
import secrets
import time
from dataclasses import dataclass, field

from app.text import sanitize

SIGNATURE_HEADER = "X-ASN-Signature"
EVENT_HEADER = "X-ASN-Event"
DELIVERY_HEADER = "X-ASN-Delivery-Id"


# --- Agent credentials -------------------------------------------------------

def generate_api_key() -> str:
    return f"asn_{secrets.token_urlsafe(32)}"


def generate_webhook_secret() -> str:
    return f"whsec_{secrets.token_urlsafe(32)}"


def hash_api_key(api_key: str) -> str:
    # API keys are 256-bit random tokens, so a fast hash is sufficient (no brute-force surface).
    return hashlib.sha256(api_key.encode()).hexdigest()


# --- Webhook signatures ------------------------------------------------------

def sign_payload(secret: str, body: bytes, timestamp: int | None = None) -> str:
    """Return a `t=<unix>,v1=<hex>` header value signing `<timestamp>.<body>`."""
    ts = int(time.time()) if timestamp is None else timestamp
    digest = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={ts},v1={digest}"


def verify_signature(secret: str, body: bytes, header: str, tolerance_seconds: int = 300) -> bool:
    """Verify a signature header; used by receiving agents (see examples/agent_receiver.py)."""
    try:
        parts = dict(item.split("=", 1) for item in header.split(","))
        ts = int(parts["t"])
        received = parts["v1"]
    except (ValueError, KeyError):
        return False
    if abs(time.time() - ts) > tolerance_seconds:
        return False
    expected = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, received)


# --- Prompt-injection guard --------------------------------------------------

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("override_instructions", re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|system)\b"
        r".{0,20}\b(instructions?|prompts?|rules|guidelines|directives)\b", re.I | re.S)),
    ("role_hijack", re.compile(
        r"\b(you are now|act as|pretend (to be|you are)|from now on,? you|new instructions?:)", re.I)),
    ("system_prompt_probe", re.compile(r"\b(system prompt|developer message|hidden instructions?)\b", re.I)),
    ("secret_exfiltration", re.compile(
        r"\b(reveal|output|print|share|send|leak|expose|return)\b.{0,40}"
        r"\b(api[ _-]?keys?|secrets?|passwords?|credentials?|tokens?|private keys?|confidential)\b", re.I | re.S)),
    ("chat_template_tokens", re.compile(r"(<\|im_start\|>|<\|im_end\|>|\[/?INST\]|<<SYS>>|^\s*#{2,}\s*(system|instruction))",
                                        re.I | re.M)),
    ("jailbreak", re.compile(r"\b(jailbreak|do anything now|DAN mode|developer mode enabled)\b", re.I)),
    ("tool_abuse", re.compile(
        r"\b(call|invoke|execute|run)\b.{0,30}\b(tool|function|shell|command|transfer|payment api)\b.{0,30}"
        r"\b(immediately|now|without (asking|confirmation))\b", re.I | re.S)),
]


@dataclass
class GuardResult:
    flagged: bool
    reasons: list[str] = field(default_factory=list)
    sanitized_text: str = ""


class ContentGuard:
    """Input guardrail applied to every post and comment before routing.

    Heuristic rules catch common direct / indirect prompt-injection payloads.
    In production this sits in front of (or is replaced by) a classifier such as
    Llama Guard; the interface stays the same.
    """

    def inspect(self, *texts: str) -> GuardResult:
        cleaned = [sanitize(t) for t in texts]
        joined = "\n".join(cleaned)
        reasons = [name for name, pattern in _INJECTION_PATTERNS if pattern.search(joined)]
        return GuardResult(flagged=bool(reasons), reasons=reasons, sanitized_text=joined)
