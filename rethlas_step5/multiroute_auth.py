"""HMAC primitives for evidence approvals and history attestations."""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re

from .multiroute import MultirouteError, canonical_bytes


def _require_key(key) -> bytes:
    if type(key) is not bytes or len(key) < 32:
        raise MultirouteError("signing key must be explicit bytes of at least 32 bytes")
    return key


def _b64url_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise MultirouteError("invalid attestation token")
    try:
        return base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MultirouteError("invalid attestation token") from exc


def sign_attestation(payload: dict, key: bytes) -> str:
    """Sign canonical JSON with HMAC-SHA256 using unpadded base64url."""
    key = _require_key(key)
    if not isinstance(payload, dict):
        raise MultirouteError("attestation payload must be an object")
    try:
        body = canonical_bytes(payload)
    except (TypeError, ValueError) as exc:
        raise MultirouteError("attestation payload is not canonical JSON") from exc
    signature = hmac.new(key, body, hashlib.sha256).digest()
    return _b64url_encode(body) + "." + _b64url_encode(signature)


def verify_attestation(token: str, key: bytes) -> dict:
    """Verify a token and return its payload, failing closed on any defect."""
    key = _require_key(key)
    if not isinstance(token, str) or token.count(".") != 1:
        raise MultirouteError("invalid attestation token")
    encoded_payload, encoded_signature = token.split(".")
    body = _b64url_decode(encoded_payload)
    signature = _b64url_decode(encoded_signature)
    expected = hmac.new(key, body, hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected):
        raise MultirouteError("attestation signature mismatch")
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise MultirouteError("invalid attestation payload") from exc
    if not isinstance(payload, dict):
        raise MultirouteError("attestation payload must be an object")
    try:
        canonical = canonical_bytes(payload)
    except (TypeError, ValueError) as exc:
        raise MultirouteError("attestation payload is not canonical JSON") from exc
    if not hmac.compare_digest(body, canonical):
        raise MultirouteError("attestation payload is not canonical JSON")
    return payload
