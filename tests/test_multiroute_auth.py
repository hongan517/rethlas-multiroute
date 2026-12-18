import base64
import hashlib
import hmac

import pytest

from rethlas_step5.multiroute import MultirouteError, canonical_bytes
from rethlas_step5.multiroute_auth import sign_attestation, verify_attestation


KEY = b"offline-test-attestation-key-32bytes!"


def _b64url(value):
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def test_attestation_token_uses_canonical_json_and_hmac_sha256():
    payload = {"z": "证明", "a": [1, True, None]}
    expected = (_b64url(canonical_bytes(payload)) + "."
                + _b64url(hmac.new(KEY, canonical_bytes(payload), hashlib.sha256).digest()))
    token = sign_attestation(payload, KEY)
    assert token == expected
    assert verify_attestation(token, KEY) == payload


@pytest.mark.parametrize("key", [None, "k" * 32, b"", b"k" * 31])
def test_attestation_requires_explicit_bytes_key_of_at_least_32_bytes(key):
    with pytest.raises(MultirouteError, match="key"):
        sign_attestation({"actual": {}}, key)


@pytest.mark.parametrize("token", [
    "",
    "not-a-token",
    "%%%.***",
    "e30.invalid",
    "e30." + "A" * 42 + ".extra",
])
def test_attestation_rejects_malformed_tokens(token):
    with pytest.raises(MultirouteError, match="attestation"):
        verify_attestation(token, KEY)


def test_attestation_rejects_tampering_and_wrong_key():
    token = sign_attestation({"source": "history", "actual": {"verdict": "correct"}}, KEY)
    payload_part, signature = token.split(".")
    tampered = ("A" if payload_part[0] != "A" else "B") + payload_part[1:] + "." + signature
    with pytest.raises(MultirouteError, match="attestation"):
        verify_attestation(tampered, KEY)
    with pytest.raises(MultirouteError, match="attestation"):
        verify_attestation(token, b"x" * 32)
    with pytest.raises(MultirouteError, match="key"):
        verify_attestation(token, b"short")


def test_attestation_rejects_padded_non_urlsafe_token_encoding():
    token = sign_attestation({"source": "history"}, KEY)
    payload, signature = token.split(".")
    with pytest.raises(MultirouteError, match="attestation"):
        verify_attestation(payload + "." + signature + "=", KEY)


def test_attestation_rejects_non_object_payload():
    token = _b64url(b"[]") + "." + _b64url(hmac.new(KEY, b"[]", hashlib.sha256).digest())
    with pytest.raises(MultirouteError, match="object"):
        verify_attestation(token, KEY)
