"""Tests for kalshi_bot.auth.

Critical invariants:
  1. Signature verifies against its own public key (round-trip).
  2. Signed payload is exactly f"{ts}{METHOD}{path}" — wrong order or
     missing components produce a signature that fails verification.
  3. `path` containing a query string is rejected.
  4. Headers contain the three required keys, all as strings, and the
     timestamp is decimal milliseconds (a 13-digit string in 2026).
"""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from kalshi_bot import auth


def _verify(
    public_key: rsa.RSAPublicKey,
    *,
    signature_b64: str,
    timestamp_ms: int,
    method: str,
    path: str,
) -> None:
    """Helper: verify a signature; raises if invalid."""
    payload = f"{timestamp_ms}{method.upper()}{path}".encode("utf-8")
    public_key.verify(
        base64.b64decode(signature_b64),
        payload,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=hashes.SHA256.digest_size,
        ),
        hashes.SHA256(),
    )


def test_load_private_key_round_trip(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair
    loaded = auth.load_private_key(pem_path)
    assert isinstance(loaded, rsa.RSAPrivateKey)


def test_sign_round_trip_verifies(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    private_key, _ = rsa_keypair
    sig = auth.sign(
        private_key,
        timestamp_ms=1714000000000,
        method="GET",
        path="/trade-api/v2/exchange/status",
    )
    _verify(
        private_key.public_key(),
        signature_b64=sig,
        timestamp_ms=1714000000000,
        method="GET",
        path="/trade-api/v2/exchange/status",
    )


def test_sign_payload_order_matters(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Signing GET /x produces a signature that does NOT verify for POST /x."""
    private_key, _ = rsa_keypair
    sig = auth.sign(
        private_key,
        timestamp_ms=1714000000000,
        method="GET",
        path="/trade-api/v2/exchange/status",
    )
    with pytest.raises(Exception):  # cryptography raises InvalidSignature
        _verify(
            private_key.public_key(),
            signature_b64=sig,
            timestamp_ms=1714000000000,
            method="POST",  # wrong method
            path="/trade-api/v2/exchange/status",
        )


def test_sign_method_is_uppercased(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    private_key, _ = rsa_keypair
    lower = auth.sign(
        private_key,
        timestamp_ms=1714000000000,
        method="get",
        path="/trade-api/v2/exchange/status",
    )
    upper = auth.sign(
        private_key,
        timestamp_ms=1714000000000,
        method="GET",
        path="/trade-api/v2/exchange/status",
    )
    # Both must verify — the canonical signed payload uses uppercase.
    _verify(
        private_key.public_key(),
        signature_b64=lower,
        timestamp_ms=1714000000000,
        method="GET",
        path="/trade-api/v2/exchange/status",
    )
    _verify(
        private_key.public_key(),
        signature_b64=upper,
        timestamp_ms=1714000000000,
        method="GET",
        path="/trade-api/v2/exchange/status",
    )


def test_sign_rejects_query_string(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    private_key, _ = rsa_keypair
    with pytest.raises(auth.SigningError, match="query string"):
        auth.sign(
            private_key,
            timestamp_ms=1714000000000,
            method="GET",
            path="/trade-api/v2/markets?limit=5",
        )


def test_build_auth_headers_shape(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    private_key, _ = rsa_keypair
    headers = auth.build_auth_headers(
        api_key_id="abc-123",
        private_key=private_key,
        method="GET",
        path="/trade-api/v2/portfolio/balance",
        timestamp_ms=1714000000000,
    )
    assert set(headers.keys()) == {
        "KALSHI-ACCESS-KEY",
        "KALSHI-ACCESS-SIGNATURE",
        "KALSHI-ACCESS-TIMESTAMP",
    }
    assert headers["KALSHI-ACCESS-KEY"] == "abc-123"
    assert headers["KALSHI-ACCESS-TIMESTAMP"] == "1714000000000"
    # All header values must be strings (httpx is strict).
    for k, v in headers.items():
        assert isinstance(v, str), f"{k} value is not a string"
    # Signature must verify.
    _verify(
        private_key.public_key(),
        signature_b64=headers["KALSHI-ACCESS-SIGNATURE"],
        timestamp_ms=1714000000000,
        method="GET",
        path="/trade-api/v2/portfolio/balance",
    )


def test_build_auth_headers_timestamp_is_milliseconds(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Catch the most common 401 cause: timestamp in seconds not ms."""
    private_key, _ = rsa_keypair
    headers = auth.build_auth_headers(
        api_key_id="x",
        private_key=private_key,
        method="GET",
        path="/trade-api/v2/exchange/status",
    )
    ts = headers["KALSHI-ACCESS-TIMESTAMP"]
    # In 2026, ms timestamps are 13 digits. Seconds would be 10 digits.
    assert len(ts) == 13, (
        f"Expected 13-digit ms timestamp, got {len(ts)}-digit value {ts!r}. "
        "If this fails the bot will hit 401 on every signed request."
    )
    assert ts.isdigit()
