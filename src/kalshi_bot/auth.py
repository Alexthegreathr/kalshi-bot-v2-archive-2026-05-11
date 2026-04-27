"""Kalshi RSA-PSS request signing.

Pure module: no HTTP, no logging of secrets, no global state. All
inputs are explicit. The header builder lets `client.py` stay
HTTP-only and keeps signing testable in isolation.

Signing scheme per Kalshi docs:
- Algorithm: RSA-PSS with MGF1+SHA256, salt_length = digest length (32)
- String to sign: f"{timestamp_ms}{METHOD}{path_no_query}"
  Note: query string is EXCLUDED from the signed path.
- Signature: base64-encoded raw signature bytes
- Headers: KALSHI-ACCESS-KEY, KALSHI-ACCESS-SIGNATURE, KALSHI-ACCESS-TIMESTAMP
- Timestamp: unix epoch in milliseconds, as a string

Source: https://docs.kalshi.com/getting_started/api_keys.md
"""

from __future__ import annotations

import base64
import time
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa


class SigningError(RuntimeError):
    """Raised when key loading or signing fails for a reason worth surfacing."""


def load_private_key(path: Path) -> rsa.RSAPrivateKey:
    """Load an unencrypted RSA private key from a PEM file.

    Refuses to load anything that is not an RSA private key — Kalshi's
    signing scheme is RSA-only and a wrong key type would fail at
    sign-time with a confusing error.
    """
    try:
        pem_bytes = path.read_bytes()
    except OSError as exc:
        raise SigningError(f"Cannot read private key at {path}: {exc}") from exc

    try:
        key = serialization.load_pem_private_key(pem_bytes, password=None)
    except (ValueError, TypeError) as exc:
        raise SigningError(
            f"Private key at {path} could not be parsed as PEM. "
            "Is the file unencrypted and in PEM format?"
        ) from exc

    if not isinstance(key, rsa.RSAPrivateKey):
        raise SigningError(
            f"Private key at {path} is not RSA. Kalshi requires RSA-PSS signing."
        )
    return key


def now_ms() -> int:
    """Return the current unix timestamp in milliseconds.

    Wrapped in a function so tests can monkeypatch a fixed value.
    """
    return int(time.time() * 1000)


def sign(
    private_key: rsa.RSAPrivateKey,
    *,
    timestamp_ms: int,
    method: str,
    path: str,
) -> str:
    """Produce a base64-encoded RSA-PSS signature for one Kalshi request.

    `path` MUST NOT include a query string — Kalshi explicitly excludes
    query parameters from the signed payload. Callers in `client.py`
    pass only the URL path component.

    `method` is the uppercase HTTP verb (e.g. "GET", "POST").
    """
    if "?" in path:
        raise SigningError(
            "Path must not contain a query string. "
            "Kalshi excludes query parameters from the signed payload. "
            f"Got: {path!r}"
        )
    upper_method = method.upper()
    payload = f"{timestamp_ms}{upper_method}{path}".encode("utf-8")
    try:
        sig_bytes = private_key.sign(
            payload,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=hashes.SHA256.digest_size,
            ),
            hashes.SHA256(),
        )
    except Exception as exc:
        raise SigningError(f"RSA-PSS signing failed: {exc}") from exc
    return base64.b64encode(sig_bytes).decode("ascii")


def build_auth_headers(
    *,
    api_key_id: str,
    private_key: rsa.RSAPrivateKey,
    method: str,
    path: str,
    timestamp_ms: int | None = None,
) -> dict[str, str]:
    """Build the three Kalshi auth headers for one request.

    Pass `timestamp_ms=None` (default) to use wall-clock time. Tests
    pass a fixed value so signatures are deterministic.
    """
    ts = now_ms() if timestamp_ms is None else timestamp_ms
    signature = sign(
        private_key,
        timestamp_ms=ts,
        method=method,
        path=path,
    )
    return {
        "KALSHI-ACCESS-KEY": api_key_id,
        "KALSHI-ACCESS-SIGNATURE": signature,
        "KALSHI-ACCESS-TIMESTAMP": str(ts),
    }
