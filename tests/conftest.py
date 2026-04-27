"""Shared pytest fixtures.

Generates an ephemeral RSA keypair per test session so tests never
need real Kalshi credentials. The keypair lives only in memory and on
a tempfile that's torn down at session end.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa


@pytest.fixture(scope="session")
def rsa_keypair() -> Iterator[tuple[rsa.RSAPrivateKey, Path]]:
    """Yield (private_key, pem_path) for the duration of the session."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    with TemporaryDirectory() as tmp:
        pem_path = Path(tmp) / "test_key.pem"
        pem_path.write_bytes(pem_bytes)
        yield private_key, pem_path
