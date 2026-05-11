"""Executor instantiation gate tests (refusal-to-instantiate cases).

Confirms the gate refuses on every individual failure mode with a
specific error message:
  - missing / invalid KALSHI_ENV
  - LIVE_TRADING_ALLOWED != "true"
  - empty halt_checkers list (covered in test_executor_halt_protocol.py)
  - missing deployment token
  - expired deployment token
  - commitment hash mismatch (file changed since preflight)
  - credential-environment mismatch (KALSHI_ENV=prod with demo config)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from kalshi_bot.client import KalshiClient
from kalshi_bot.config import DEMO_REST_BASE_URL, PROD_REST_BASE_URL, KalshiConfig
from kalshi_bot.execution.executor import (
    AlwaysOkHaltChecker,
    Executor,
    ExecutorGateError,
    write_deployment_token,
)
from kalshi_bot.execution.store import ExecutionStore


def _commitment(tmp_path: Path, *, content: str = "commitment v1\n") -> Path:
    p = tmp_path / "DEPLOYMENT_COMMITMENT.md"
    p.write_text(content, encoding="utf-8")
    return p


def _config(env: str, *, base_url: str | None = None, pem: Path) -> KalshiConfig:
    return KalshiConfig(
        env=env,
        base_url=base_url or (DEMO_REST_BASE_URL if env == "demo" else PROD_REST_BASE_URL),
        api_key_id="x",
        private_key_path=pem,
        live_trading_allowed=(env == "prod"),
    )


def _instantiate(
    tmp_path: Path,
    *,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
    config: KalshiConfig | None = None,
    env_overrides: dict[str, str] | None = None,
    halt_checkers: list[object] | None = None,
    commitment_path: Path | None = None,
    token_path: Path | None = None,
    token_overrides: dict[str, object] | None = None,
    token_age_s: int | None = None,
    skip_token_setup: bool = False,
    consume_token: bool = False,
) -> Executor:
    _, pem = rsa_keypair
    cfg = config or _config("demo", pem=pem)
    commitment = commitment_path or _commitment(tmp_path)
    tp = token_path or (tmp_path / "token")
    if skip_token_setup:
        # Caller has already arranged the token state — leave it alone.
        pass
    elif token_overrides is None and token_age_s is None:
        write_deployment_token(path=tp, commitment_path=commitment)
    else:
        token = write_deployment_token(path=tp, commitment_path=commitment)
        data = {
            "uuid": token.uuid,
            "issued_at_s": token.issued_at_s,
            "commitment_sha256": token.commitment_sha256,
        }
        if token_age_s is not None:
            data["issued_at_s"] = int(time.time()) - token_age_s
        if token_overrides:
            data.update(token_overrides)
        tp.write_text(json.dumps(data), encoding="utf-8")
    store = ExecutionStore(tmp_path / "execution.db")
    return Executor(
        config=cfg,
        store=store,
        client=KalshiClient(cfg),
        halt_checkers=halt_checkers or [AlwaysOkHaltChecker()],
        commitment_doc_path=commitment,
        token_path=tp,
        env_overrides=env_overrides or {
            "KALSHI_ENV": cfg.env,
            "LIVE_TRADING_ALLOWED": "true",
        },
        consume_token=consume_token,
    )


# ----- KALSHI_ENV gate -----


def test_refuses_missing_kalshi_env(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    with pytest.raises(ExecutorGateError, match="KALSHI_ENV must be"):
        _instantiate(
            tmp_path, rsa_keypair=rsa_keypair,
            env_overrides={"LIVE_TRADING_ALLOWED": "true"},
        )


def test_refuses_garbage_kalshi_env(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    with pytest.raises(ExecutorGateError, match="KALSHI_ENV must be"):
        _instantiate(
            tmp_path, rsa_keypair=rsa_keypair,
            env_overrides={"KALSHI_ENV": "staging", "LIVE_TRADING_ALLOWED": "true"},
        )


# ----- LIVE_TRADING_ALLOWED gate -----


def test_refuses_live_flag_off(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    with pytest.raises(ExecutorGateError, match="LIVE_TRADING_ALLOWED"):
        _instantiate(
            tmp_path, rsa_keypair=rsa_keypair,
            env_overrides={"KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "false"},
        )


def test_refuses_live_flag_missing(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    with pytest.raises(ExecutorGateError, match="LIVE_TRADING_ALLOWED"):
        _instantiate(
            tmp_path, rsa_keypair=rsa_keypair,
            env_overrides={"KALSHI_ENV": "demo"},
        )


# ----- Credential / env mismatch — paranoid case from Q-S2-5 -----


def test_refuses_kalshi_env_prod_with_demo_credentials(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """The catastrophic-confusion case: env says prod but the loaded
    KalshiConfig points at the demo URL. Refuse loudly rather than
    silently sign requests with the wrong key against the wrong host."""
    _, pem = rsa_keypair
    demo_config_with_prod_env_intent = KalshiConfig(
        env="demo",  # demo creds loaded
        base_url=DEMO_REST_BASE_URL,
        api_key_id="x",
        private_key_path=pem,
        live_trading_allowed=False,
    )
    with pytest.raises(ExecutorGateError, match="Credential environment mismatch"):
        _instantiate(
            tmp_path, rsa_keypair=rsa_keypair,
            config=demo_config_with_prod_env_intent,
            env_overrides={
                "KALSHI_ENV": "prod",  # operator says prod
                "LIVE_TRADING_ALLOWED": "true",
            },
        )


def test_refuses_kalshi_env_demo_with_prod_credentials(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Symmetric: prod creds loaded but env=demo also gets refused."""
    _, pem = rsa_keypair
    prod_config_with_demo_env_intent = KalshiConfig(
        env="prod",
        base_url=PROD_REST_BASE_URL,
        api_key_id="x",
        private_key_path=pem,
        live_trading_allowed=True,
    )
    with pytest.raises(ExecutorGateError, match="Credential environment mismatch"):
        _instantiate(
            tmp_path, rsa_keypair=rsa_keypair,
            config=prod_config_with_demo_env_intent,
            env_overrides={
                "KALSHI_ENV": "demo",
                "LIVE_TRADING_ALLOWED": "true",
            },
        )


# ----- token gate -----


def test_refuses_missing_token(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Token path doesn't exist — preflight has not been run."""
    _, pem = rsa_keypair
    cfg = _config("demo", pem=pem)
    commitment = _commitment(tmp_path)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        with pytest.raises(ExecutorGateError, match="not found"):
            Executor(
                config=cfg,
                store=store,
                client=KalshiClient(cfg),
                halt_checkers=[AlwaysOkHaltChecker()],
                commitment_doc_path=commitment,
                token_path=tmp_path / "missing-token",
                env_overrides={
                    "KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "true",
                },
                consume_token=False,
            )
    finally:
        store.close()


def test_refuses_expired_token(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Token TTL is 5 minutes; a 10-minute-old token is invalid."""
    with pytest.raises(ExecutorGateError, match="expired"):
        _instantiate(
            tmp_path, rsa_keypair=rsa_keypair,
            token_age_s=10 * 60,
            token_overrides={},  # forces alternate path
        )


def test_refuses_commitment_hash_mismatch(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Token was issued against version A of the commitment doc, but the
    file on disk now reads version B. Refuse — operator must re-confirm."""
    commitment = _commitment(tmp_path, content="version A\n")
    token_path = tmp_path / "token"
    write_deployment_token(path=token_path, commitment_path=commitment)
    # File changes after token issued.
    commitment.write_text("version B\n", encoding="utf-8")

    with pytest.raises(ExecutorGateError, match="commitment file has changed"):
        _instantiate(
            tmp_path, rsa_keypair=rsa_keypair,
            commitment_path=commitment,
            token_path=token_path,
            skip_token_setup=True,
        )


def test_refuses_malformed_token(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    token_path = tmp_path / "token"
    token_path.write_text("not json {", encoding="utf-8")
    with pytest.raises(ExecutorGateError, match="unreadable or malformed"):
        _instantiate(
            tmp_path, rsa_keypair=rsa_keypair,
            token_path=token_path,
            skip_token_setup=True,
        )


def test_refuses_token_missing_required_field(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    token_path = tmp_path / "token"
    token_path.write_text(
        json.dumps({"uuid": "x", "issued_at_s": int(time.time())}),
        encoding="utf-8",
    )
    with pytest.raises(ExecutorGateError, match="commitment_sha256"):
        _instantiate(
            tmp_path, rsa_keypair=rsa_keypair,
            token_path=token_path,
            skip_token_setup=True,
        )


# ----- happy path: consume_token deletes the file -----


def test_token_consumed_by_default(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Production behaviour: instantiating the executor deletes the
    token. A second run requires a fresh preflight."""
    token_path = tmp_path / "token"
    commitment = _commitment(tmp_path)
    write_deployment_token(path=token_path, commitment_path=commitment)
    assert token_path.exists()
    _instantiate(
        tmp_path, rsa_keypair=rsa_keypair,
        token_path=token_path,
        commitment_path=commitment,
        consume_token=True,
    )
    assert not token_path.exists()


def test_executor_records_startup_lifecycle_row(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Successful instantiation lands an audit row in lifecycle so we
    can prove later that this run was authorised."""
    executor = _instantiate(tmp_path, rsa_keypair=rsa_keypair)
    rows = executor._store._conn.execute(  # noqa: SLF001
        "SELECT kind, payload_json FROM lifecycle WHERE kind='startup'"
    ).fetchall()
    assert len(rows) == 1
    payload = json.loads(rows[0][1])
    assert payload["kalshi_env"] == "demo"
    assert "always_ok_stub" in payload["halt_checker_names"]
    executor._store.close()  # noqa: SLF001
