"""Derive/create Polymarket CLOB API credentials with raw HTTP + local EIP-712.

Never logs or prints the private key. Credentials are only returned/printed
when explicitly requested by the operator via ``derive-keys``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx
from eth_account import Account

from turbo_edge_live.config import DEFAULT_CLOB_URL

CLOB_AUTH_MESSAGE = "This message attests that I control the given wallet"
AUTH_CHAIN_ID = 137


class KeyDerivationError(RuntimeError):
    """CLOB L1 auth or API key endpoint failed."""


@dataclass(frozen=True, slots=True)
class ApiKeyCredentials:
    key: str
    secret: str
    passphrase: str

    def __repr__(self) -> str:
        return "ApiKeyCredentials(key=<redacted>, secret=<redacted>, passphrase=<redacted>)"

    def env_lines(self) -> tuple[str, str, str]:
        return (
            f"CLOB_API_KEY={self.key}",
            f"CLOB_API_SECRET={self.secret}",
            f"CLOB_PASSPHRASE={self.passphrase}",
        )


def wallet_address(private_key: str) -> str:
    key = private_key if private_key.startswith(("0x", "0X")) else "0x" + private_key
    try:
        return Account.from_key(key).address
    except Exception as exc:
        raise KeyDerivationError("invalid PRIVATE_KEY") from exc


def build_clob_auth_typed_data(
    address: str, timestamp: int, nonce: int = 0, chain_id: int = AUTH_CHAIN_ID
) -> dict[str, Any]:
    return {
        "domain": {
            "name": "ClobAuthDomain",
            "version": "1",
            "chainId": int(chain_id),
        },
        "types": {
            "EIP712Domain": [
                {"name": "name", "type": "string"},
                {"name": "version", "type": "string"},
                {"name": "chainId", "type": "uint256"},
            ],
            "ClobAuth": [
                {"name": "address", "type": "address"},
                {"name": "timestamp", "type": "string"},
                {"name": "nonce", "type": "uint256"},
                {"name": "message", "type": "string"},
            ],
        },
        "primaryType": "ClobAuth",
        "message": {
            "address": address,
            "timestamp": str(int(timestamp)),
            "nonce": int(nonce),
            "message": CLOB_AUTH_MESSAGE,
        },
    }


def sign_clob_auth(
    private_key: str,
    *,
    timestamp: int | None = None,
    nonce: int = 0,
    chain_id: int = AUTH_CHAIN_ID,
) -> tuple[str, int, str]:
    """Return (checksummed_address, timestamp, EIP-712 signature hex)."""
    key = private_key if private_key.startswith(("0x", "0X")) else "0x" + private_key
    try:
        account = Account.from_key(key)
    except Exception as exc:
        raise KeyDerivationError("invalid PRIVATE_KEY") from exc
    ts = int(time.time()) if timestamp is None else int(timestamp)
    typed = build_clob_auth_typed_data(account.address, ts, nonce, chain_id)
    try:
        signed = Account.sign_typed_data(key, full_message=typed)
    except Exception as exc:
        raise KeyDerivationError("failed to sign ClobAuth payload") from exc
    sig = signed.signature.hex()
    if not sig.startswith("0x"):
        sig = "0x" + sig
    return account.address, ts, sig


def build_l1_headers(address: str, timestamp: int, signature: str, nonce: int = 0) -> dict[str, str]:
    return {
        "POLY_ADDRESS": address,
        "POLY_SIGNATURE": signature,
        "POLY_TIMESTAMP": str(int(timestamp)),
        "POLY_NONCE": str(int(nonce)),
    }


def parse_api_key_payload(payload: Any) -> ApiKeyCredentials:
    if not isinstance(payload, dict):
        raise KeyDerivationError("CLOB API key response must be a JSON object")
    key = payload.get("apiKey", payload.get("key"))
    secret = payload.get("secret")
    passphrase = payload.get("passphrase")
    if not isinstance(key, str) or not key:
        raise KeyDerivationError("CLOB API key response missing apiKey")
    if not isinstance(secret, str) or not secret:
        raise KeyDerivationError("CLOB API key response missing secret")
    if not isinstance(passphrase, str) or not passphrase:
        raise KeyDerivationError("CLOB API key response missing passphrase")
    return ApiKeyCredentials(key=key, secret=secret, passphrase=passphrase)


async def derive_or_create_api_key(
    private_key: str,
    *,
    base_url: str = DEFAULT_CLOB_URL,
    http: httpx.AsyncClient | Any | None = None,
    nonce: int = 0,
    timestamp: int | None = None,
    force_create: bool = False,
) -> ApiKeyCredentials:
    """Derive existing deterministic CLOB credentials, creating them if absent.

    No secret or private key is included in raised error messages.
    """
    address, ts, signature = sign_clob_auth(
        private_key, timestamp=timestamp, nonce=nonce
    )
    headers = build_l1_headers(address, ts, signature, nonce)
    base = base_url.rstrip("/")
    owns_client = http is None
    client = http or httpx.AsyncClient(timeout=15.0)
    try:
        if not force_create:
            response = await client.get(f"{base}/auth/derive-api-key", headers=headers)
            status = int(getattr(response, "status_code", 0))
            if status == 200:
                return parse_api_key_payload(response.json())
            if status not in (400, 404):
                raise KeyDerivationError(f"derive-api-key failed with HTTP {status}")

        response = await client.post(f"{base}/auth/api-key", headers=headers)
        status = int(getattr(response, "status_code", 0))
        if status == 200:
            return parse_api_key_payload(response.json())
        if status == 400 and not force_create:
            # Key was likely created concurrently; derive it.
            derived = await client.get(f"{base}/auth/derive-api-key", headers=headers)
            dstatus = int(getattr(derived, "status_code", 0))
            if dstatus == 200:
                return parse_api_key_payload(derived.json())
            raise KeyDerivationError(f"derive-api-key failed with HTTP {dstatus}")
        raise KeyDerivationError(f"create-api-key failed with HTTP {status}")
    except KeyDerivationError:
        raise
    except httpx.HTTPError as exc:
        raise KeyDerivationError(f"CLOB auth transport error: {type(exc).__name__}") from exc
    except Exception as exc:
        raise KeyDerivationError(f"CLOB auth failed: {type(exc).__name__}") from exc
    finally:
        if owns_client:
            await client.aclose()
