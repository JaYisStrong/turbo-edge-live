"""Environment/settings loading with secret-safe representations."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "live_edge.db"
DEFAULT_CLOB_URL = "https://clob.polymarket.com"
DEFAULT_GAMMA_URL = "https://gamma-api.polymarket.com"
DEFAULT_BINANCE_REST_URL = "https://api.binance.com"
DEFAULT_BINANCE_WS_URL = "wss://stream.binance.com:9443/stream"
DEFAULT_CLOB_WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
DEFAULT_MIN_LIQUID_USDC_MICRO = 35_000_000
DEFAULT_KILL_DISTANCE_MICRO = 10_000_000
DEFAULT_WINDOW_LOCK_MAX_ASK = Decimal("0.86")
DEFAULT_WINDOW_LOCK_MAX_CONCURRENT = 2
DEFAULT_WINDOW_LOCK_SHARES = 10
DEFAULT_FVM_ENABLED = False
DEFAULT_FVM_TP_ENABLED = True
DEFAULT_FVM_TP_RETURN_PCT = Decimal("0.35")
DEFAULT_FVM_TP_MAX_PRICE = Decimal("0.98")
DEFAULT_FVM_TP_CUTOFF_REMAINING_MS = 30_000
DEFAULT_SIGNATURE_TYPE = 3  # 3 = Polymarket Deposit Wallet, 1 = Proxy, 2 = Safe, 0 = EOA
VALID_SIGNATURE_TYPES = frozenset({0, 1, 2, 3})

_PRIVATE_KEY_RE = re.compile(r"^(0x)?[0-9a-fA-F]{64}$")
_ADDRESS_RE = re.compile(r"^(0x)?[0-9a-fA-F]{40}$")


class ConfigError(RuntimeError):
    """Missing or invalid configuration."""


@dataclass(frozen=True, slots=True)
class Settings:
    private_key: str | None = field(default=None, repr=False)
    clob_api_key: str | None = field(default=None, repr=False)
    clob_api_secret: str | None = field(default=None, repr=False)
    clob_passphrase: str | None = field(default=None, repr=False)
    polygon_rpc_url: str | None = field(default=None, repr=False)
    funder_address: str | None = None
    signature_type: int = DEFAULT_SIGNATURE_TYPE
    db_path: Path = DEFAULT_DB_PATH
    clob_url: str = DEFAULT_CLOB_URL
    gamma_url: str = DEFAULT_GAMMA_URL
    binance_rest_url: str = DEFAULT_BINANCE_REST_URL
    binance_ws_url: str = DEFAULT_BINANCE_WS_URL
    clob_ws_url: str = DEFAULT_CLOB_WS_URL
    min_liquid_usdc_micro: int = DEFAULT_MIN_LIQUID_USDC_MICRO
    kill_distance_usdc_micro: int = DEFAULT_KILL_DISTANCE_MICRO
    window_lock_max_ask: Decimal = DEFAULT_WINDOW_LOCK_MAX_ASK
    window_lock_max_concurrent: int = DEFAULT_WINDOW_LOCK_MAX_CONCURRENT
    window_lock_shares: int = DEFAULT_WINDOW_LOCK_SHARES
    fvm_enabled: bool = DEFAULT_FVM_ENABLED
    fvm_tp_enabled: bool = DEFAULT_FVM_TP_ENABLED
    fvm_tp_return_pct: Decimal = DEFAULT_FVM_TP_RETURN_PCT
    fvm_tp_max_price: Decimal = DEFAULT_FVM_TP_MAX_PRICE
    fvm_tp_cutoff_remaining_ms: int = DEFAULT_FVM_TP_CUTOFF_REMAINING_MS

    def require_private_key(self) -> str:
        if not self.private_key:
            raise ConfigError("PRIVATE_KEY is required")
        return self.private_key

    def require_rpc_url(self) -> str:
        if not self.polygon_rpc_url:
            raise ConfigError("POLYGON_RPC_URL is required")
        return self.polygon_rpc_url

    def require_funder_address(self) -> str:
        """Return the Polymarket profile wallet (funder) used for orders/balances.

        Falls back to the signer EOA address when ``FUNDER_ADDRESS`` is unset so
        legacy EOA setups keep working.
        """
        if self.funder_address:
            return self.funder_address
        if self.private_key:
            from turbo_edge_live.keys import wallet_address

            return wallet_address(self.private_key)
        raise ConfigError("FUNDER_ADDRESS is required")

    # Convenient alias used by callers/tests.
    resolved_funder_address = require_funder_address

    @property
    def uses_funder_wallet(self) -> bool:
        return self.signature_type != 0 or bool(self.funder_address)

    def require_trading_credentials(self) -> tuple[str, str, str, str, str]:
        missing = [
            name
            for name, value in (
                ("PRIVATE_KEY", self.private_key),
                ("CLOB_API_KEY", self.clob_api_key),
                ("CLOB_API_SECRET", self.clob_api_secret),
                ("CLOB_PASSPHRASE", self.clob_passphrase),
                ("POLYGON_RPC_URL", self.polygon_rpc_url),
            )
            if not value
        ]
        if missing:
            raise ConfigError(
                "missing required environment variable(s): " + ", ".join(missing)
            )
        return (
            str(self.private_key),
            str(self.clob_api_key),
            str(self.clob_api_secret),
            str(self.clob_passphrase),
            str(self.polygon_rpc_url),
        )


def _read_env(env: Mapping[str, str] | None, env_file: Path | None) -> dict[str, str]:
    if env is not None:
        return {str(k): str(v) for k, v in env.items()}
    path = env_file if env_file is not None else DEFAULT_ENV_FILE
    values: dict[str, str] = {}
    if path.exists():
        file_values = dotenv_values(path)
        for key, value in file_values.items():
            if value is not None:
                values[str(key)] = str(value)
    # Process environment overrides .env file values.
    for key in (
        "PRIVATE_KEY",
        "CLOB_API_KEY",
        "CLOB_API_SECRET",
        "CLOB_PASSPHRASE",
        "POLYGON_RPC_URL",
        "FUNDER_ADDRESS",
        "SIGNATURE_TYPE",
        "TURBO_EDGE_LIVE_DB_PATH",
        "CLOB_URL",
        "GAMMA_URL",
        "BINANCE_REST_URL",
        "BINANCE_WS_URL",
        "CLOB_WS_URL",
        "MIN_LIQUID_USDC_MICRO",
        "WINDOW_LOCK_MAX_ASK",
        "WINDOW_LOCK_MAX_CONCURRENT",
        "WINDOW_LOCK_SHARES",
        "FVM_ENABLED",
        "FVM_TP_ENABLED",
        "FVM_TP_RETURN_PCT",
        "FVM_TP_MAX_PRICE",
        "FVM_TP_CUTOFF_REMAINING_MS",
    ):
        if key in os.environ:
            values[key] = os.environ[key]
    return values


def _clean(values: Mapping[str, str], key: str) -> str | None:
    raw = values.get(key)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def load_settings(
    *,
    env: Mapping[str, str] | None = None,
    env_file: Path | None = None,
    require_credentials: bool = True,
) -> Settings:
    """Load settings from a mapping or `.env`; never include secrets in errors."""
    values = _read_env(env, env_file)
    private_key = _clean(values, "PRIVATE_KEY")
    if private_key is not None and not _PRIVATE_KEY_RE.match(private_key):
        raise ConfigError("PRIVATE_KEY must be a 32-byte hex private key")
    clob_key = _clean(values, "CLOB_API_KEY")
    clob_secret = _clean(values, "CLOB_API_SECRET")
    clob_passphrase = _clean(values, "CLOB_PASSPHRASE")
    rpc_url = _clean(values, "POLYGON_RPC_URL")
    funder_raw = _clean(values, "FUNDER_ADDRESS")
    if funder_raw is not None:
        if not _ADDRESS_RE.match(funder_raw):
            raise ConfigError("FUNDER_ADDRESS must be a 20-byte hex address")
        if not funder_raw.startswith(("0x", "0X")):
            funder_raw = "0x" + funder_raw

    signature_raw = _clean(values, "SIGNATURE_TYPE")
    if signature_raw is None:
        signature_type = DEFAULT_SIGNATURE_TYPE
    else:
        try:
            signature_type = int(signature_raw)
        except ValueError as exc:
            raise ConfigError("SIGNATURE_TYPE must be an integer in {0,1,2,3}") from exc
        if signature_type not in VALID_SIGNATURE_TYPES:
            raise ConfigError("SIGNATURE_TYPE must be one of 0, 1, 2, 3")

    db_raw = _clean(values, "TURBO_EDGE_LIVE_DB_PATH")
    db_path = Path(db_raw).expanduser() if db_raw else DEFAULT_DB_PATH
    if not db_path.is_absolute():
        db_path = (PROJECT_ROOT / db_path).resolve()

    min_liquid_raw = _clean(values, "MIN_LIQUID_USDC_MICRO")
    try:
        min_liquid = int(min_liquid_raw) if min_liquid_raw else DEFAULT_MIN_LIQUID_USDC_MICRO
    except ValueError as exc:
        raise ConfigError("MIN_LIQUID_USDC_MICRO must be an integer") from exc
    if min_liquid < 0:
        raise ConfigError("MIN_LIQUID_USDC_MICRO must be non-negative")

    window_lock_max_ask_raw = _clean(values, "WINDOW_LOCK_MAX_ASK")
    if window_lock_max_ask_raw is None:
        window_lock_max_ask = DEFAULT_WINDOW_LOCK_MAX_ASK
    else:
        try:
            window_lock_max_ask = Decimal(window_lock_max_ask_raw)
        except InvalidOperation as exc:
            raise ConfigError("WINDOW_LOCK_MAX_ASK must be a decimal price") from exc
        if (
            not window_lock_max_ask.is_finite()
            or window_lock_max_ask <= 0
            or window_lock_max_ask > 1
        ):
            raise ConfigError("WINDOW_LOCK_MAX_ASK must be in (0, 1]")

    window_lock_max_concurrent_raw = _clean(values, "WINDOW_LOCK_MAX_CONCURRENT")
    if window_lock_max_concurrent_raw is None:
        window_lock_max_concurrent = DEFAULT_WINDOW_LOCK_MAX_CONCURRENT
    else:
        try:
            window_lock_max_concurrent = int(window_lock_max_concurrent_raw)
        except ValueError as exc:
            raise ConfigError("WINDOW_LOCK_MAX_CONCURRENT must be an integer") from exc
        if window_lock_max_concurrent < 0:
            raise ConfigError("WINDOW_LOCK_MAX_CONCURRENT must be non-negative")

    window_lock_shares_raw = _clean(values, "WINDOW_LOCK_SHARES")
    if window_lock_shares_raw is None:
        window_lock_shares = DEFAULT_WINDOW_LOCK_SHARES
    else:
        try:
            window_lock_shares = int(window_lock_shares_raw)
        except ValueError as exc:
            raise ConfigError("WINDOW_LOCK_SHARES must be an integer") from exc
        if window_lock_shares < 5:
            raise ConfigError("WINDOW_LOCK_SHARES must be >= 5")

    fvm_enabled_raw = _clean(values, "FVM_ENABLED")
    if fvm_enabled_raw is None:
        fvm_enabled = DEFAULT_FVM_ENABLED
    else:
        normalized = fvm_enabled_raw.lower()
        if normalized in {"1", "true", "yes", "on"}:
            fvm_enabled = True
        elif normalized in {"0", "false", "no", "off"}:
            fvm_enabled = False
        else:
            raise ConfigError("FVM_ENABLED must be a boolean")

    fvm_tp_enabled_raw = _clean(values, "FVM_TP_ENABLED")
    if fvm_tp_enabled_raw is None:
        fvm_tp_enabled = DEFAULT_FVM_TP_ENABLED
    else:
        normalized = fvm_tp_enabled_raw.lower()
        if normalized in {"1", "true", "yes", "on"}:
            fvm_tp_enabled = True
        elif normalized in {"0", "false", "no", "off"}:
            fvm_tp_enabled = False
        else:
            raise ConfigError("FVM_TP_ENABLED must be a boolean")

    fvm_tp_return_raw = _clean(values, "FVM_TP_RETURN_PCT")
    if fvm_tp_return_raw is None:
        fvm_tp_return_pct = DEFAULT_FVM_TP_RETURN_PCT
    else:
        try:
            fvm_tp_return_pct = Decimal(fvm_tp_return_raw)
        except InvalidOperation as exc:
            raise ConfigError("FVM_TP_RETURN_PCT must be a decimal") from exc
        if not fvm_tp_return_pct.is_finite() or fvm_tp_return_pct <= 0:
            raise ConfigError("FVM_TP_RETURN_PCT must be positive")

    fvm_tp_max_price_raw = _clean(values, "FVM_TP_MAX_PRICE")
    if fvm_tp_max_price_raw is None:
        fvm_tp_max_price = DEFAULT_FVM_TP_MAX_PRICE
    else:
        try:
            fvm_tp_max_price = Decimal(fvm_tp_max_price_raw)
        except InvalidOperation as exc:
            raise ConfigError("FVM_TP_MAX_PRICE must be a decimal price") from exc
        if (
            not fvm_tp_max_price.is_finite()
            or fvm_tp_max_price <= 0
            or fvm_tp_max_price >= 1
        ):
            raise ConfigError("FVM_TP_MAX_PRICE must be in (0, 1)")

    fvm_tp_cutoff_raw = _clean(values, "FVM_TP_CUTOFF_REMAINING_MS")
    if fvm_tp_cutoff_raw is None:
        fvm_tp_cutoff_remaining_ms = DEFAULT_FVM_TP_CUTOFF_REMAINING_MS
    else:
        try:
            fvm_tp_cutoff_remaining_ms = int(fvm_tp_cutoff_raw)
        except ValueError as exc:
            raise ConfigError("FVM_TP_CUTOFF_REMAINING_MS must be an integer") from exc
        if fvm_tp_cutoff_remaining_ms < 0:
            raise ConfigError("FVM_TP_CUTOFF_REMAINING_MS must be non-negative")

    settings = Settings(
        private_key=private_key,
        clob_api_key=clob_key,
        clob_api_secret=clob_secret,
        clob_passphrase=clob_passphrase,
        polygon_rpc_url=rpc_url,
        funder_address=funder_raw,
        signature_type=signature_type,
        db_path=db_path,
        clob_url=_clean(values, "CLOB_URL") or DEFAULT_CLOB_URL,
        gamma_url=_clean(values, "GAMMA_URL") or DEFAULT_GAMMA_URL,
        binance_rest_url=_clean(values, "BINANCE_REST_URL") or DEFAULT_BINANCE_REST_URL,
        binance_ws_url=_clean(values, "BINANCE_WS_URL") or DEFAULT_BINANCE_WS_URL,
        clob_ws_url=_clean(values, "CLOB_WS_URL") or DEFAULT_CLOB_WS_URL,
        min_liquid_usdc_micro=min_liquid,
        window_lock_max_ask=window_lock_max_ask,
        window_lock_max_concurrent=window_lock_max_concurrent,
        window_lock_shares=window_lock_shares,
        fvm_enabled=fvm_enabled,
        fvm_tp_enabled=fvm_tp_enabled,
        fvm_tp_return_pct=fvm_tp_return_pct,
        fvm_tp_max_price=fvm_tp_max_price,
        fvm_tp_cutoff_remaining_ms=fvm_tp_cutoff_remaining_ms,
    )
    if require_credentials:
        settings.require_trading_credentials()
    return settings


def resolve_db_path(
    *, env: Mapping[str, str] | None = None, env_file: Path | None = None
) -> Path:
    return load_settings(env=env, env_file=env_file, require_credentials=False).db_path
