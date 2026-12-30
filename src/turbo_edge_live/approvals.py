"""On-chain pUSD and Conditional Tokens approval helper (Polygon, chain 137).

Verifies/sets:
- pUSD (ERC20) allowance for the CTF Exchange ``0xE111...996B`` to max uint256;
- Conditional Tokens ``setApprovalForAll(exchange, True)`` on ``0x4D97...6045``.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

from web3 import Web3

from turbo_edge_live.gateway import CTF_EXCHANGE_ADDRESS, PUSD_ADDRESS

CONDITIONAL_TOKENS_ADDRESS = "0x4D97DCd97eC945f40cF65F87097ACe5EA0476045"
POLYGON_CHAIN_ID = 137
MAX_UINT256 = 2**256 - 1
REQUIRED_ALLOWANCE = MAX_UINT256

ERC20_ABI = [
    {
        "name": "allowance",
        "type": "function",
        "stateMutability": "view",
        "inputs": [
            {"name": "owner", "type": "address"},
            {"name": "spender", "type": "address"},
        ],
        "outputs": [{"name": "", "type": "uint256"}],
    },
    {
        "name": "balanceOf",
        "type": "function",
        "stateMutability": "view",
        "inputs": [{"name": "account", "type": "address"}],
        "outputs": [{"name": "", "type": "uint256"}],
    },
    {
        "name": "approve",
        "type": "function",
        "stateMutability": "nonpayable",
        "inputs": [
            {"name": "spender", "type": "address"},
            {"name": "amount", "type": "uint256"},
        ],
        "outputs": [{"name": "", "type": "bool"}],
    },
]

CTF_ABI = [
    {
        "name": "isApprovedForAll",
        "type": "function",
        "stateMutability": "view",
        "inputs": [
            {"name": "owner", "type": "address"},
            {"name": "operator", "type": "address"},
        ],
        "outputs": [{"name": "", "type": "bool"}],
    },
    {
        "name": "setApprovalForAll",
        "type": "function",
        "stateMutability": "nonpayable",
        "inputs": [
            {"name": "operator", "type": "address"},
            {"name": "approved", "type": "bool"},
        ],
        "outputs": [],
    },
    {
        "name": "redeemPositions",
        "type": "function",
        "stateMutability": "nonpayable",
        "inputs": [
            {"name": "collateralToken", "type": "address"},
            {"name": "parentCollectionId", "type": "bytes32"},
            {"name": "conditionId", "type": "bytes32"},
            {"name": "indexSets", "type": "uint256[]"},
        ],
        "outputs": [],
    },
]


class ApprovalError(RuntimeError):
    """Approval transaction or verification failed."""


class ChainError(RuntimeError):
    """On-chain read/write failed."""


def _norm(address: str) -> str:
    return Web3.to_checksum_address(address)


class Web3Chain:
    """Minimal synchronous Polygon chain adapter used by approve and redemption."""

    def __init__(
        self,
        rpc_url: str,
        private_key: str,
        *,
        funder_address: str | None = None,
        signature_type: int = 0,
        chain_id: int = POLYGON_CHAIN_ID,
        w3: Web3 | None = None,
    ) -> None:
        self.rpc_url = rpc_url
        self._private_key = private_key if private_key.startswith(("0x", "0X")) else "0x" + private_key
        self.chain_id = int(chain_id)
        self.w3 = w3 or Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 30}))
        try:
            self.account = self.w3.eth.account.from_key(self._private_key)
        except Exception as exc:
            raise ChainError("invalid PRIVATE_KEY") from exc
        self.owner = self.account.address
        self.funder_address = funder_address or self.owner
        self.signature_type = int(signature_type)

    def configure_funder(self, funder_address: str | None, signature_type: int = 0) -> None:
        """Point balance/allowance reads at the funded Polymarket profile wallet."""
        self.funder_address = funder_address or self.owner
        self.signature_type = int(signature_type)

    def _contract(self, address: str, abi: list[dict[str, object]]):
        return self.w3.eth.contract(address=_norm(address), abi=abi)

    def pusd_balance(self, owner: str | None = None) -> int:
        try:
            contract = self._contract(PUSD_ADDRESS, ERC20_ABI)
            value = contract.functions.balanceOf(_norm(owner or self.funder_address)).call()
            return int(value)
        except Exception as exc:
            raise ChainError(f"pUSD balance read failed: {type(exc).__name__}") from exc

    def pusd_allowance(self, owner: str | None, spender: str) -> int:
        try:
            contract = self._contract(PUSD_ADDRESS, ERC20_ABI)
            who = owner or self.funder_address
            return int(contract.functions.allowance(_norm(who), _norm(spender)).call())
        except Exception as exc:
            raise ChainError(f"pUSD allowance read failed: {type(exc).__name__}") from exc

    def ctf_is_approved_for_all(self, owner: str | None, operator: str) -> bool:
        try:
            contract = self._contract(CONDITIONAL_TOKENS_ADDRESS, CTF_ABI)
            who = owner or self.funder_address
            return bool(contract.functions.isApprovedForAll(_norm(who), _norm(operator)).call())
        except Exception as exc:
            raise ChainError(f"CTF approval read failed: {type(exc).__name__}") from exc

    def _send_contract_tx(self, fn) -> str:
        try:
            tx = fn.build_transaction(
                {
                    "from": self.owner,
                    "nonce": self.w3.eth.get_transaction_count(self.owner),
                    "chainId": self.chain_id,
                }
            )
            if "gas" not in tx:
                try:
                    tx["gas"] = int(self.w3.eth.estimate_gas(tx))
                except Exception:
                    tx["gas"] = 250_000
            if "gasPrice" not in tx and "maxFeePerGas" not in tx:
                with contextlib.suppress(Exception):
                    tx["gasPrice"] = int(self.w3.eth.gas_price)
            signed = self.w3.eth.account.sign_transaction(tx, private_key=self._private_key)
            raw = getattr(signed, "raw_transaction", None) or getattr(signed, "rawTransaction", None)
            tx_hash = self.w3.eth.send_raw_transaction(raw)
            receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
            status = getattr(receipt, "status", None)
            if status is None and isinstance(receipt, dict):
                status = receipt.get("status")
            if int(status if status is not None else 0) != 1:
                raise ChainError("transaction reverted")
            return tx_hash.hex() if isinstance(tx_hash, (bytes, bytearray)) else str(tx_hash)
        except ChainError:
            raise
        except Exception as exc:
            raise ChainError(f"transaction failed: {type(exc).__name__}") from exc

    def approve_pusd(self, spender: str, amount: int = MAX_UINT256) -> str:
        contract = self._contract(PUSD_ADDRESS, ERC20_ABI)
        return self._send_contract_tx(contract.functions.approve(_norm(spender), int(amount)))

    def set_ctf_approval_for_all(self, operator: str, approved: bool = True) -> str:
        contract = self._contract(CONDITIONAL_TOKENS_ADDRESS, CTF_ABI)
        return self._send_contract_tx(
            contract.functions.setApprovalForAll(_norm(operator), bool(approved))
        )

    def redeem_positions(self, condition_id: str, *, parent_collection_id: bytes | None = None) -> str:
        condition = condition_id if condition_id.startswith(("0x", "0X")) else "0x" + condition_id
        raw_condition = bytes.fromhex(condition[2:])
        if len(raw_condition) != 32:
            raise ChainError("condition_id must be bytes32 hex")
        parent = parent_collection_id if parent_collection_id is not None else b"\x00" * 32
        if len(parent) != 32:
            raise ChainError("parentCollectionId must be bytes32")
        contract = self._contract(CONDITIONAL_TOKENS_ADDRESS, CTF_ABI)
        fn = contract.functions.redeemPositions(
            _norm(PUSD_ADDRESS),
            parent,
            raw_condition,
            [1, 2],
        )
        return self._send_contract_tx(fn)


def configure_chain_funder(
    chain: object,
    *,
    funder_address: str | None,
    signature_type: int = 0,
) -> object:
    """Configure a chain adapter to read/verify the funder profile wallet."""
    if not funder_address:
        return chain
    configure = getattr(chain, "configure_funder", None)
    if callable(configure):
        configure(funder_address, int(signature_type))
        return chain
    # Compatibility with lightweight fake adapters in tests.
    try:
        chain.funder_address = funder_address  # type: ignore[attr-defined]
        chain.signature_type = int(signature_type)  # type: ignore[attr-defined]
    except Exception:
        pass
    return chain


@dataclass(frozen=True, slots=True)
class ApprovalReport:
    owner: str
    pusd_allowance_before: int
    pusd_allowance_after: int
    pusd_approve_tx: str | None
    ctf_approved_before: bool
    ctf_approved_after: bool
    ctf_approve_tx: str | None

    @property
    def fully_approved(self) -> bool:
        return (
            self.pusd_allowance_after >= REQUIRED_ALLOWANCE
            and self.ctf_approved_after
        )


class ApprovalManager:
    def __init__(self, chain: Web3Chain) -> None:
        self.chain = chain

    def _default_owner(self) -> str:
        return str(getattr(self.chain, "funder_address", None) or self.chain.owner)

    def _is_funder_managed(self, who: str) -> bool:
        """True when allowances belong to a separate funder/profile wallet.

        For Deposit/Proxy/Safe wallets the signer EOA does not hold the pUSD or
        tokens, and sending approve() from the EOA cannot approve the funder's
        wallet. In this mode we only verify the funder's on-chain allowances so
        no POL gas is required on the signer EOA.
        """
        signature_type = int(getattr(self.chain, "signature_type", 0))
        funder = getattr(self.chain, "funder_address", None)
        if not funder:
            return False
        if who.lower() != str(funder).lower():
            return False
        return signature_type != 0 or who.lower() != self.chain.owner.lower()

    def verify_approvals(self, owner: str | None = None) -> ApprovalReport:
        who = owner or self._default_owner()
        allowance = self.chain.pusd_allowance(who, CTF_EXCHANGE_ADDRESS)
        ctf_ok = self.chain.ctf_is_approved_for_all(who, CTF_EXCHANGE_ADDRESS)
        return ApprovalReport(
            owner=who,
            pusd_allowance_before=allowance,
            pusd_allowance_after=allowance,
            pusd_approve_tx=None,
            ctf_approved_before=ctf_ok,
            ctf_approved_after=ctf_ok,
            ctf_approve_tx=None,
        )

    def ensure_approvals(self, owner: str | None = None) -> ApprovalReport:
        who = owner or self._default_owner()
        if self._is_funder_managed(who):
            # Verification-only: never require POL gas on the signer EOA.
            return self.verify_approvals(who)
        allowance_before = self.chain.pusd_allowance(who, CTF_EXCHANGE_ADDRESS)
        approval_tx: str | None = None
        if allowance_before < REQUIRED_ALLOWANCE:
            approval_tx = self.chain.approve_pusd(CTF_EXCHANGE_ADDRESS, MAX_UINT256)
        allowance_after = self.chain.pusd_allowance(who, CTF_EXCHANGE_ADDRESS)
        if allowance_after < REQUIRED_ALLOWANCE:
            raise ApprovalError(
                f"pUSD allowance verification failed: {allowance_after} < {REQUIRED_ALLOWANCE}"
            )

        ctf_before = self.chain.ctf_is_approved_for_all(who, CTF_EXCHANGE_ADDRESS)
        ctf_tx: str | None = None
        if not ctf_before:
            ctf_tx = self.chain.set_ctf_approval_for_all(CTF_EXCHANGE_ADDRESS, True)
        ctf_after = self.chain.ctf_is_approved_for_all(who, CTF_EXCHANGE_ADDRESS)
        if not ctf_after:
            raise ApprovalError("Conditional Tokens setApprovalForAll verification failed")

        return ApprovalReport(
            owner=who,
            pusd_allowance_before=allowance_before,
            pusd_allowance_after=allowance_after,
            pusd_approve_tx=approval_tx,
            ctf_approved_before=ctf_before,
            ctf_approved_after=ctf_after,
            ctf_approve_tx=ctf_tx,
        )
