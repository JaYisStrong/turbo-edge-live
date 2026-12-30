"""EIP-712 order ID candidates for V2 SignedOrder timeout reconciliation.

The CLOB V2 signed order uses the ``Polymarket CTF Exchange`` EIP-712 domain
(version "2"). On submission timeout this bot computes both plausible order
identifiers (the EIP-712 digest and the order contents hash) locally and queries
``get_order`` for each before ever retrying a post.
"""

from __future__ import annotations

from dataclasses import dataclass

from eth_abi.abi import encode as abi_encode
from eth_utils import keccak, to_checksum_address
from polymarket.models.clob.orders import SignedOrder

PROTOCOL_NAME = "Polymarket CTF Exchange"
PROTOCOL_VERSION = "2"
CHAIN_ID = 137

ORDER_TYPE_STRING = (
    "Order("
    "uint256 salt,"
    "address maker,"
    "address signer,"
    "uint256 tokenId,"
    "uint256 makerAmount,"
    "uint256 takerAmount,"
    "uint8 side,"
    "uint8 signatureType,"
    "uint256 timestamp,"
    "bytes32 metadata,"
    "bytes32 builder"
    ")"
)
DOMAIN_TYPE_STRING = (
    "EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)"
)
ORDER_TYPE_HASH = keccak(ORDER_TYPE_STRING.encode("utf-8"))
DOMAIN_TYPE_HASH = keccak(DOMAIN_TYPE_STRING.encode("utf-8"))
PROTOCOL_NAME_HASH = keccak(PROTOCOL_NAME.encode("utf-8"))
PROTOCOL_VERSION_HASH = keccak(PROTOCOL_VERSION.encode("utf-8"))


class OrderIdError(ValueError):
    """Malformed signed order for ID computation."""


def _strip_0x(value: str) -> str:
    return value[2:] if value.startswith(("0x", "0X")) else value


def _bytes32(value: str, field: str) -> bytes:
    raw = bytes.fromhex(_strip_0x(value))
    if len(raw) > 32:
        raise OrderIdError(f"{field} exceeds bytes32")
    return raw.rjust(32, b"\x00")


def _encode_side(side: str) -> int:
    if side == "BUY":
        return 0
    if side == "SELL":
        return 1
    raise OrderIdError(f"unsupported order side: {side!r}")


def domain_separator(exchange_address: str, chain_id: int = CHAIN_ID) -> bytes:
    encoded = abi_encode(
        ["bytes32", "bytes32", "bytes32", "uint256", "address"],
        [
            DOMAIN_TYPE_HASH,
            PROTOCOL_NAME_HASH,
            PROTOCOL_VERSION_HASH,
            int(chain_id),
            to_checksum_address(exchange_address),
        ],
    )
    return keccak(encoded)


def order_contents_hash(signed: SignedOrder) -> str:
    """Return the EIP-712 struct hash (``hashStruct(Order)``) as 0x hex."""
    encoded = abi_encode(
        [
            "bytes32",
            "uint256",
            "address",
            "address",
            "uint256",
            "uint256",
            "uint256",
            "uint8",
            "uint8",
            "uint256",
            "bytes32",
            "bytes32",
        ],
        [
            ORDER_TYPE_HASH,
            int(signed.salt),
            to_checksum_address(signed.maker),
            to_checksum_address(signed.signer),
            int(signed.token_id),
            int(signed.maker_amount),
            int(signed.taker_amount),
            _encode_side(signed.side),
            int(signed.signature_type),
            int(signed.timestamp),
            _bytes32(signed.metadata, "metadata"),
            _bytes32(signed.builder, "builder"),
        ],
    )
    return "0x" + keccak(encoded).hex()


def order_digest(signed: SignedOrder, exchange_address: str, chain_id: int = CHAIN_ID) -> str:
    """Return the full EIP-712 digest signed by the maker/signer."""
    separator = domain_separator(exchange_address, chain_id)
    contents = bytes.fromhex(_strip_0x(order_contents_hash(signed)))
    return "0x" + keccak(b"\x19\x01" + separator + contents).hex()


@dataclass(frozen=True, slots=True)
class OrderIdCandidates:
    digest: str
    contents_hash: str

    @property
    def primary(self) -> str:
        return self.digest

    @property
    def candidates(self) -> tuple[str, ...]:
        if self.contents_hash == self.digest:
            return (self.digest,)
        return (self.digest, self.contents_hash)


def compute_order_ids(
    signed: SignedOrder, exchange_address: str, chain_id: int = CHAIN_ID
) -> OrderIdCandidates:
    return OrderIdCandidates(
        digest=order_digest(signed, exchange_address, chain_id),
        contents_hash=order_contents_hash(signed),
    )
