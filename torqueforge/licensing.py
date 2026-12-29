"""License keys: an Ed25519-signed token that unlocks the demo of TorqueForge (the full edition asks for none).

A key is ``base64url(payload) . base64url(signature)``, grouped into blocks for readability. The payload names
the edition ("demo"/"full"), the customer and an optional expiry date. Only the holder of the private key
(``tools/licensing``) can produce a valid key; the program ships only the matching public key (``_license_pubkey``),
so a key cannot be forged from the binary. The check runs on the user's computer and is not copy protection
against a determined attacker, but it keeps honest users to the agreed terms.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class License:
    edition: str
    name: str
    expires: dt.date | None

    def is_expired(self, today: dt.date | None = None) -> bool:
        return self.expires is not None and (today or dt.date.today()) > self.expires

    def expires_text(self) -> str:
        return self.expires.isoformat() if self.expires else ""  # (ISO 8601: unambiguous in every language)


# Base32 (A-Z, 2-7) so the readability dashes never collide with a character of the alphabet (unlike base64,
# whose urlsafe alphabet contains "-").
def _b32e(b: bytes) -> str:
    return base64.b32encode(b).decode("ascii").rstrip("=")


def _b32d(s: str) -> bytes:
    return base64.b32decode(s + "=" * (-len(s) % 8))


def format_key(token: str) -> str:
    """Group a raw token into 6-character blocks separated by dashes (easier to read and type)."""
    t = token.replace("-", "")
    return "-".join(t[i:i + 6] for i in range(0, len(t), 6))


def _clean(key: str) -> str:
    return "".join(key.split()).replace("-", "").upper()


def _payload_bytes(edition: str, name: str, expires: dt.date | None) -> bytes:
    data = {"ed": edition, "to": name}
    if expires is not None:
        data["exp"] = expires.isoformat()
    return json.dumps(data, separators=(",", ":"), sort_keys=True).encode("utf-8")


def sign(private_key, edition: str, name: str, expires: dt.date | None) -> str:
    """Produce a formatted license key. ``private_key``: an ``Ed25519PrivateKey`` (tools/licensing only)."""
    payload = _payload_bytes(edition, name, expires)
    return format_key(_b32e(payload) + "." + _b32e(private_key.sign(payload)))


def verify(key: str) -> License | None:
    """Return the ``License`` carried by ``key`` if its signature matches the shipped public key, else None."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric import ed25519

    from ._license_pubkey import PUBLIC_KEY_HEX

    try:
        token = _clean(key)
        p_b64, _, s_b64 = token.partition(".")
        if not s_b64:
            return None
        payload, sig = _b32d(p_b64), _b32d(s_b64)
        ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(PUBLIC_KEY_HEX)).verify(sig, payload)
        data = json.loads(payload)
        expires = dt.date.fromisoformat(data["exp"]) if data.get("exp") else None
        return License(edition=data.get("ed", ""), name=data.get("to", ""), expires=expires)
    except (InvalidSignature, ValueError, KeyError, binascii.Error, json.JSONDecodeError):
        return None
