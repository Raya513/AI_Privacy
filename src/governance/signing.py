"""
Cryptographic signing utilities for provenance.

Tier-1 ready path:
- Use Ed25519 signatures from `cryptography`.
Fallback:
- HMAC-SHA256 (not a digital signature; acceptable for internal integrity, not public verification)

Add to requirements.txt:
    cryptography>=42.0.0
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from dataclasses import dataclass
from typing import Any, Dict, Optional

try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
    from cryptography.hazmat.primitives import serialization

    _CRYPTO_OK = True
except Exception:
    _CRYPTO_OK = False


@dataclass(frozen=True)
class SignatureBundle:
    alg: str
    signature_b64: str
    public_key_b64: Optional[str] = None  # for ed25519
    key_id: Optional[str] = None          # optional key identifier


def _canonical_json(obj: Dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def generate_ed25519_keypair() -> tuple[bytes, bytes]:
    if not _CRYPTO_OK:
        raise RuntimeError("cryptography not installed; cannot generate Ed25519 keys.")
    sk = Ed25519PrivateKey.generate()
    pk = sk.public_key()
    sk_bytes = sk.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pk_bytes = pk.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return sk_bytes, pk_bytes


def sign_provenance(
    payload: Dict[str, Any],
    *,
    ed25519_private_key_raw: Optional[bytes] = None,
    hmac_secret: Optional[bytes] = None,
) -> SignatureBundle:
    msg = _canonical_json(payload)

    if ed25519_private_key_raw is not None:
        if not _CRYPTO_OK:
            raise RuntimeError("cryptography not installed; cannot sign with Ed25519.")
        sk = Ed25519PrivateKey.from_private_bytes(ed25519_private_key_raw)
        sig = sk.sign(msg)
        pk = sk.public_key().public_bytes(
            encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
        )
        return SignatureBundle(
            alg="ed25519",
            signature_b64=base64.b64encode(sig).decode("ascii"),
            public_key_b64=base64.b64encode(pk).decode("ascii"),
        )

    if hmac_secret is None:
        raise ValueError("Provide ed25519_private_key_raw or hmac_secret.")

    sig = hmac.new(hmac_secret, msg, hashlib.sha256).digest()
    return SignatureBundle(alg="hmac-sha256", signature_b64=base64.b64encode(sig).decode("ascii"))


def verify_provenance(payload: Dict[str, Any], bundle: SignatureBundle, *, hmac_secret: Optional[bytes] = None) -> bool:
    msg = _canonical_json(payload)

    if bundle.alg == "ed25519":
        if not _CRYPTO_OK or not bundle.public_key_b64:
            return False
        pk_bytes = base64.b64decode(bundle.public_key_b64)
        pk = Ed25519PublicKey.from_public_bytes(pk_bytes)
        sig = base64.b64decode(bundle.signature_b64)
        try:
            pk.verify(sig, msg)
            return True
        except Exception:
            return False

    if bundle.alg == "hmac-sha256":
        if hmac_secret is None:
            return False
        expected = hmac.new(hmac_secret, msg, hashlib.sha256).digest()
        return hmac.compare_digest(expected, base64.b64decode(bundle.signature_b64))

    return False
