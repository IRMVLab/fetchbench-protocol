"""In-memory Ed25519 signing and verification (zero subprocess/temp-file overhead)."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


def generate_ed25519_keypair() -> Tuple[str, str]:
    """Generate an Ed25519 (private_pem, public_pem) pair in memory."""
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("ascii")
    return priv_pem, pub_pem


def sign_ed25519(private_key: str | Path, message: bytes) -> str:
    """Sign raw bytes with Ed25519 and return standard Base64 signature string."""
    if isinstance(private_key, Path) or (isinstance(private_key, str) and "BEGIN " not in private_key):
        pem_bytes = Path(private_key).read_bytes()
    else:
        pem_bytes = private_key.encode("ascii")
    key = serialization.load_pem_private_key(pem_bytes, password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("expected an Ed25519 private key")
    return base64.b64encode(key.sign(message)).decode("ascii")


def verify_ed25519(public_key: str | Path, signature_b64: str, message: bytes) -> bool:
    """Verify Base64 Ed25519 signature in memory. Returns True if valid, False otherwise."""
    try:
        if isinstance(public_key, Path) or (isinstance(public_key, str) and "BEGIN " not in public_key):
            pem_bytes = Path(public_key).read_bytes()
        else:
            pem_bytes = public_key.encode("ascii")
        key = serialization.load_pem_public_key(pem_bytes)
        if not isinstance(key, Ed25519PublicKey):
            return False
        sig = base64.b64decode(signature_b64, validate=True)
        key.verify(sig, message)
        return True
    except (InvalidSignature, ValueError, OSError):
        return False
