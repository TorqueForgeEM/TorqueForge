"""License keys: Ed25519 signing (vendor side) and verification (the shipped program)."""

import datetime as dt

import pytest

from torqueforge import licensing

ed25519 = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519",
                              reason="cryptography not installed")


@pytest.fixture
def signing_key(monkeypatch):
    """A throwaway key pair; the program's public key is patched to match it."""
    private = ed25519.Ed25519PrivateKey.generate()
    import torqueforge._license_pubkey as pub
    monkeypatch.setattr(pub, "PUBLIC_KEY_HEX", private.public_key().public_bytes_raw().hex())
    return private


def test_roundtrip_full_with_expiry(signing_key):
    key = licensing.sign(signing_key, "full", "ACME GmbH", dt.date(2027, 12, 31))
    lic = licensing.verify(key)
    assert lic == licensing.License("full", "ACME GmbH", dt.date(2027, 12, 31))
    assert not lic.is_expired(dt.date(2027, 12, 31))  # inclusive
    assert lic.is_expired(dt.date(2028, 1, 1))


def test_roundtrip_perpetual(signing_key):
    lic = licensing.verify(licensing.sign(signing_key, "full", "Owner", None))
    assert lic.expires is None
    assert not lic.is_expired(dt.date(2100, 1, 1))
    assert lic.expires_text() == ""


def test_demo_key(signing_key):
    lic = licensing.verify(licensing.sign(signing_key, "demo", "Trial", dt.date(2026, 12, 31)))
    assert lic.edition == "demo"


def test_formatting_is_lenient(signing_key):
    key = licensing.sign(signing_key, "full", "X", None)
    assert "-" in key  # grouped into readable blocks
    assert licensing.verify(f"  {key.lower().replace('-', '  ')}  ") is not None  # spaces, case, dashes ignored


def test_tampered_key_is_rejected(signing_key):
    key = licensing.sign(signing_key, "full", "X", None)
    assert licensing.verify(key[:-4] + "AAAA") is None


def test_wrong_public_key_is_rejected(signing_key, monkeypatch):
    key = licensing.sign(signing_key, "full", "X", None)
    other = ed25519.Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex()
    import torqueforge._license_pubkey as pub
    monkeypatch.setattr(pub, "PUBLIC_KEY_HEX", other)
    assert licensing.verify(key) is None


def test_garbage_is_rejected(signing_key):
    for junk in ("", "not-a-key", "AAAA.BBBB", "....", "x" * 300):
        assert licensing.verify(junk) is None
