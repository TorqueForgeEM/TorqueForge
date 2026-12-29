"""Issue a license key for the demo (signs it with the private key from tools/licensing/keygen.py).

    uv run python -m tools.licensing.issue --name "Trial" --expires 2026-12-31

The key is printed to stdout; hand it to the user, who pastes it once at the first start of the demo. The full
edition asks for no key. ``--expires`` is the last valid day (inclusive).
"""

from __future__ import annotations

import argparse
import datetime as dt
import os

from cryptography.hazmat.primitives import serialization

from tools.licensing.keygen import DEFAULT_OUT
from torqueforge import licensing


def main() -> None:
    ap = argparse.ArgumentParser(description="Issue a TorqueForge license key.")
    ap.add_argument("--name", required=True, help="name stored in the key")
    ap.add_argument("--expires", help="last valid day, YYYY-MM-DD (inclusive); without it only the build's own date ends the demo")
    ap.add_argument("--key", default=DEFAULT_OUT, help="private key PEM (default: packaging/build/license_private_key.pem)")
    args = ap.parse_args()

    if not os.path.exists(args.key):
        raise SystemExit(f"Private key not found: {args.key}\nRun 'uv run python -m tools.licensing.keygen' first.")
    expires = dt.date.fromisoformat(args.expires) if args.expires else None

    with open(args.key, "rb") as f:
        private = serialization.load_pem_private_key(f.read(), password=None)

    key = licensing.sign(private, "demo", args.name, expires)
    print(key)

    # Reassure the vendor that it verifies against the shipped public key.
    lic = licensing.verify(key)
    assert lic is not None and lic.edition == "demo" and lic.expires == expires, "self-check failed"
    validity = f"until {lic.expires_text()}" if expires else "perpetual"
    print(f"\ndemo license for {args.name!r}, {validity}", flush=True)


if __name__ == "__main__":
    main()
