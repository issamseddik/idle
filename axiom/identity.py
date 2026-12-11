"""
identity.py - persistent identities and signed commitments (AXIOM_PLAN.md 3.4).

The cluster's offline venv has no `cryptography`/`pynacl`, so a signature is HMAC-SHA256 with a per-identity
secret registered with the owner at admission (the owner can verify; identities cannot forge each other).
This is the symmetric stand-in for the paper's signing keys; swapping in ed25519 changes only sign/verify.
"""
import hashlib
import hmac
import json
import os
import secrets


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def sign(key_hex: str, payload: dict) -> str:
    return hmac.new(bytes.fromhex(key_hex), canonical(payload), hashlib.sha256).hexdigest()


def verify(key_hex: str, payload: dict, sig: str) -> bool:
    return bool(sig) and hmac.compare_digest(sign(key_hex, payload), sig)


def signed(key_hex: str, payload: dict) -> dict:
    body = {k: v for k, v in payload.items() if k != "sig"}
    return dict(body, sig=sign(key_hex, body))


def check(key_hex: str, doc: dict) -> bool:
    return verify(key_hex, {k: v for k, v in doc.items() if k != "sig"}, doc.get("sig", ""))


class Registry:
    """The owner's admission list: identity -> secret. Stored mode 600 in run_dir/identities.json."""

    def __init__(self, path):
        self.path = path
        self.ids = json.load(open(path)) if os.path.exists(path) else {}

    def admit(self, ident: str) -> str:
        if ident not in self.ids:
            self.ids[ident] = secrets.token_hex(32)
            tmp = self.path + ".tmp"
            with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as fh:
                json.dump(self.ids, fh)
            os.replace(tmp, self.path)
        return self.ids[ident]

    def key(self, ident):
        return self.ids.get(ident)
