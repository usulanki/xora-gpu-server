"""Checks the pass (JWT, Ed25519) that comes with every request. Without a good one nothing happens."""

import base64
import hashlib
import hmac
import time

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

EMPTY_SHA = hashlib.sha256(b"").hexdigest()
MAX_AGE = 70  # A pass is made for 60 seconds.
LEEWAY = 5


class No(Exception):
    """A request the server turns down. The text is shown to the user."""

    def __init__(self, status: int, why: str):
        super().__init__(why)
        self.status = status


def code_of(certificate: bytes) -> str:
    """The server code: the first 80 bits of the certificate's SHA-256, in base32."""
    text = base64.b32encode(hashlib.sha256(certificate).digest()[:10]).decode()
    return "-".join(text[i : i + 4] for i in range(0, 16, 4))


def read_key(pem: str) -> Ed25519PublicKey:
    key = serialization.load_pem_public_key(pem.encode())
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("This is not an Ed25519 public key.")
    return key


class Gate:
    def __init__(self, pem: str, code: str):
        self.key = read_key(pem)
        self.code = code
        self.used: dict[str, float] = {}

    def check(self, header: str | None, method: str, path: str, scope: str, job: str = "server") -> dict:
        if not header or not header.startswith("Bearer "):
            raise No(401, "No pass")
        try:
            p = jwt.decode(
                header[7:],
                self.key,
                algorithms=["EdDSA"],
                audience=self.code,
                issuer="xora-studio",
                leeway=LEEWAY,
                options={"require": ["iss", "aud", "sub", "exp", "iat", "jti"]},
            )
        except jwt.ExpiredSignatureError:
            raise No(401, "Pass has run out") from None
        except jwt.InvalidAudienceError:
            raise No(401, "Pass is for another server") from None
        except jwt.PyJWTError:
            raise No(401, "Signed by another key") from None
        now = time.time()
        if now - p["iat"] > MAX_AGE + LEEWAY:
            raise No(401, "Pass has run out")
        if p.get("req") != f"{method} {path}" or p["sub"] != job or p.get("scope") != scope:
            raise No(403, "Pass is for something else")
        for jti in [j for j, end in self.used.items() if end < now]:
            del self.used[jti]
        if not p["jti"] or p["jti"] in self.used:
            raise No(401, "Pass already used")
        self.used[p["jti"]] = now + MAX_AGE + 2 * LEEWAY + 10
        return p

    @staticmethod
    def matches(p: dict, sha: str) -> None:
        if not hmac.compare_digest(str(p.get("body", "")), sha):
            raise No(400, "Content does not match the pass")
