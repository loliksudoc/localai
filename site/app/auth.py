from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
import unicodedata

from .store import User, get_store

NICKNAME = re.compile(r"^[A-Za-z0-9_\-Ѐ-ӿ]{3,24}$")
SCRYPT_N = 1 << 14
SCRYPT_R = 8
SCRYPT_P = 1
KEY_LENGTH = 32


def normalise(nickname: str) -> str:
    return unicodedata.normalize("NFKC", nickname).strip().casefold()


def valid_nickname(nickname: str) -> bool:
    return bool(NICKNAME.match(unicodedata.normalize("NFKC", nickname).strip()))


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=KEY_LENGTH)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, n, r, p, salt_hex, digest_hex = stored.split("$")
        if algorithm != "scrypt":
            return False
        candidate = hashlib.scrypt(
            password.encode(), salt=bytes.fromhex(salt_hex),
            n=int(n), r=int(r), p=int(p), dklen=len(bytes.fromhex(digest_hex)),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(candidate, bytes.fromhex(digest_hex))


def register(nickname: str, password: str) -> User | None:
    store = get_store()
    key = normalise(nickname)
    if store.find_user(key):
        return None
    user = User(
        uid=secrets.token_urlsafe(12),
        nickname=unicodedata.normalize("NFKC", nickname).strip(),
        nickname_key=key,
        password_hash=hash_password(password),
        created_at=time.time(),
        last_seen=time.time(),
    )
    try:
        store.create_user(user)
    except ValueError:
        return None
    return user


def authenticate(nickname: str, password: str) -> User | None:
    store = get_store()
    user = store.find_user(normalise(nickname))
    if user is None:
        hash_password(password)
        return None
    if not verify_password(password, user.password_hash):
        return None
    store.touch_user(user.uid)
    return user
