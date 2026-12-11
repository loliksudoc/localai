from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from .config import ROOT, settings


@dataclass
class User:
    uid: str
    nickname: str
    nickname_key: str
    password_hash: str
    created_at: float
    last_seen: float = 0.0


@dataclass
class Profile:
    uid: str
    facts: list[str] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    updated_at: float = 0.0


class Store(Protocol):
    def find_user(self, nickname_key: str) -> User | None: ...
    def create_user(self, user: User) -> None: ...
    def touch_user(self, uid: str) -> None: ...
    def update_password(self, nickname_key: str, password_hash: str) -> None: ...
    def delete_user(self, nickname_key: str, uid: str) -> None: ...
    def load_profile(self, uid: str) -> Profile: ...
    def save_profile(self, profile: Profile) -> None: ...


class LocalStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._data = {"users": {}, "profiles": {}}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                pass

    def _flush(self) -> None:
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def find_user(self, nickname_key: str) -> User | None:
        with self._lock:
            raw = self._data["users"].get(nickname_key)
            return User(**raw) if raw else None

    def create_user(self, user: User) -> None:
        with self._lock:
            self._data["users"][user.nickname_key] = asdict(user)
            self._flush()

    def touch_user(self, uid: str) -> None:
        with self._lock:
            for record in self._data["users"].values():
                if record["uid"] == uid:
                    record["last_seen"] = time.time()
                    break
            self._flush()

    def update_password(self, nickname_key: str, password_hash: str) -> None:
        with self._lock:
            record = self._data["users"].get(nickname_key)
            if record:
                record["password_hash"] = password_hash
                self._flush()

    def delete_user(self, nickname_key: str, uid: str) -> None:
        with self._lock:
            self._data["users"].pop(nickname_key, None)
            self._data["profiles"].pop(uid, None)
            self._flush()

    def load_profile(self, uid: str) -> Profile:
        with self._lock:
            raw = self._data["profiles"].get(uid)
            return Profile(**raw) if raw else Profile(uid=uid)

    def save_profile(self, profile: Profile) -> None:
        with self._lock:
            profile.updated_at = time.time()
            self._data["profiles"][profile.uid] = asdict(profile)
            self._flush()


class FirestoreStore:
    def __init__(self, credentials_path: Path, project_id: str):
        import firebase_admin
        from firebase_admin import credentials, firestore

        if not firebase_admin._apps:
            firebase_admin.initialize_app(
                credentials.Certificate(str(credentials_path)), {"projectId": project_id}
            )
        self._db = firestore.client()

    def find_user(self, nickname_key: str) -> User | None:
        snapshot = self._db.collection("users").document(nickname_key).get()
        return User(**snapshot.to_dict()) if snapshot.exists else None

    def create_user(self, user: User) -> None:
        reference = self._db.collection("users").document(user.nickname_key)
        if reference.get().exists:
            raise ValueError("nickname taken")
        reference.set(asdict(user))

    def touch_user(self, uid: str) -> None:
        query = self._db.collection("users").where("uid", "==", uid).limit(1).stream()
        for document in query:
            document.reference.update({"last_seen": time.time()})

    def update_password(self, nickname_key: str, password_hash: str) -> None:
        self._db.collection("users").document(nickname_key).update({"password_hash": password_hash})

    def delete_user(self, nickname_key: str, uid: str) -> None:
        self._db.collection("users").document(nickname_key).delete()
        self._db.collection("profiles").document(uid).delete()

    def load_profile(self, uid: str) -> Profile:
        snapshot = self._db.collection("profiles").document(uid).get()
        return Profile(**snapshot.to_dict()) if snapshot.exists else Profile(uid=uid)

    def save_profile(self, profile: Profile) -> None:
        profile.updated_at = time.time()
        self._db.collection("profiles").document(profile.uid).set(asdict(profile))


_store: Store | None = None


def get_store() -> Store:
    global _store
    if _store is None:
        if settings.firebase_credentials and Path(settings.firebase_credentials).exists():
            _store = FirestoreStore(Path(settings.firebase_credentials), settings.firebase_project)
        else:
            _store = LocalStore(ROOT / "var" / "store.json")
    return _store


def store_backend() -> str:
    return type(get_store()).__name__
