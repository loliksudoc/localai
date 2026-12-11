from __future__ import annotations

import argparse
import getpass
import sys
import time
from datetime import datetime

from app import auth
from app.config import settings
from app.store import get_store, store_backend

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")


def _ask_password() -> str | None:
    first = getpass.getpass("Пароль: ")
    if len(first) < settings.min_password_chars:
        print(f"пароль короче {settings.min_password_chars} символов", file=sys.stderr)
        return None
    if first != getpass.getpass("Повторите: "):
        print("пароли не совпадают", file=sys.stderr)
        return None
    return first


def add_user(nickname: str) -> int:
    if not auth.valid_nickname(nickname):
        print("никнейм: 3-24 символа, буквы, цифры, дефис, подчёркивание", file=sys.stderr)
        return 1
    if get_store().find_user(auth.normalise(nickname)):
        print("такой никнейм уже занят", file=sys.stderr)
        return 1
    password = _ask_password()
    if password is None:
        return 1
    user = auth.register(nickname, password)
    if user is None:
        print("не удалось создать пользователя", file=sys.stderr)
        return 1
    print(f"создан {user.nickname} (uid {user.uid}) в хранилище {store_backend()}")
    return 0


def set_password(nickname: str) -> int:
    store = get_store()
    user = store.find_user(auth.normalise(nickname))
    if user is None:
        print("пользователь не найден", file=sys.stderr)
        return 1
    password = _ask_password()
    if password is None:
        return 1
    store.update_password(user.nickname_key, auth.hash_password(password))
    print(f"пароль для {user.nickname} обновлён")
    return 0


def show_user(nickname: str) -> int:
    store = get_store()
    user = store.find_user(auth.normalise(nickname))
    if user is None:
        print("пользователь не найден", file=sys.stderr)
        return 1
    profile = store.load_profile(user.uid)
    created = datetime.fromtimestamp(user.created_at).strftime("%Y-%m-%d %H:%M")
    seen = datetime.fromtimestamp(user.last_seen).strftime("%Y-%m-%d %H:%M") if user.last_seen else "никогда"
    print(f"никнейм:    {user.nickname}")
    print(f"uid:        {user.uid}")
    print(f"создан:     {created}")
    print(f"был(а):     {seen}")
    print(f"фактов:     {len(profile.facts)}")
    print(f"сообщений:  {len(profile.messages)}")
    for fact in profile.facts:
        print(f"  - {fact}")
    return 0


def delete_user(nickname: str) -> int:
    store = get_store()
    user = store.find_user(auth.normalise(nickname))
    if user is None:
        print("пользователь не найден", file=sys.stderr)
        return 1
    if input(f"удалить {user.nickname} вместе с памятью? [y/N] ").strip().lower() != "y":
        print("отменено")
        return 1
    store.delete_user(user.nickname_key, user.uid)
    print(f"{user.nickname} удалён")
    return 0


def check() -> int:
    backend = store_backend()
    print(f"хранилище: {backend}")
    if backend == "LocalStore":
        print("Firestore не подключён: укажите FIREBASE_CREDENTIALS в .env")
        return 0
    store = get_store()
    probe = f"healthcheck-{int(time.time())}"
    store._db.collection("healthcheck").document(probe).set({"at": time.time()})
    store._db.collection("healthcheck").document(probe).delete()
    print(f"проект {settings.firebase_project}: запись и удаление прошли успешно")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Управление пользователями Ailan")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("adduser", help="создать пользователя")
    add.add_argument("nickname")

    passwd = sub.add_parser("passwd", help="сменить пароль")
    passwd.add_argument("nickname")

    show = sub.add_parser("show", help="показать профиль")
    show.add_argument("nickname")

    delete = sub.add_parser("deluser", help="удалить пользователя и его память")
    delete.add_argument("nickname")

    sub.add_parser("check", help="проверить подключение к хранилищу")

    args = parser.parse_args()
    if args.command == "adduser":
        return add_user(args.nickname)
    if args.command == "passwd":
        return set_password(args.nickname)
    if args.command == "show":
        return show_user(args.nickname)
    if args.command == "deluser":
        return delete_user(args.nickname)
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
