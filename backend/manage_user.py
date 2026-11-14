"""Change an account from the command line:
  python -m backend.manage_user <username> --approve | --enable | --disable | --admin | --user
After upgrading an existing install nobody is an admin yet (migration 0006 makes every account a plain user), so first run
  python -m backend.manage_user <username> --admin"""
import argparse
import sys

from sqlalchemy import select

from alembic import command
from alembic.config import Config
from app import settings
from backend.auth import normalize_username
from backend.db import SessionLocal
from backend.models import User
from backend.routes.admin import change_user

ACTIONS = {"approve": {"status": "active"}, "enable": {"status": "active"}, "disable": {"status": "disabled"},
           "admin": {"role": "admin"}, "user": {"role": "user"}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("username")
    group = parser.add_mutually_exclusive_group(required=True)
    for name in ACTIONS:
        group.add_argument(f"--{name}", action="store_const", const=name, dest="action")
    args = parser.parse_args()
    command.upgrade(Config(str(settings.ROOT / "alembic.ini")), "head")
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.username == normalize_username(args.username)))
        if user is None:
            sys.exit(f"no user named {args.username!r}")
        try:
            change_user(db, user, **ACTIONS[args.action])
        except ValueError as e:
            sys.exit(str(e))
        print(f"{user.username}: role={user.role} status={user.status}")


if __name__ == "__main__":
    main()
