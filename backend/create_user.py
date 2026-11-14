"""Create an account from the command line:  python -m backend.create_user <username> [--admin]
Works whatever the registration mode is."""
import getpass
import sys

from alembic import command
from alembic.config import Config

from app import settings
from backend.auth import UsernameTaken, create_user
from backend.db import SessionLocal


def main() -> None:
    args = sys.argv[1:]
    admin = "--admin" in args
    names = [a for a in args if a != "--admin"]
    if len(names) != 1:
        sys.exit("usage: python -m backend.create_user <username> [--admin]")
    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Repeat password: "):
        sys.exit("passwords do not match")
    command.upgrade(Config(str(settings.ROOT / "alembic.ini")), "head")  # works before the server has ever run
    with SessionLocal() as db:
        try:
            user = create_user(db, names[0], password, role="admin" if admin else "user")
        except ValueError as e:
            sys.exit(str(e))
        except UsernameTaken:
            sys.exit(f"user {names[0]!r} already exists")
    print(f"created {user.username}" + (" (admin)" if admin else ""))


if __name__ == "__main__":
    main()
