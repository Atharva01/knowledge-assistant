"""Create an account from the command line:  python -m backend.create_user <username>
Works whether or not sign-up is open. The first account also adopts conversations created before logins existed."""
import getpass
import sys

from alembic import command
from alembic.config import Config

from app import settings
from backend.auth import UsernameTaken, create_user
from backend.db import SessionLocal


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m backend.create_user <username>")
    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Repeat password: "):
        sys.exit("passwords do not match")
    command.upgrade(Config(str(settings.ROOT / "alembic.ini")), "head")  # works before the server has ever run
    with SessionLocal() as db:
        try:
            user = create_user(db, sys.argv[1], password)
        except ValueError as e:
            sys.exit(str(e))
        except UsernameTaken:
            sys.exit(f"user {sys.argv[1]!r} already exists")
    print(f"created {user.username}")


if __name__ == "__main__":
    main()
