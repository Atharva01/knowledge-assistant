"""Create an account (there is no public sign-up):  python -m backend.create_user <username>
The first account also adopts conversations created before logins existed."""
import getpass
import sys

from sqlalchemy import func, select, update

from alembic import command
from alembic.config import Config

from app import settings
from backend.auth import hash_password
from backend.db import SessionLocal
from backend.models import Thread, User


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m backend.create_user <username>")
    username = sys.argv[1]
    password = getpass.getpass("Password: ")
    if len(password) < 8:
        sys.exit("password must be at least 8 characters")
    if password != getpass.getpass("Repeat password: "):
        sys.exit("passwords do not match")
    command.upgrade(Config(str(settings.ROOT / "alembic.ini")), "head")  # works before the server has ever run
    with SessionLocal() as db:
        if db.scalar(select(User).where(User.username == username)):
            sys.exit(f"user {username!r} already exists")
        first = db.scalar(select(func.count()).select_from(User)) == 0
        user = User(username=username, password_hash=hash_password(password))
        db.add(user)
        db.flush()  # assigns user.id
        if first:
            db.execute(update(Thread).where(Thread.user_id.is_(None)).values(user_id=user.id))
        db.commit()
    print(f"created {username}" + (" (adopted existing conversations)" if first else ""))


if __name__ == "__main__":
    main()
