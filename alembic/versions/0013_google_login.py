"""google login

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-25 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0013'
down_revision: Union[str, Sequence[str], None] = '0012'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema: Google sub and email per account; password_hash may be NULL (Google-only accounts)."""
    with op.batch_alter_table('users', schema=None) as batch_op:
        batch_op.add_column(sa.Column('google_sub', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('email', sa.String(), nullable=True))
        batch_op.alter_column('password_hash', existing_type=sa.String(), nullable=True, existing_nullable=False)
        batch_op.create_unique_constraint('uq_users_google_sub', ['google_sub'])


def downgrade() -> None:
    """Downgrade schema.

    FAILS if any Google-only user (NULL password_hash) exists: password_hash goes back to NOT NULL.
    Delete or give those accounts a password first.
    """
    with op.batch_alter_table('users', schema=None) as batch_op:
        batch_op.drop_constraint('uq_users_google_sub', type_='unique')
        batch_op.drop_column('email')
        batch_op.drop_column('google_sub')
        batch_op.alter_column('password_hash', existing_type=sa.String(), nullable=False, existing_nullable=True)
