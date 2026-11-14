"""documents per user

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-14 20:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0004'
down_revision: Union[str, Sequence[str], None] = '0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema: documents get an owner; the key becomes (user, hash) instead of the hash alone."""
    op.rename_table('documents', 'documents_old')
    op.create_table('documents',
    sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('user_id', sa.Integer(), nullable=True),
    sa.Column('doc_hash', sa.String(), nullable=False),
    sa.Column('source', sa.String(), nullable=False),
    sa.Column('status', sa.String(), nullable=False),
    sa.Column('error', sa.String(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('user_id', 'doc_hash')
    )
    with op.batch_alter_table('documents', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_documents_user_id'), ['user_id'], unique=False)
    # existing rows belong to the legacy shared collection (user_id NULL until `python -m backend.claim_documents`)
    op.execute("INSERT INTO documents (user_id, doc_hash, source, status, error, created_at) "
               "SELECT NULL, doc_hash, source, status, error, created_at FROM documents_old")
    op.drop_table('documents_old')


def downgrade() -> None:
    """Downgrade schema (rows of the same hash for different users collapse to one)."""
    op.rename_table('documents', 'documents_new')
    op.create_table('documents',
    sa.Column('doc_hash', sa.String(), nullable=False),
    sa.Column('source', sa.String(), nullable=False),
    sa.Column('status', sa.String(), nullable=False),
    sa.Column('error', sa.String(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint('doc_hash')
    )
    op.execute("INSERT OR IGNORE INTO documents (doc_hash, source, status, error, created_at) "
               "SELECT doc_hash, source, status, error, created_at FROM documents_new")
    op.drop_table('documents_new')
