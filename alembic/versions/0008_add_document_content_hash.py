"""add content_sha256 to documents for duplicate-upload detection

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-16 00:00:00

processing_status is a VARCHAR(20) (native_enum=False), not a PG enum, so
the new 'deleting' status needs no schema change.
"""
import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("content_sha256", sa.String(length=64), nullable=True))
    op.create_index(
        "ix_documents_user_id_content_sha256",
        "documents",
        ["user_id", "content_sha256"],
    )


def downgrade() -> None:
    # Pre-0008 code cannot load the 'deleting' status (validate_strings), so
    # map those rows to 'failed' before the old code runs against this schema.
    # The data is otherwise lost by design: the column is dropped.
    op.execute(
        "UPDATE documents SET processing_status = 'failed', "
        "error_message = 'Deletion interrupted by schema downgrade' "
        "WHERE processing_status = 'deleting'"
    )
    op.drop_index("ix_documents_user_id_content_sha256", table_name="documents")
    op.drop_column("documents", "content_sha256")
