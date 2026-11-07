"""Initial schema for analyses and system_settings tables.

Revision ID: 0001_initial
Revises: None
Create Date: 2026-11-07
"""

from alembic import op
import sqlalchemy as sa


revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "analyses",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("media_type", sa.String(20), nullable=False),
        sa.Column("mime_type", sa.String(64), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("file_sha256", sa.String(64), nullable=False),
        sa.Column("prediction_label", sa.String(32), nullable=False),
        sa.Column("suspicion_score", sa.Float(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("uncertainty_threshold_low", sa.Float(), nullable=False),
        sa.Column("uncertainty_threshold_high", sa.Float(), nullable=False),
        sa.Column("model_id", sa.String(64), nullable=False),
        sa.Column("inference_mode", sa.String(32), nullable=False),
        sa.Column("processing_duration_ms", sa.Float(), nullable=False),
        sa.Column("details_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_analyses_media_type", "analyses", ["media_type"])
    op.create_index("ix_analyses_prediction_label", "analyses", ["prediction_label"])
    op.create_index("ix_analyses_created_at", "analyses", ["created_at"])

    op.create_table(
        "system_settings",
        sa.Column("key", sa.String(64), primary_key=True),
        sa.Column("value_json", sa.JSON(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("system_settings")
    op.drop_table("analyses")

