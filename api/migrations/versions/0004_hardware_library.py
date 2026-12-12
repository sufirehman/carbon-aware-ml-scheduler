"""hardware library: common GPUs with vendor-rated board power

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-12

The values are copied here (migrations must not change when app code does) from
camltc.hardware.HARDWARE_LIBRARY; tests/test_hardware.py checks they agree.
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

LIBRARY = [
    ("t4", "NVIDIA T4", "NVIDIA", "gpu", 70.0),
    ("l4", "NVIDIA L4", "NVIDIA", "gpu", 72.0),
    ("a10", "NVIDIA A10", "NVIDIA", "gpu", 150.0),
    ("v100-pcie", "NVIDIA V100 PCIe", "NVIDIA", "gpu", 250.0),
    ("v100-sxm2", "NVIDIA V100 SXM2", "NVIDIA", "gpu", 300.0),
    ("l40", "NVIDIA L40", "NVIDIA", "gpu", 300.0),
    ("l40s", "NVIDIA L40S", "NVIDIA", "gpu", 350.0),
    ("a100-pcie-80gb", "NVIDIA A100 PCIe 80GB", "NVIDIA", "gpu", 300.0),
    ("a100", "NVIDIA A100 SXM", "NVIDIA", "gpu", 400.0),
    ("h100-pcie", "NVIDIA H100 PCIe", "NVIDIA", "gpu", 350.0),
    ("h100", "NVIDIA H100 SXM", "NVIDIA", "gpu", 700.0),
    ("h200", "NVIDIA H200 SXM", "NVIDIA", "gpu", 700.0),
    ("rtx3090", "NVIDIA RTX 3090", "NVIDIA", "gpu", 350.0),
    ("rtx4090", "NVIDIA RTX 4090", "NVIDIA", "gpu", 450.0),
    ("rtx-a6000", "NVIDIA RTX A6000", "NVIDIA", "gpu", 300.0),
    ("rtx6000-ada", "NVIDIA RTX 6000 Ada", "NVIDIA", "gpu", 300.0),
    ("mi250x", "AMD Instinct MI250X", "AMD", "gpu", 560.0),
    ("mi300x", "AMD Instinct MI300X", "AMD", "gpu", 750.0),
    ("cpu", "CPU workstation", "generic", "cpu", 65.0),
]
NEW_KEYS = [row[0] for row in LIBRARY if row[0] not in {"cpu", "t4", "l4", "rtx4090", "a100", "h100"}]

hardware = sa.table(
    "hardware",
    sa.column("key", sa.String), sa.column("label", sa.String), sa.column("vendor", sa.String),
    sa.column("kind", sa.String), sa.column("power_w", sa.Float), sa.column("source", sa.String),
)


def upgrade() -> None:
    conn = op.get_bind()
    existing = {r[0] for r in conn.execute(sa.select(hardware.c.key))}
    for key, label, vendor, kind, watts in LIBRARY:
        values = {"label": label, "vendor": vendor, "kind": kind, "power_w": watts, "source": "vendor_rating"}
        if key in existing:
            conn.execute(hardware.update().where(hardware.c.key == key).values(**values))
        else:
            conn.execute(hardware.insert().values(key=key, **values))


def downgrade() -> None:
    op.execute(hardware.delete().where(hardware.c.key.in_(NEW_KEYS)))
