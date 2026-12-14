"""hardware library: consumer GeForce cards for home AI rigs (spec v2)

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-14

Rated board power from NVIDIA's GeForce spec pages, section "Thermal and Power Specs",
read 2026-12-14 (Founders Edition / reference design; partner cards may differ):
  RTX 5090          575 W  Total Graphics Power  https://www.nvidia.com/en-gb/geforce/graphics-cards/50-series/rtx-5090/
  RTX 5080          360 W  Total Graphics Power  https://www.nvidia.com/en-gb/geforce/graphics-cards/50-series/rtx-5080/
  RTX 4080 SUPER    320 W  Total Graphics Power  https://www.nvidia.com/en-gb/geforce/graphics-cards/40-series/rtx-4080-family/
  RTX 3060 12GB     170 W  Graphics Card Power   https://www.nvidia.com/en-gb/geforce/graphics-cards/30-series/rtx-3060-3060ti/
  RTX 4060 Ti 16GB  165 W  Total Graphics Power  https://www.nvidia.com/en-gb/geforce/graphics-cards/40-series/rtx-4060-4060ti/
                           (the page gives 160 W for the 8GB card, 165 W for the 16GB card)

The values are copied here (migrations must not change when app code does) from
camltc.hardware.HARDWARE_LIBRARY; tests/test_hardware.py checks they agree.
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

ADDED = [
    ("rtx3060-12gb", "NVIDIA RTX 3060 12GB", "NVIDIA", "gpu", 170.0),
    ("rtx4060ti-16gb", "NVIDIA RTX 4060 Ti 16GB", "NVIDIA", "gpu", 165.0),
    ("rtx4080-super", "NVIDIA RTX 4080 SUPER", "NVIDIA", "gpu", 320.0),
    ("rtx5080", "NVIDIA RTX 5080", "NVIDIA", "gpu", 360.0),
    ("rtx5090", "NVIDIA RTX 5090", "NVIDIA", "gpu", 575.0),
]

hardware = sa.table(
    "hardware",
    sa.column("key", sa.String), sa.column("label", sa.String), sa.column("vendor", sa.String),
    sa.column("kind", sa.String), sa.column("power_w", sa.Float), sa.column("source", sa.String),
)


def upgrade() -> None:
    conn = op.get_bind()
    existing = {r[0] for r in conn.execute(sa.select(hardware.c.key))}
    for key, label, vendor, kind, watts in ADDED:
        values = {"label": label, "vendor": vendor, "kind": kind, "power_w": watts, "source": "vendor_rating"}
        if key in existing:
            conn.execute(hardware.update().where(hardware.c.key == key).values(**values))
        else:
            conn.execute(hardware.insert().values(key=key, **values))


def downgrade() -> None:
    op.execute(hardware.delete().where(hardware.c.key.in_([row[0] for row in ADDED])))
