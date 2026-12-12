from __future__ import annotations

from fastapi import APIRouter, Depends

from .. import hardware
from ..schemas import HardwareResponse

router = APIRouter(tags=["hardware"])


def get_hardware_loader():
    return hardware.load_hardware


@router.get("/hardware", response_model=HardwareResponse)
def list_hardware(load=Depends(get_hardware_loader)) -> dict:
    """The hardware library: one accelerator per row with its vendor-rated board power.

    Watts are a rating, not measured draw; the Plan form lets you override them per job.
    """
    return load()
