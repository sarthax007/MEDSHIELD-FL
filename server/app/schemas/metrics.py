from pydantic import BaseModel
from typing import Optional


class AccuracyTrendItem(BaseModel):
    round_number: int
    global_accuracy: Optional[float]
    loss: Optional[float] = None
    local_baseline_accuracy: Optional[float] = None
    ckks_status: str = "Verified • Selective"
    participating_nodes: int = 5


class HospitalParticipationItem(BaseModel):
    hospital_name: str
    contribution_count: int
    local_val_accuracy: float = 0.92
    privacy_status: str = "100% Local • CKKS Encrypted"


class CurrentRoundInfo(BaseModel):
    round_number: int
    status: str
