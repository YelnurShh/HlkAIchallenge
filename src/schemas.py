from __future__ import annotations
from pydantic import BaseModel, Field, EmailStr
from typing import Dict, Optional, Any


class AnswerValue(BaseModel):
    status: str
    actual: float
    evidence_txn_id: Optional[str] = None


class SubmissionModel(BaseModel):
    team: str
    contact_email: EmailStr
    model: str
    answers: Dict[str, Dict[str, Optional[AnswerValue | Any]]]
