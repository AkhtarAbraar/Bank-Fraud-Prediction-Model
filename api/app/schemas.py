"""Pydantic schemas: 29 mandatory features + optional threshold override."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from uuid import uuid4


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # reject unknown fields -> clean 422

    # 23 numeric features
    income: float
    name_email_similarity: float
    prev_address_months_count: int
    current_address_months_count: int
    customer_age: int
    days_since_request: float
    intended_balcon_amount: float
    zip_count_4w: int
    velocity_6h: float
    velocity_24h: float
    velocity_4w: float
    bank_branch_count_8w: int
    date_of_birth_distinct_emails_4w: int
    credit_risk_score: float
    phone_home_valid: int
    phone_mobile_valid: int
    bank_months_count: int
    has_other_cards: int
    proposed_credit_limit: float
    foreign_request: int
    session_length_in_minutes: float
    keep_alive_session: int
    device_distinct_emails_8w: int

    # 6 categorical features
    payment_type: Literal["AA", "AB", "AC", "AD", "AE"]
    employment_status: Literal["CA", "CB", "CC", "CD", "CE", "CF", "CG"]
    email_is_free: bool
    housing_status: Literal["BA", "BB", "BC", "BD", "BE", "BF", "BG"]
    source: Literal["INTERNET", "TELEAPP"]
    device_os: Literal["linux", "macintosh", "other", "windows", "x11"]

    # adjustable decision threshold (defaults to model's decision_threshold_)
    threshold: float | None = Field(default=None, ge=0, le=1)


class PredictionResponse(BaseModel):
    model_name: str
    model_version: str
    fraud_score: float
    is_fraud: bool
    threshold: float
    request_id: str = Field(default_factory=lambda: uuid4().hex)
    latency_ms: float
