"""Request and response models (Pydantic). They validate every request before any model sees it."""
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

CITIES = ("Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune")


class OrderRequest(BaseModel):
    """The raw order columns the models use. Missing distance or rider load is allowed (the pipeline imputes
    them, as in training); a missing weather is not accepted."""
    restaurant_id: int = Field(ge=1, description="Joined to restaurants.csv inside build_features")
    order_ts: str = Field(description="Order time, e.g. 2026-02-11 13:47:00")
    city: Literal["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0, le=200000)
    distance_km: Optional[float] = Field(default=None, ge=0, le=200)
    rider_load: Optional[float] = Field(default=None, ge=0, le=50)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["card", "cod", "upi", "wallet"]
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def _parsable_timestamp(cls, value):
        try:
            pd.to_datetime(value)
        except (ValueError, TypeError) as exc:
            raise ValueError("order_ts must be a date-time such as 2026-02-11 13:47:00") from exc
        return value

    def to_frame(self):
        """One raw row with the same columns and types as data/test.csv (the models then call build_features)."""
        nan = np.nan
        return pd.DataFrame([{
            "restaurant_id": self.restaurant_id, "order_ts": self.order_ts, "city": self.city, "items": self.items,
            "order_value_inr": self.order_value_inr,
            "distance_km": nan if self.distance_km is None else self.distance_km,
            "rider_load": nan if self.rider_load is None else self.rider_load,
            "weather": self.weather, "payment_mode": self.payment_mode, "promo_used": self.promo_used}])


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelResponse(BaseModel):
    cancel_probability: float
    flag: int
    threshold: float
    model_version: str


class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class SupportResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrails: dict
