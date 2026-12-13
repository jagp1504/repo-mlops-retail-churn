"""Strict feature contract for active customers at an observation cutoff."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

Count = Annotated[int, Field(strict=True, ge=0)]
Amount = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recency_days: Annotated[int, Field(strict=True, ge=0, le=365)]
    tenure_days: Count
    frequency_lifetime: Count
    distinct_products: Count
    frequency_30d: Count
    monetary_30d: Amount
    frequency_90d: Count
    monetary_90d: Amount
    frequency_180d: Count
    monetary_180d: Amount
    frequency_365d: Count
    monetary_365d: Amount
    monetary_previous_90d: Amount
    mean_days_between_purchases: Amount
    std_days_between_purchases: Amount
    avg_basket_value: Amount
    return_ratio: Amount
    is_uk: Annotated[int, Field(strict=True, ge=0, le=1)]
    monetary_trend_90d: Annotated[float, Field(strict=True, allow_inf_nan=False)]

    @model_validator(mode="after")
    def ordered_windows(self):
        counts = [self.frequency_30d, self.frequency_90d, self.frequency_180d,
                  self.frequency_365d, self.frequency_lifetime]
        amounts = [self.monetary_30d, self.monetary_90d, self.monetary_180d, self.monetary_365d]
        if counts != sorted(counts) or amounts != sorted(amounts):
            raise ValueError("Les cumuls doivent croitre avec la longueur de la fenetre")
        # Same definition as the training population: at least one purchase in [cutoff - 365 d, cutoff).
        if self.frequency_365d < 1:
            raise ValueError("Population active : au moins un achat dans les 365 jours avant la coupure")
        if self.recency_days > self.tenure_days:
            raise ValueError("Population active : le dernier achat ne peut pas preceder le premier")
        return self


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: Features


class PredictionResponse(BaseModel):
    probability: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    label: Annotated[int, Field(ge=0, le=1)]
    model_name: str
    model_version: str
