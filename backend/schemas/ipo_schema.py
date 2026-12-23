"""Request and response models with input ranges."""
from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.config import IPO_TYPES, SCENARIO_A, SCENARIO_B, SECTORS, SENTIMENTS

Sector = StrEnum("Sector", {f"S{i}": name for i, name in enumerate(SECTORS)})
IpoType = StrEnum("IpoType", {name.upper(): name for name in IPO_TYPES})
Sentiment = StrEnum("Sentiment", {name.upper(): name for name in SENTIMENTS})


class Scenario(StrEnum):
    pre_subscription = SCENARIO_A
    post_subscription = SCENARIO_B


class PredictionRequest(BaseModel):
    """Inputs for one IPO. Amounts are in rupees, issue size in crore rupees."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "scenario": "post_subscription",
                "company_name": "Example Industries",
                "sector": "Industrials & Capital Goods",
                "ipo_type": "Mainboard",
                "issue_price": 250,
                "issue_size_cr": 900,
                "gmp": 45,
                "qib_subscription": 62.5,
                "nii_subscription": 38.2,
                "retail_subscription": 9.4,
                "market_sentiment": "Neutral",
                "market_index_performance": 1.2,
            }
        },
    )

    scenario: Scenario = Scenario.post_subscription
    company_name: str = Field(min_length=2, max_length=120)
    sector: Sector
    ipo_type: IpoType = IpoType.MAINBOARD
    issue_price: float = Field(ge=1, le=50_000, description="Final issue price in ₹")
    issue_size_cr: float = Field(ge=1, le=100_000, description="Total issue size in ₹ crore")
    gmp: float | None = Field(default=None, ge=-5_000, le=50_000, description="GMP in ₹")
    qib_subscription: float | None = Field(default=None, ge=0, le=2_000)
    qib_excludes_anchor: bool = Field(
        default=True,
        description="True for the QIB figure most IPO sites publish, which leaves out anchors",
    )
    nii_subscription: float | None = Field(default=None, ge=0, le=5_000)
    retail_subscription: float | None = Field(default=None, ge=0, le=5_000)
    pe_ratio: float | None = Field(default=None, ge=-1_000, le=2_000)
    revenue_growth: float | None = Field(default=None, ge=-100, le=5_000)
    profit_growth: float | None = Field(default=None, ge=-10_000, le=10_000)
    debt_to_equity: float | None = Field(default=None, ge=0, le=250)
    market_sentiment: Sentiment = Sentiment.NEUTRAL
    market_index_performance: float = Field(
        default=0.0, ge=-60, le=60, description="Nifty 50 change over the last 30 days in %"
    )

    @field_validator("company_name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        value = " ".join(value.split())
        if len(value) < 2 or not value.isprintable():
            raise ValueError("Enter a readable company name")
        return value

    @model_validator(mode="after")
    def _check_scenario(self) -> PredictionRequest:
        if self.scenario == Scenario.post_subscription:
            required = ("qib_subscription", "nii_subscription", "retail_subscription")
            missing = [name for name in required if getattr(self, name) is None]
            if missing:
                raise ValueError(
                    "The post-subscription forecast needs " + ", ".join(missing).replace("_", " ")
                )
            if self.gmp is not None and self.gmp <= -self.issue_price:
                raise ValueError("GMP cannot be lower than minus the issue price")
        return self


class IgnoredInput(BaseModel):
    field: str
    reason: str


class ValidationStatus(BaseModel):
    status: str
    warnings: list[str]
    ignored_inputs: list[IgnoredInput]


class IntervalOut(BaseModel):
    level: float
    low_pct: float
    high_pct: float
    low_price: float
    high_price: float
    method: str


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prediction_id: str
    company_name: str
    scenario: Scenario
    predicted_gain_pct: float
    issue_price: float
    estimated_listing_price: float
    category: str
    category_ranges: dict[str, str]
    interval: IntervalOut
    starting_estimate_pct: float
    typical_error_pct: float
    model_version: str
    training_data: str
    context_as_of: str
    validation: ValidationStatus
    disclaimer: str


class IpoOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    company_name: str
    symbol: str | None
    sector: str | None
    ipo_type: str | None
    issue_price: float
    issue_size_cr: float
    gmp: float | None
    gmp_source: str | None
    qib_subscription: float | None
    nii_subscription: float | None
    retail_subscription: float | None
    total_subscription: float | None
    market_sentiment: str | None
    market_index_performance: float | None
    open_date: date | None
    listing_date: date
    actual_listing_price: float | None
    actual_listing_gain_pct: float | None
    listing_close_price: float | None
    is_synthetic: bool


class IpoPage(BaseModel):
    items: list[IpoOut]
    total: int
    page: int
    page_size: int


class HealthOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    database: bool
    model_loaded: bool
    model_version: str | None


class RetrainJob(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), from_attributes=True)

    id: str
    status: str
    model_version: str | None
    promoted: bool
    metrics: dict | None
    message: str | None
