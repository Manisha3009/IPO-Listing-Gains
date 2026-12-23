"""SQLAlchemy models. database/schema.sql holds the same tables as PostgreSQL DDL."""
from __future__ import annotations

import uuid
from datetime import UTC, date, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class Ipo(Base):
    """One listed IPO. Column names match the processed dataset."""

    __tablename__ = "ipos"
    __table_args__ = (
        UniqueConstraint("company_name", "listing_date", name="uq_ipos_company_listing"),
        CheckConstraint("issue_price > 0", name="ck_ipos_issue_price"),
        Index("ix_ipos_listing_date", "listing_date"),
        Index("ix_ipos_sector", "sector"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company_name: Mapped[str] = mapped_column(String(200))
    symbol: Mapped[str | None] = mapped_column(String(40))
    sector: Mapped[str | None] = mapped_column(String(60))
    ipo_type: Mapped[str | None] = mapped_column(String(20))
    issue_price: Mapped[float] = mapped_column(Float)
    issue_size_cr: Mapped[float] = mapped_column(Float)
    fresh_issue_cr: Mapped[float | None] = mapped_column(Float)
    ofs_cr: Mapped[float | None] = mapped_column(Float)
    gmp: Mapped[float | None] = mapped_column(Float)
    qib_subscription: Mapped[float | None] = mapped_column(Float)
    nii_subscription: Mapped[float | None] = mapped_column(Float)
    retail_subscription: Mapped[float | None] = mapped_column(Float)
    employee_subscription: Mapped[float | None] = mapped_column(Float)
    total_subscription: Mapped[float | None] = mapped_column(Float)
    pe_ratio: Mapped[float | None] = mapped_column(Float)
    revenue_growth: Mapped[float | None] = mapped_column(Float)
    profit_growth: Mapped[float | None] = mapped_column(Float)
    debt_to_equity: Mapped[float | None] = mapped_column(Float)
    market_sentiment: Mapped[str | None] = mapped_column(String(20))
    market_index_performance: Mapped[float | None] = mapped_column(Float)
    listing_date: Mapped[date] = mapped_column(Date)
    actual_listing_price: Mapped[float | None] = mapped_column(Float)
    actual_listing_gain_pct: Mapped[float | None] = mapped_column(Float)
    open_date: Mapped[date | None] = mapped_column(Date)
    close_date: Mapped[date | None] = mapped_column(Date)
    close_date_estimated: Mapped[bool] = mapped_column(Boolean, default=False)
    gmp_as_of: Mapped[date | None] = mapped_column(Date)
    gmp_source: Mapped[str | None] = mapped_column(String(40))
    subscription_as_of: Mapped[date | None] = mapped_column(Date)
    market_index_performance_at_close: Mapped[float | None] = mapped_column(Float)
    market_sentiment_at_close: Mapped[str | None] = mapped_column(String(20))
    listing_close_price: Mapped[float | None] = mapped_column(Float)
    data_source: Mapped[str | None] = mapped_column(String(60))
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    features: Mapped[list[IpoFeature]] = relationship(
        back_populates="ipo", cascade="all, delete-orphan", passive_deletes=True
    )


class IpoFeature(Base):
    """Engineered features of one IPO as they were known at the prediction date."""

    __tablename__ = "ipo_features"
    __table_args__ = (UniqueConstraint("ipo_id", "scenario", name="uq_ipo_features_scenario"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ipo_id: Mapped[int] = mapped_column(ForeignKey("ipos.id", ondelete="CASCADE"))
    scenario: Mapped[str] = mapped_column(String(30))
    prediction_date: Mapped[date | None] = mapped_column(Date)
    values: Mapped[dict] = mapped_column(JSON)

    ipo: Mapped[Ipo] = relationship(back_populates="features")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    version: Mapped[str] = mapped_column(String(60), primary_key=True)
    data_label: Mapped[str] = mapped_column(String(20))
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
    dataset_rows: Mapped[int] = mapped_column(Integer)
    dataset_fingerprint: Mapped[str] = mapped_column(String(64))
    metrics: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class Prediction(Base):
    """History of forecasts. No user identity or network address is stored."""

    __tablename__ = "predictions"
    __table_args__ = (Index("ix_predictions_created_at", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    company_name: Mapped[str] = mapped_column(String(200))
    scenario: Mapped[str] = mapped_column(String(30))
    model_version: Mapped[str] = mapped_column(String(60))
    inputs: Mapped[dict] = mapped_column(JSON)
    predicted_gain_pct: Mapped[float] = mapped_column(Float)
    estimated_listing_price: Mapped[float] = mapped_column(Float)
    category: Mapped[str] = mapped_column(String(30))
    low_pct: Mapped[float] = mapped_column(Float)
    high_pct: Mapped[float] = mapped_column(Float)


class TrainingHistory(Base):
    """One row per retraining job started through the API."""

    __tablename__ = "training_history"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    status: Mapped[str] = mapped_column(String(20), default="running")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    model_version: Mapped[str | None] = mapped_column(String(60))
    promoted: Mapped[bool] = mapped_column(Boolean, default=False)
    metrics: Mapped[dict | None] = mapped_column(JSON)
    message: Mapped[str | None] = mapped_column(Text)


class DatasetUpload(Base):
    """Validation result of an uploaded file. The cleaned rows are deleted after a day."""

    __tablename__ = "dataset_uploads"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    file_name: Mapped[str] = mapped_column(String(200))
    file_sha256: Mapped[str] = mapped_column(String(64))
    rows: Mapped[int] = mapped_column(Integer)
    valid_rows: Mapped[int] = mapped_column(Integer)
    is_valid: Mapped[bool] = mapped_column(Boolean)
    imported: Mapped[bool] = mapped_column(Boolean, default=False)
    report: Mapped[dict] = mapped_column(JSON)
    processed_csv: Mapped[str | None] = mapped_column(Text)
