"""Historical IPO records and aggregations."""
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import extract, func, select

from backend.schemas.ipo_schema import IpoOut, IpoPage, Sector
from backend.security import rate_limit
from backend.services import analytics_service
from database.models import Ipo

router = APIRouter(
    prefix="/api",
    tags=["Analytics"],
    dependencies=[Depends(rate_limit("read_limit_per_minute", "read"))],
)
Year = Annotated[int | None, Query(ge=2000, le=2100)]
SORT_COLUMNS = {
    "listing_date": Ipo.listing_date,
    "gain": Ipo.actual_listing_gain_pct,
    "issue_size": Ipo.issue_size_cr,
    "subscription": Ipo.total_subscription,
    "company": Ipo.company_name,
}


@router.get("/ipos", response_model=IpoPage)
def list_ipos(
    request: Request,
    search: str | None = Query(None, max_length=80),
    sector: Sector | None = None,
    year: Year = None,
    ids: list[int] | None = Query(None, max_length=10),
    sort: Literal["listing_date", "gain", "issue_size", "subscription", "company"] = "listing_date",
    order: Literal["asc", "desc"] = "desc",
    page: int = Query(1, ge=1, le=10_000),
    page_size: int = Query(25, ge=1, le=100),
) -> IpoPage:
    """Search, filter, sort and page through historical IPOs."""
    query = select(Ipo)
    if search and search.strip():
        # autoescape treats % and _ typed by the user as ordinary characters
        query = query.where(Ipo.company_name.icontains(search.strip(), autoescape=True))
    if sector:
        query = query.where(Ipo.sector == sector.value)
    if year:
        query = query.where(extract("year", Ipo.listing_date) == year)
    if ids:
        query = query.where(Ipo.id.in_(ids))
    column = SORT_COLUMNS[sort]
    ordering = (column.asc() if order == "asc" else column.desc()).nulls_last()
    with request.app.state.database.session() as session:
        total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
        rows = session.scalars(
            query.order_by(ordering, Ipo.id).offset((page - 1) * page_size).limit(page_size)
        ).all()
        items = [IpoOut.model_validate(row) for row in rows]
    return IpoPage(items=items, total=total, page=page, page_size=page_size)


@router.get("/ipos/{ipo_id}", response_model=IpoOut)
def get_ipo(ipo_id: int, request: Request) -> IpoOut:
    with request.app.state.database.session() as session:
        row = session.get(Ipo, ipo_id)
        if row is None:
            raise HTTPException(404, "IPO not found.")
        return IpoOut.model_validate(row)


@router.get("/analytics/overview")
def overview(request: Request) -> dict:
    """Headline numbers, recent listings and the main model scores."""
    result = analytics_service.overview(request.app.state.database)
    registry = request.app.state.registry
    if registry.is_loaded:
        result["model"] = {
            "version": registry.version,
            "data_label": registry.manifest["data_label"],
            "summary": registry.manifest["summary"],
        }
    return result


@router.get("/analytics/sectors")
def sectors(
    request: Request, first_year: Year = None, last_year: Year = None
) -> list[dict]:
    return analytics_service.sectors(request.app.state.database, first_year, last_year)


@router.get("/analytics/trends")
def trends(
    request: Request, first_year: Year = None, last_year: Year = None
) -> dict:
    """Yearly, monthly and issue-size summaries."""
    return analytics_service.trends(request.app.state.database, first_year, last_year)


@router.get("/analytics/demand")
def demand(
    request: Request, first_year: Year = None, last_year: Year = None
) -> list[dict]:
    """One point per IPO for the subscription and GMP charts."""
    return analytics_service.demand(request.app.state.database, first_year, last_year)
