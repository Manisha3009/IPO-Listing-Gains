"""Template download, upload with validation, and processed file download."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response

from backend.security import rate_limit, require_admin
from backend.services.dataset_service import UploadError, process_upload, processed_csv
from src.config import SYNTHETIC_DATASET

router = APIRouter(prefix="/api/data", tags=["Data"])


def _csv(content: str, name: str) -> Response:
    headers = {"Content-Disposition": f'attachment; filename="{name}"'}
    return Response(content, media_type="text/csv; charset=utf-8", headers=headers)


@router.get("/template")
def template() -> Response:
    """The synthetic sample file, which shows every supported column."""
    return _csv(SYNTHETIC_DATASET.read_text(encoding="utf-8"), "ipo_sample_synthetic.csv")


@router.post("/upload", dependencies=[Depends(rate_limit("upload_limit_per_minute", "upload"))])
def upload(
    request: Request,
    file: UploadFile = File(...),
    import_rows: bool = Query(False, description="Add valid rows to the database (admin key)"),
) -> dict:
    """Validate a CSV or Excel file. Importing rows also needs the admin key."""
    settings = request.app.state.settings
    if import_rows:
        require_admin(request)
    limit = int(settings.max_upload_mb * 1024 * 1024)
    content = file.file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, f"The file is larger than {settings.max_upload_mb:g} MB.")
    try:
        return process_upload(
            request.app.state.database, file.filename, content,
            settings.max_upload_rows, import_rows,
        )
    except UploadError as error:
        raise HTTPException(400, str(error)) from error


@router.get("/uploads/{upload_id}/processed")
def download_processed(upload_id: str, request: Request) -> Response:
    """Cleaned version of an uploaded file. It is available for 24 hours."""
    result = processed_csv(request.app.state.database, upload_id)
    if result is None:
        raise HTTPException(404, "This file does not exist or has expired.")
    name = result[0].rsplit(".", 1)[0]
    return _csv(result[1], f"{name}_processed.csv")
