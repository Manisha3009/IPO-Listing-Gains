"""Safe handling of uploaded files."""
from __future__ import annotations

import hashlib
import io
import re
import zipfile
from datetime import timedelta
from pathlib import PurePath

import pandas as pd
from sqlalchemy import delete, update

from database.connection import Database
from database.models import DatasetUpload, utc_now
from database.seed import insert_ipos
from src.data.ingestion import read_table
from src.data.validation import CANONICAL_COLUMNS, DATE_COLUMNS, TEXT_COLUMNS, clean_dataset

ALLOWED = (".csv", ".xlsx")
MAX_UNPACKED_BYTES = 60 * 1024 * 1024
RETENTION = timedelta(hours=24)
PREVIEW_ROWS = 20


class UploadError(ValueError):
    """The file cannot be accepted. The message is safe to show to the user."""


def safe_file_name(name: str | None) -> str:
    base = PurePath((name or "upload").replace("\\", "/")).name
    return re.sub(r"[^A-Za-z0-9._ -]", "_", base)[:120] or "upload"


def check_file(name: str, content: bytes) -> None:
    """Check extension and real content, because an extension alone proves nothing."""
    if not name.lower().endswith(ALLOWED):
        raise UploadError("Only .csv and .xlsx files are accepted.")
    if not content:
        raise UploadError("The file is empty.")
    if name.lower().endswith(".xlsx"):
        if not content.startswith(b"PK"):
            raise UploadError("This is not a real Excel file.")
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                if sum(item.file_size for item in archive.infolist()) > MAX_UNPACKED_BYTES:
                    raise UploadError("The Excel file is too large once unpacked.")
        except zipfile.BadZipFile as error:
            raise UploadError("The Excel file is damaged.") from error
    elif b"\x00" in content:
        raise UploadError("This does not look like a text CSV file.")


def _escape_formulas(frame: pd.DataFrame) -> pd.DataFrame:
    """Stop spreadsheet programs from running text such as =CMD() in exported files."""
    out = frame.copy()
    for column in TEXT_COLUMNS:
        out[column] = out[column].map(
            lambda v: f"'{v}" if isinstance(v, str) and v[:1] in "=+-@\t\r" else v
        )
    return out


def process_upload(
    database: Database, name: str | None, content: bytes, max_rows: int, import_rows: bool
) -> dict:
    file_name = safe_file_name(name)
    check_file(file_name, content)
    try:
        raw = read_table(content, file_name)
    except UploadError:
        raise
    except Exception as error:
        raise UploadError("The file could not be read as a table.") from error
    if len(raw) == 0:
        raise UploadError("The file has no data rows.")
    if len(raw) > max_rows:
        raise UploadError(f"The file has {len(raw):,} rows. The limit is {max_rows:,}.")

    cleaned, report = clean_dataset(raw)
    supplied = set(cleaned.columns[cleaned.notna().any()]) if len(cleaned) else set()
    exported = _escape_formulas(cleaned).to_csv(index=False, date_format="%Y-%m-%d")
    imported = 0
    if import_rows and report.is_valid:
        labelled = cleaned.assign(
            data_source=cleaned["data_source"].fillna(f"upload:{file_name}"[:60])
        )
        with_outcome = labelled.dropna(subset=["actual_listing_gain_pct"])
        imported = insert_ipos(database, with_outcome) if len(with_outcome) else 0

    with database.session() as session:
        expired = utc_now() - RETENTION
        session.execute(
            update(DatasetUpload).where(DatasetUpload.created_at < expired)
            .values(processed_csv=None)
        )
        record = DatasetUpload(
            file_name=file_name,
            file_sha256=hashlib.sha256(content).hexdigest(),
            rows=report.rows,
            valid_rows=report.valid_rows,
            is_valid=report.is_valid,
            imported=imported > 0,
            report=report.to_dict(),
            processed_csv=exported if report.is_valid else None,
        )
        session.add(record)
        session.flush()
        upload_id = record.id

    preview = cleaned.head(PREVIEW_ROWS).copy()
    for column in DATE_COLUMNS:
        preview[column] = preview[column].dt.strftime("%Y-%m-%d")
    preview = preview.astype(object).where(preview.notna(), None)
    return {
        "upload_id": upload_id,
        "file_name": file_name,
        "report": report.to_dict(),
        "columns": [c for c in CANONICAL_COLUMNS if c in supplied and c != "is_synthetic"],
        "preview": preview.to_dict("records"),
        "imported_rows": imported,
        "download_available": report.is_valid,
    }


def processed_csv(database: Database, upload_id: str) -> tuple[str, str] | None:
    with database.session() as session:
        record = session.get(DatasetUpload, upload_id)
        if record is None or record.processed_csv is None:
            return None
        return record.file_name, record.processed_csv


def delete_uploads(database: Database) -> None:
    with database.session() as session:
        session.execute(delete(DatasetUpload))
