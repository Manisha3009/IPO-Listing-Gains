"""API behaviour, including invalid input, uploads, limits and access control."""
from __future__ import annotations

import io
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from src.config import SYNTHETIC_DATASET


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "database": True, "model_loaded": True,
                    "model_version": "vtest"}


def test_missing_model_degrades_instead_of_crashing(settings, tmp_path, valid_payload):
    broken = settings.model_copy(update={"artifact_dir": str(tmp_path / "none")})
    with TestClient(create_app(broken, seed_path=SYNTHETIC_DATASET)) as api:
        assert api.get("/health").status_code == 503
        assert api.post("/api/predict", json=valid_payload).status_code == 503
        assert api.get("/api/ipos").status_code == 200


def test_prediction_response(client, valid_payload, admin_headers):
    response = client.post("/api/predict", json=valid_payload)
    assert response.status_code == 200
    body = response.json()
    expected = body["issue_price"] * (1 + body["predicted_gain_pct"] / 100)
    assert body["estimated_listing_price"] == pytest.approx(expected, abs=0.01)
    assert body["model_version"] == "vtest"
    assert body["training_data"] == "synthetic"
    assert body["interval"]["low_pct"] <= body["predicted_gain_pct"] <= body["interval"]["high_pct"]
    assert not any("confidence" in key or "probab" in key for key in body)

    stored = client.get("/api/predictions", headers=admin_headers).json()
    assert stored[0]["id"] == body["prediction_id"]
    assert stored[0]["company_name"] == "Example Industries"


def test_pre_subscription_ignores_gmp_and_says_so(client, valid_payload):
    payload = {**valid_payload, "scenario": "pre_subscription"}
    with_gmp = client.post("/api/predict", json=payload).json()
    without = client.post(
        "/api/predict",
        json={k: v for k, v in payload.items() if k != "gmp" and "subscription" not in k},
    ).json()
    assert with_gmp["predicted_gain_pct"] == without["predicted_gain_pct"]
    assert "gmp" in {item["field"] for item in with_gmp["validation"]["ignored_inputs"]}


@pytest.mark.parametrize(
    "change",
    [
        {"issue_price": 0}, {"issue_price": "abc"}, {"issue_size_cr": -5},
        {"sector": "Space Travel"}, {"company_name": " "}, {"qib_subscription": None},
        {"qib_subscription": 1e9}, {"gmp": -400}, {"market_index_performance": 500},
        {"scenario": "after_listing"}, {"actual_listing_price": 400},
    ],
)
def test_invalid_inputs_are_rejected(client, valid_payload, change):
    assert client.post("/api/predict", json={**valid_payload, **change}).status_code == 422


def test_infinite_numbers_are_rejected(client, valid_payload):
    text = str(valid_payload).replace("'", '"').replace("250", "1e999")
    response = client.post("/api/predict", content=text,
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["field"] == "issue_price"


def test_listing_filters_and_paging(client):
    page = client.get("/api/ipos", params={"page_size": 10, "sort": "gain"}).json()
    gains = [row["actual_listing_gain_pct"] for row in page["items"]]
    assert page["total"] == 240 and gains == sorted(gains, reverse=True)
    one = client.get("/api/ipos", params={"search": "company 007"}).json()
    assert [r["company_name"] for r in one["items"]] == ["Synthetic Company 007"]
    assert client.get("/api/ipos", params={"search": "%"}).json()["total"] == 0
    assert client.get("/api/ipos", params={"search": "' OR 1=1 --"}).json()["total"] == 0
    assert client.get("/api/ipos", params={"page_size": 1000}).status_code == 422
    assert client.get("/api/ipos", params={"sort": "drop table"}).status_code == 422
    assert client.get(f"/api/ipos/{one['items'][0]['id']}").status_code == 200
    assert client.get("/api/ipos/999999").status_code == 404


def test_analytics_agree_with_the_data(client, synthetic):
    overview = client.get("/api/analytics/overview").json()
    gains = synthetic["actual_listing_gain_pct"]
    assert overview["total_ipos"] == len(synthetic)
    assert overview["average_gain"] == pytest.approx(gains.mean(), abs=0.01)
    assert overview["data_label"] == "synthetic"
    assert sum(overview["category_counts"].values()) == len(synthetic)
    assert sum(s["ipos"] for s in client.get("/api/analytics/sectors").json()) == len(synthetic)
    trends = client.get("/api/analytics/trends", params={"first_year": 2025}).json()
    assert {row["year"] for row in trends["yearly"]} == {2025, 2026}
    assert len(client.get("/api/analytics/demand").json()) == len(synthetic)


def test_model_endpoints(client):
    metrics = client.get("/api/model/metrics").json()
    assert metrics["scenario"] == "post_subscription"
    assert metrics["training_curves"][0]["epochs"]
    info = client.get("/api/model/info").json()
    assert info["data_label"] == "synthetic"
    assert set(info["scenarios"]) == {"pre_subscription", "post_subscription"}


def upload(client, content: bytes, name: str, **kwargs):
    return client.post("/api/data/upload", files={"file": (name, content)}, **kwargs)


def test_csv_and_excel_upload(client, synthetic):
    template = client.get("/api/data/template")
    assert template.status_code == 200
    body = upload(client, template.content, "sample.csv").json()
    assert body["report"]["valid_rows"] == len(synthetic)
    assert body["imported_rows"] == 0
    processed = client.get(f"/api/data/uploads/{body['upload_id']}/processed")
    assert len(pd.read_csv(io.BytesIO(processed.content))) == len(synthetic)

    buffer = io.BytesIO()
    synthetic.head(12).to_excel(buffer, index=False)
    assert upload(client, buffer.getvalue(), "s.xlsx").json()["report"]["valid_rows"] == 12


@pytest.mark.parametrize(
    ("name", "content"),
    [("x.exe", b"a,b\n1,2"), ("x.xlsx", b"not a zip"), ("x.xlsx", b"PK broken"), ("x.csv", b""),
     ("x.csv", b"\x00\x01"), ("x.csv", b"a,b\n")],
)
def test_bad_files_are_rejected(client, name, content):
    assert upload(client, content, name).status_code == 400


def test_too_large_upload_is_rejected(client):
    assert upload(client, b"a" * (5 * 1024 * 1024 + 2), "big.csv").status_code == 413


def test_exported_text_cannot_run_as_a_formula(client):
    csv = (b"company,issue_price,issue_size,listing_date\n"
           b'"=HYPERLINK(""http://x"")",100,500,2024-01-01\n')
    body = upload(client, csv, "f.csv").json()
    text = client.get(f"/api/data/uploads/{body['upload_id']}/processed").text
    assert "'=HYPERLINK" in text


def test_import_needs_the_admin_key(client, admin_headers):
    csv = (b"company,issue_price,issue_size,listing_date,listing_price\n"
           b"Fresh Co,100,500,2024-01-01,120\n")
    params = {"import_rows": "true"}
    assert upload(client, csv, "n.csv", params=params).status_code == 401
    assert client.get("/api/ipos", params={"search": "Fresh Co"}).json()["total"] == 0
    body = upload(client, csv, "n.csv", params=params, headers=admin_headers).json()
    assert body["imported_rows"] == 1
    found = client.get("/api/ipos", params={"search": "Fresh Co"}).json()["items"][0]
    assert found["actual_listing_gain_pct"] == 20


def test_protected_endpoints(client, settings):
    for method, path in (("post", "/api/model/retrain"), ("get", "/api/predictions"),
                         ("get", "/api/model/retrain/x")):
        assert getattr(client, method)(path).status_code == 401
        wrong = {"X-API-Key": "wrong"}
        assert getattr(client, method)(path, headers=wrong).status_code == 401
    open_settings = settings.model_copy(update={"admin_api_key": None})
    with TestClient(create_app(open_settings, seed_path=SYNTHETIC_DATASET)) as api:
        assert api.post("/api/model/retrain", headers={"X-API-Key": ""}).status_code == 503


def test_retraining_runs_once_in_the_background(settings, admin_headers, trained_dir, tmp_path):
    import shutil

    folder = tmp_path / "models"
    shutil.copytree(trained_dir, folder)
    own = settings.model_copy(update={"artifact_dir": str(folder)})
    with TestClient(create_app(own, seed_path=SYNTHETIC_DATASET)) as api:
        started = api.post("/api/model/retrain", headers=admin_headers)
        assert started.status_code == 202
        assert api.post("/api/model/retrain", headers=admin_headers).status_code == 409
        job = started.json()
        for _ in range(240):
            job = api.get(f"/api/model/retrain/{job['id']}", headers=admin_headers).json()
            if job["status"] != "running":
                break
            time.sleep(0.5)
        assert job["status"] == "succeeded", job["message"]
        assert api.get("/health").json()["model_version"] == (
            job["model_version"] if job["promoted"] else "vtest"
        )


def test_rate_limit(settings, valid_payload):
    strict = settings.model_copy(update={"predict_limit_per_minute": 2})
    with TestClient(create_app(strict, seed_path=SYNTHETIC_DATASET)) as api:
        codes = [api.post("/api/predict", json=valid_payload).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        assert int(api.post("/api/predict", json=valid_payload).headers["Retry-After"]) > 0


def test_cors_allows_only_known_origins(client):
    good = client.get("/health", headers={"Origin": "https://example.vercel.app"})
    bad = client.get("/health", headers={"Origin": "https://evil.example"})
    assert good.headers["access-control-allow-origin"] == "https://example.vercel.app"
    assert "access-control-allow-origin" not in bad.headers


def test_logs_contain_no_user_input_or_key(client, valid_payload, admin_headers, caplog):
    caplog.set_level("INFO")
    client.post("/api/predict", json={**valid_payload, "company_name": "Secret Venture"})
    client.get("/api/predictions", headers=admin_headers)
    assert "/api/predict" in caplog.text
    assert "Secret Venture" not in caplog.text
    assert admin_headers["X-API-Key"] not in caplog.text


def test_short_admin_key_is_refused():
    from pydantic import ValidationError

    from backend.config import Settings

    with pytest.raises(ValidationError):
        Settings(_env_file=None, admin_api_key="short")


def test_blank_environment_values_fall_back_to_safe_defaults():
    from backend.config import LOCAL_DATABASE, Settings

    blank = Settings(_env_file=None, database_url="", admin_api_key="", cors_origin_regex="")
    assert blank.database_url == LOCAL_DATABASE
    assert blank.admin_api_key is None and blank.cors_origin_regex is None


def test_unusual_values_are_named_in_plain_numbers(client, valid_payload):
    body = client.post("/api/predict", json={**valid_payload, "issue_size_cr": 60_000}).json()
    assert body["validation"]["status"] == "valid_with_warnings"
    assert "60,000" in body["validation"]["warnings"][0]
