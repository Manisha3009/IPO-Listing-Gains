"""The dashboard's built-in API must use the active model."""
from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.export_vercel import OUTPUT, info_payload, model_payload, rules_payload
from src.config import ROOT, SCENARIOS
from src.inference.predict import ModelRegistry, prepare_input


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    loaded = ModelRegistry()
    loaded.load()
    return loaded


def read(name: str):
    return json.loads((OUTPUT / name).read_text(encoding="utf-8"))


def test_exported_files_belong_to_the_active_model(registry):
    """If this fails, run: python scripts/export_vercel.py"""
    assert read("model.json") == json.loads(json.dumps(model_payload(registry)))
    assert read("info.json") == json.loads(json.dumps(info_payload(registry)))
    assert read("rules.json") == json.loads(json.dumps(rules_payload()))
    metrics = read("metrics.json")
    for scenario in SCENARIOS:
        assert metrics[scenario]["test"] == registry.metrics(scenario)["test"]


def test_parity_cases_are_current(registry):
    path = ROOT / "frontend" / "tests" / "parity.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    assert len(cases) >= 100
    for case in cases[:30]:
        row = prepare_input({"company_name": "Case", **case["inputs"]}, case["scenario"],
                            case["qib_excludes_anchor"])
        result = registry.get(case["scenario"]).predict_frame(row).iloc[0]
        expected = case["expected"]["predicted_gain_pct"]
        assert np.isclose(result["predicted_gain_pct"], expected, rtol=1e-4, atol=1e-3)
