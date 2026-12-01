from __future__ import annotations

import pytest
from pydantic import ValidationError

from pipeline.schemas import N_FEATURES, PredictRequest, PredictResponse


def test_request_requires_exact_length():
    with pytest.raises(ValidationError):
        PredictRequest(features=[1.0] * 10)
    PredictRequest(features=[1.0] * N_FEATURES)  # не падает


def test_response_validates():
    r = PredictResponse(
        label="malignant",
        label_code=1,
        probability_malignant=0.9,
        model_version="1.0.0",
        run_id="abc",
        positive_label="malignant",
    )
    assert r.label_code == 1
    with pytest.raises(ValidationError):
        PredictResponse(
            label="unknown",
            label_code=1,
            probability_malignant=0.9,
            model_version="1",
            run_id="abc",
            positive_label="malignant",
        )


def test_probability_range():
    with pytest.raises(ValidationError):
        PredictResponse(
            label="malignant",
            label_code=1,
            probability_malignant=1.5,
            model_version="1",
            run_id="abc",
            positive_label="malignant",
        )
