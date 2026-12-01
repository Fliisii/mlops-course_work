from __future__ import annotations


def test_predict_wrong_number_of_features(client):
    r = client.post("/predict", json={"features": [1.0, 2.0, 3.0]})
    assert r.status_code == 422  # понятный клиентский код, без 500


def test_predict_non_numeric(client):
    r = client.post("/predict", json={"features": ["abc"] * 30})
    assert r.status_code == 422


def test_predict_missing_field(client):
    r = client.post("/predict", json={})
    assert r.status_code == 422


def test_health_when_model_missing(trained_config, tmp_path):
    from fastapi.testclient import TestClient

    from pipeline.api import create_app

    missing = tmp_path / "no.yaml"
    missing.write_text(
        "model:\n  run_id: r\n  path: /does/not/exist.joblib\n  version: v\n",
        encoding="utf-8",
    )
    with TestClient(create_app(missing)) as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is False
        p = c.post("/predict", json={"features": [0.0] * 30})
        assert p.status_code == 503
