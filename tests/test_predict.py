from __future__ import annotations


def test_predict_success(client, valid_features):
    r = client.post("/predict", json={"features": valid_features})
    assert r.status_code == 200
    b = r.json()
    assert set(b) >= {
        "label",
        "label_code",
        "probability_malignant",
        "model_version",
        "run_id",
        "positive_label",
    }
    assert b["label"] in {"malignant", "benign"}
    assert b["label_code"] in {0, 1}
    assert 0.0 <= b["probability_malignant"] <= 1.0
    assert b["model_version"] == "test-1.0.0"
    assert b["positive_label"] == "malignant"


def test_predict_is_stateless(client, valid_features):
    a = client.post("/predict", json={"features": valid_features}).json()
    b = client.post("/predict", json={"features": valid_features}).json()
    assert a == b  # один запрос не изменяет состояние модели для следующего
