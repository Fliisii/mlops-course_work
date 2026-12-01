#!/usr/bin/env python
"""Учёт экспериментов (MLflow): 3 сравнимых эксперимента + выбор лучшей модели.

Методика единая: один сплит (из DVC-версии данных), один препроцессинг-конвейер,
один набор метрик. Выбор — по validation-метрике. test-выборка используется
однократно и только для финальной оценки выбранной модели.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlflow  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from pipeline.config import get_env, load_train_config  # noqa: E402
from pipeline.data import ensure_raw, load_processed, sha256_file  # noqa: E402
from pipeline.model import build_pipeline, save_pipeline  # noqa: E402


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def evaluate(pipe, X, y) -> dict:
    proba = pipe.predict_proba(X)[:, 1]
    pred = pipe.predict(X)
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def run_one(name, kind, params, cfg, data, tracking_meta):
    Xtr, ytr = data["train"]
    Xval, yval = data["val"]
    with mlflow.start_run(run_name=name) as run:
        pipe = build_pipeline(kind, params, select_k=cfg.select_k)
        pipe.fit(Xtr, ytr)
        metrics = evaluate(pipe, Xval, yval)
        mlflow.set_tags(
            {
                "experiment_role": "primary",
                "data_version": cfg.preprocess_version,
                "git_commit": tracking_meta["git_commit"],
                **tracking_meta["data_hashes"],
            }
        )
        mlflow.log_params(
            {
                "model": kind,
                "select_k": cfg.select_k,
                "data_version": cfg.preprocess_version,
                "split.random_state": cfg.split.random_state,
                "split.test_size": cfg.split.test_size,
                "split.val_size": cfg.split.val_size,
                "split.stratify": cfg.split.stratify,
                **{f"param.{k}": v for k, v in params.items()},
            }
        )
        mlflow.log_metrics({f"val_{m}": v for m, v in metrics.items()})
        mlflow.sklearn.log_model(pipe, artifact_path="model", input_example=Xtr.iloc[:3])
        print(
            f"  [{name}] val: roc_auc={metrics['roc_auc']:.4f} "
            f"bal_acc={metrics['balanced_accuracy']:.4f} "
            f"(run_id={run.info.run_id})"
        )
        return run.info.run_id, metrics


def main() -> None:
    env = get_env()
    cfg = load_train_config()

    processed_root = env.abs(env.data_dir) / "processed"
    data = {
        p: load_processed(p, cfg.preprocess_version, processed_root)
        for p in ("train", "val", "test")
    }

    ensure_raw(env.abs(env.data_dir) / "raw" / "wdbc.data")
    raw_sha = sha256_file(env.abs(env.data_dir) / "raw" / "wdbc.data")
    train_sha = sha256_file(processed_root / cfg.preprocess_version / "train.csv")

    tracking_meta = {
        "git_commit": git_commit(),
        "data_hashes": {
            "raw_sha256_12": raw_sha[:12],
            "train_sha256_12": train_sha[:12],
        },
    }

    mlflow.set_tracking_uri(env.mlflow_tracking_uri)
    mlflow.set_experiment(env.mlflow_experiment_name)

    print(
        f"[train] эксперимент='{env.mlflow_experiment_name}' "
        f"uri='{env.mlflow_tracking_uri}' commit={tracking_meta['git_commit'][:12]}"
    )
    print(
        f"[train] версия данных={cfg.preprocess_version} "
        f"(train n={len(data['train'][0])}) select_k={cfg.select_k}"
    )

    results = []
    for spec in cfg.experiments:
        print(f"[train] запуск эксперимента: {spec.name}")
        run_id, metrics = run_one(spec.name, spec.model, spec.params, cfg, data, tracking_meta)
        results.append({"name": spec.name, "kind": spec.model, "run_id": run_id, "val": metrics})

    best = max(results, key=lambda r: r["val"][cfg.selection_metric])
    print(f"[train] выбор по {cfg.selection_metric}: ЛУЧШАЯ = {best['name']}")

    # Финальная оценка по test — однократно, только выбранной модели.
    Xte, yte = data["test"]
    best_pipe = mlflow.sklearn.load_model(f"runs:/{best['run_id']}/model")
    test_metrics = evaluate(best_pipe, Xte, yte)
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics({f"test_{m}": v for m, v in test_metrics.items()})
        mlflow.set_tag("selected", "true")
    print(
        f"[train] TEST выбранной модели: roc_auc={test_metrics['roc_auc']:.4f} "
        f"bal_acc={test_metrics['balanced_accuracy']:.4f}"
    )

    # Ablation: эффект версии данных (logreg на v1 vs v2), сравнимые метрики.
    if cfg.preprocess_version == "v2":
        data_v1 = {p: load_processed(p, "v1", processed_root) for p in ("train", "val")}
        with mlflow.start_run(run_name="logistic_regression__ON_v1_ABLATION"):
            Xtr, ytr = data_v1["train"]
            Xval, yval = data_v1["val"]
            pipe = build_pipeline("logreg", _logreg_params(cfg), select_k=cfg.select_k)
            pipe.fit(Xtr, ytr)
            m = evaluate(pipe, Xval, yval)
            mlflow.log_params({"model": "logreg", "data_version": "v1", "role": "ablation"})
            mlflow.log_metrics({f"val_{k}": v for k, v in m.items()})
            print(
                f"[train] ablation v1 logreg: roc_auc={m['roc_auc']:.4f} "
                f"(vs v2 {best['val']['roc_auc'] if best['kind'] == 'logreg' else 'n/a'})"
            )

    # Сохранение артефакта итоговой модели + метаданных.
    model_dir = env.abs(env.model_dir)
    model_path = save_pipeline(best_pipe, model_dir / "model.joblib")
    metadata = {
        "model_version": env.model_version,
        "best_experiment": best["name"],
        "model_kind": best["kind"],
        "mlflow_run_id": best["run_id"],
        "mlflow_experiment": env.mlflow_experiment_name,
        "selection_metric": cfg.selection_metric,
        "data_version": cfg.preprocess_version,
        "git_commit": tracking_meta["git_commit"],
        "val_metrics": best["val"],
        "test_metrics": test_metrics,
        "experiments": [
            {"name": r["name"], "kind": r["kind"], "run_id": r["run_id"], "val": r["val"]}
            for r in results
        ],
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _patch_inference_config(best["run_id"], env.model_version)

    print(f"[train] артефакт: {model_path}")
    print(f"[train] configs/inference.yaml обновлён run_id={best['run_id']}")


def _logreg_params(cfg):
    for spec in cfg.experiments:
        if spec.model == "logreg":
            return spec.params
    return {"max_iter": 2000, "class_weight": "balanced"}


def _patch_inference_config(run_id: str, version: str) -> None:
    import yaml

    path = Path(__file__).resolve().parents[1] / "configs" / "inference.yaml"
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    data["model"]["run_id"] = run_id
    data["model"]["version"] = version
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Секция INFERENCE (run_id/version проставлены scripts/train.py).\n")
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)


if __name__ == "__main__":
    main()
