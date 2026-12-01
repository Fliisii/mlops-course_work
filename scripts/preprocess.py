#!/usr/bin/env python
"""DVC-стейдж: собрать версию данных (v1/v2) из сырого датасета.

Единое правило разбиения берётся из configs/train.yaml (секция split).
v1 — полный train; v2 — train сбалансирован undersampling'ом. val/test не меняются.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline.config import get_env, load_train_config
from pipeline.data import (
    apply_version,
    ensure_raw,
    load_dataframe,
    save_processed,
    stratified_split,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Собрать версию данных (DVC).")
    parser.add_argument("--version", required=True, choices=["v1", "v2"])
    args = parser.parse_args()

    env = get_env()
    cfg = load_train_config()

    raw = ensure_raw(env.abs(env.data_dir) / "raw" / "wdbc.data")
    X, y = load_dataframe(raw)
    split = stratified_split(
        X,
        y,
        test_size=cfg.split.test_size,
        val_size=cfg.split.val_size,
        random_state=cfg.split.random_state,
        stratify=cfg.split.stratify,
    )
    split = apply_version(split, args.version, cfg.split.random_state)

    out_dir = env.abs(env.data_dir) / "processed" / args.version
    save_processed(split, out_dir)

    for part, (Xp, yp) in split.items():
        pos = int(yp.sum())
        print(
            f"[preprocess {args.version}] {part}: n={len(Xp)} malignant={pos} ({pos / len(yp):.2%})"
        )


if __name__ == "__main__":
    main()
