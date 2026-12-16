from typing import Any

import numpy as np


def build_model(config: dict[str, Any]):
    model_cfg = dict(config.get("model", {}))
    model_type = str(model_cfg.get("type", "")).lower()

    if model_type == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        params = {
            "n_estimators": int(model_cfg.get("n_estimators", 300)),
            "max_depth": model_cfg.get("max_depth", None),
            "min_samples_leaf": int(model_cfg.get("min_samples_leaf", 1)),
            "max_features": model_cfg.get("max_features", "sqrt"),
            "n_jobs": int(model_cfg.get("n_jobs", -1)),
            "random_state": int(model_cfg.get("random_state", config.get("seed", 42))),
            "class_weight": model_cfg.get("class_weight", None),
            "verbose": int(model_cfg.get("verbose", 1)),
        }
        return RandomForestClassifier(**params)

    if model_type == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ModuleNotFoundError as exc:
            raise SystemExit(
                "xgboost is not installed. Install with: pip install xgboost"
            ) from exc

        params = {
            "n_estimators": int(model_cfg.get("n_estimators", 500)),
            "max_depth": int(model_cfg.get("max_depth", 6)),
            "learning_rate": float(model_cfg.get("learning_rate", 0.05)),
            "subsample": float(model_cfg.get("subsample", 0.8)),
            "colsample_bytree": float(model_cfg.get("colsample_bytree", 0.8)),
            "objective": str(model_cfg.get("objective", "binary:logistic")),
            "eval_metric": str(model_cfg.get("eval_metric", "logloss")),
            "tree_method": str(model_cfg.get("tree_method", "hist")),
            "random_state": int(model_cfg.get("random_state", config.get("seed", 42))),
            "n_jobs": int(model_cfg.get("n_jobs", -1)),
        }
        return XGBClassifier(**params)

    raise ValueError("model.type must be one of: random_forest, xgboost")


def predict_proba_positive(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype("float32", copy=False)
        return proba.reshape(-1).astype("float32", copy=False)
    pred = model.predict(x)
    return pred.astype("float32", copy=False)
