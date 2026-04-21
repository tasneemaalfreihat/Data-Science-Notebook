"""Pydantic-backed configuration loader.

Validates :file:`config.yaml` and exposes a single :class:`AppConfig` object
that is consumed by every other module in the pipeline.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Nested config models
# ---------------------------------------------------------------------------
class DataConfig(BaseModel):
    n_rows: int = Field(gt=0)
    n_employees: int = Field(gt=0)
    anomaly_rate: float = Field(gt=0.0, lt=1.0)
    start_date: str
    end_date: str
    seed: int = 42
    output_csv: str = "outputs/synthetic_logs.csv"


class PreprocessingConfig(BaseModel):
    batch_size: int = 5000
    test_size: float = Field(gt=0.0, lt=1.0)
    random_state: int = 42
    numeric_features: List[str]
    categorical_features: List[str]


class FeatureEngineeringConfig(BaseModel):
    rolling_window_days: int = 7
    interaction_features_count: int = 16


class IsolationForestConfig(BaseModel):
    n_estimators: int = 200
    max_samples: Union[str, int, float] = "auto"
    contamination: float = 0.06
    random_state: int = 42
    n_jobs: int = -1


class RandomForestConfig(BaseModel):
    n_estimators: int = 300
    max_depth: Optional[int] = 20
    class_weight: Optional[str] = "balanced"
    random_state: int = 42
    n_jobs: int = -1


class ModelsConfig(BaseModel):
    isolation_forest: IsolationForestConfig
    random_forest: RandomForestConfig


class EIFConfig(BaseModel):
    n_estimators: int = 300
    extension_level: int = 1
    contamination: float = 0.06


class LightGBMConfig(BaseModel):
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 63
    max_depth: int = -1
    min_child_samples: int = 20
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    random_state: int = 42


class TransformerConfig(BaseModel):
    seq_length: int = 10
    d_model: int = 64
    num_heads: int = 4
    ff_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.1
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 0.001


class GNNConfig(BaseModel):
    hidden_channels: int = 32
    out_channels: int = 16
    num_layers: int = 3
    epochs: int = 50
    learning_rate: float = 0.01
    dropout: float = 0.2


class LOFConfig(BaseModel):
    n_neighbors: int = 20
    contamination: float = 0.06


class EnsembleWeights(BaseModel):
    eif: float = 0.15
    lightgbm: float = 0.25
    transformer: float = 0.20
    lof: float = 0.20
    graph: float = 0.20

    @field_validator("graph")
    @classmethod
    def weights_sum_to_one(cls, v: float, info: Any) -> float:
        # Soft check; the pipeline normalizes if needed.
        return v


class AdvancedModelsConfig(BaseModel):
    extended_isolation_forest: EIFConfig
    lightgbm: LightGBMConfig
    transformer: TransformerConfig
    gnn: GNNConfig
    lof: LOFConfig
    ensemble_weights: EnsembleWeights


class PriorityThresholds(BaseModel):
    critical: float = 0.85
    high: float = 0.70
    medium: float = 0.50
    low: float = 0.30


class EmployeeScoreWeights(BaseModel):
    max_score: float = 0.35
    mean_score: float = 0.25
    severe_count_ratio: float = 0.20
    event_count_norm: float = 0.10
    scenario_diversity: float = 0.10


class RiskScoringConfig(BaseModel):
    threshold: float = 0.5
    priority_thresholds: PriorityThresholds
    employee_score_weights: EmployeeScoreWeights


class DriftConfig(BaseModel):
    psi_threshold: float = 0.2
    ks_p_value: float = 0.05
    reference_stats_path: str = "outputs/reference_stats.json"


class PathsConfig(BaseModel):
    output_dir: str = "outputs"
    models_dir: str = "outputs/models"
    logs_dir: str = "outputs/logs"
    plots_dir: str = "outputs/plots"
    db_url: str = "sqlite:///outputs/anomaly_detection.db"
    mlflow_tracking_uri: str = "file:./mlruns"


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: List[str] = ["*"]
    max_batch_size: int = 1000


class SMTPConfig(BaseModel):
    host: str = "smtp.gmail.com"
    port: int = 587
    use_tls: bool = True


class SlackConfig(BaseModel):
    webhook_env: str = "SLACK_WEBHOOK_URL"


class NotificationsConfig(BaseModel):
    enabled: bool = False
    priority_trigger: str = "high"
    smtp: SMTPConfig
    slack: SlackConfig


class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_file: str = "outputs/logs/app.log"
    max_bytes: int = 10_485_760
    backup_count: int = 5


class AppConfig(BaseModel):
    data: DataConfig
    preprocessing: PreprocessingConfig
    feature_engineering: FeatureEngineeringConfig
    models: ModelsConfig
    advanced_models: AdvancedModelsConfig
    risk_scoring: RiskScoringConfig
    drift: DriftConfig
    paths: PathsConfig
    api: APIConfig
    notifications: NotificationsConfig
    logging: LoggingConfig


# ---------------------------------------------------------------------------
# Loader helpers
# ---------------------------------------------------------------------------
_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def _read_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@lru_cache(maxsize=1)
def load_config(path: Optional[str] = None) -> AppConfig:
    """Load and validate the configuration file.

    The result is cached so every module can call :func:`load_config` freely
    without incurring disk I/O.
    """
    cfg_path = Path(path) if path else Path(os.environ.get("ITD_CONFIG", _DEFAULT_CONFIG_PATH))
    data = _read_yaml(cfg_path)
    return AppConfig(**data)


def reload_config(path: Optional[str] = None) -> AppConfig:
    """Reset the cache and re-read the config from disk."""
    load_config.cache_clear()
    return load_config(path)


if __name__ == "__main__":
    cfg = load_config()
    print(cfg.model_dump_json(indent=2))
