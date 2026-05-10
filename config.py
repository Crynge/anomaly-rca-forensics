"""
Configuration loader for Anomaly RCA Forensics System.

Type-safe configuration management using Pydantic Settings.
Supports environment variables, .env files, and YAML overrides.
"""

from __future__ import annotations
import os
from typing import Any, Optional
from pathlib import Path
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ClickHouseSettings(BaseSettings):
    """ClickHouse database configuration."""
    
    host: str = Field(default="localhost", description="ClickHouse host")
    port: int = Field(default=9000, description="ClickHouse native port")
    user: str = Field(default="default", description="ClickHouse username")
    password: str = Field(default="", description="ClickHouse password")
    database: str = Field(default="anomaly_metrics", description="Database name")
    
    model_config = SettingsConfigDict(
        env_prefix="CLICKHOUSE_",
        case_sensitive=True,
        extra="ignore"
    )
    
    @property
    def dsn(self) -> str:
        """Return ClickHouse DSN string."""
        return f"clickhouse://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"


class RedisSettings(BaseSettings):
    """Redis cache configuration."""
    
    host: str = Field(default="localhost", description="Redis host")
    port: int = Field(default=6379, description="Redis port")
    password: Optional[str] = Field(default=None, description="Redis password")
    db: int = Field(default=0, description="Redis database number")
    
    model_config = SettingsConfigDict(
        env_prefix="REDIS_",
        case_sensitive=True,
        extra="ignore"
    )
    
    @property
    def url(self) -> str:
        """Return Redis URL string."""
        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"


class Neo4jSettings(BaseSettings):
    """Neo4j graph database configuration."""
    
    uri: str = Field(default="bolt://localhost:7687", description="Neo4j Bolt URI")
    user: str = Field(default="neo4j", description="Neo4j username")
    password: str = Field(default="", description="Neo4j password")
    
    model_config = SettingsConfigDict(
        env_prefix="NEO4J_",
        case_sensitive=True,
        extra="ignore"
    )


class DetectionSettings(BaseSettings):
    """Anomaly detection configuration."""
    
    window_minutes: int = Field(default=15, description="Detection window in minutes")
    sensitivity: float = Field(default=0.95, ge=0.0, le=1.0, description="Confidence threshold")
    min_magnitude: float = Field(default=0.1, gt=0.0, description="Minimum relative change")
    enable_seasonal_ad: bool = Field(default=True, description="Enable STL-based detector")
    enable_lstm_vae: bool = Field(default=True, description="Enable LSTM-VAE multivariate detector")
    enable_isolation_forest: bool = Field(default=True, description="Enable Isolation Forest")
    enable_bayesian_changepoint: bool = Field(default=True, description="Enable Bayesian CPD")
    
    model_config = SettingsConfigDict(
        case_sensitive=True,
        extra="ignore"
    )
    
    @field_validator("sensitivity", "min_magnitude")
    @classmethod
    def validate_ranges(cls, v: float, info: Any) -> float:
        if info.field_name == "sensitivity" and not (0.0 <= v <= 1.0):
            raise ValueError("Sensitivity must be between 0 and 1")
        if info.field_name == "min_magnitude" and v <= 0:
            raise ValueError("Min magnitude must be positive")
        return v
    
    @property
    def enabled_detectors(self) -> list[str]:
        """Return list of enabled detector names."""
        detectors = []
        if self.enable_seasonal_ad:
            detectors.append("seasonal_ad")
        if self.enable_lstm_vae:
            detectors.append("lstm_vae")
        if self.enable_isolation_forest:
            detectors.append("isolation_forest")
        if self.enable_bayesian_changepoint:
            detectors.append("bayesian_changepoint")
        return detectors


class CausalGraphSettings(BaseSettings):
    """Causal graph configuration."""
    
    store: str = Field(default="neo4j", description="Graph storage backend (neo4j or memory)")
    max_depth: int = Field(default=5, ge=1, description="Maximum traversal depth")
    ecas_threshold: float = Field(default=0.7, ge=0.0, le=1.0, description="ECAS confidence threshold")
    enable_ges: bool = Field(default=True, description="Enable GES structure learning")
    ges_max_iterations: int = Field(default=100, ge=1, description="GES maximum iterations")
    
    model_config = SettingsConfigDict(
        case_sensitive=True,
        extra="ignore"
    )
    
    @field_validator("store")
    @classmethod
    def validate_store(cls, v: str) -> str:
        if v not in ("neo4j", "memory"):
            raise ValueError("Store must be 'neo4j' or 'memory'")
        return v


class CounterfactualSettings(BaseSettings):
    """Counterfactual explanation configuration."""
    
    kernel: str = Field(default="rbf_linear", description="GP kernel type")
    num_samples: int = Field(default=100, ge=10, description="Number of GP samples")
    confidence_interval: float = Field(default=0.95, ge=0.0, le=1.0, description="CI width")
    
    model_config = SettingsConfigDict(
        case_sensitive=True,
        extra="ignore"
    )


class AlertSettings(BaseSettings):
    """Alerting configuration."""
    
    slack_webhook: Optional[str] = Field(default=None, description="Slack webhook URL")
    pagerduty_key: Optional[str] = Field(default=None, description="PagerDuty routing key")
    teams_webhook: Optional[str] = Field(default=None, description="Teams webhook URL")
    dedup_window_minutes: int = Field(default=60, ge=1, description="Deduplication window")
    batch_size: int = Field(default=10, ge=1, description="Alert batch size")
    
    model_config = SettingsConfigDict(
        case_sensitive=True,
        extra="ignore"
    )
    
    @property
    def enabled_channels(self) -> list[str]:
        """Return list of enabled alert channels."""
        channels = []
        if self.slack_webhook:
            channels.append("slack")
        if self.pagerduty_key:
            channels.append("pagerduty")
        if self.teams_webhook:
            channels.append("teams")
        return channels


class APISettings(BaseSettings):
    """API server configuration."""
    
    host: str = Field(default="0.0.0.0", description="API host")
    port: int = Field(default=8000, ge=1, le=65535, description="API port")
    workers: int = Field(default=4, ge=1, description="Number of worker processes")
    reload: bool = Field(default=False, description="Enable auto-reload")
    
    model_config = SettingsConfigDict(
        env_prefix="API_",
        case_sensitive=True,
        extra="ignore"
    )


class LoggingSettings(BaseSettings):
    """Logging configuration."""
    
    level: str = Field(default="INFO", description="Log level")
    file: str = Field(default="logs/anomaly_rca.log", description="Log file path")
    enable_prometheus: bool = Field(default=True, description="Enable Prometheus metrics")
    prometheus_port: int = Field(default=9090, ge=1, le=65535, description="Prometheus port")
    otel_endpoint: Optional[str] = Field(default=None, description="OTLP exporter endpoint")
    
    model_config = SettingsConfigDict(
        case_sensitive=True,
        extra="ignore"
    )
    
    @field_validator("level")
    @classmethod
    def validate_level(cls, v: str) -> str:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() not in valid_levels:
            raise ValueError(f"Invalid log level. Must be one of {valid_levels}")
        return v.upper()


class FeatureFlags(BaseSettings):
    """Feature flags configuration."""
    
    enable_counterfactual: bool = Field(default=True, description="Enable counterfactual explanations")
    enable_automated_reporting: bool = Field(default=True, description="Enable automated reports")
    enable_graphql_api: bool = Field(default=True, description="Enable GraphQL API")
    enable_dashboard_ui: bool = Field(default=False, description="Enable dashboard UI")
    
    model_config = SettingsConfigDict(
        case_sensitive=True,
        extra="ignore"
    )


class Settings(BaseSettings):
    """Main application settings aggregator."""
    
    clickhouse: ClickHouseSettings = Field(default_factory=ClickHouseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    neo4j: Neo4jSettings = Field(default_factory=Neo4jSettings)
    detection: DetectionSettings = Field(default_factory=DetectionSettings)
    causal_graph: CausalGraphSettings = Field(default_factory=CausalGraphSettings)
    counterfactual: CounterfactualSettings = Field(default_factory=CounterfactualSettings)
    alert: AlertSettings = Field(default_factory=AlertSettings)
    api: APISettings = Field(default_factory=APISettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    features: FeatureFlags = Field(default_factory=FeatureFlags)
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )
    
    @model_validator(mode="after")
    def validate_all(self) -> Settings:
        """Validate all settings after initialization."""
        # Add any cross-setting validation here
        if self.features.enable_counterfactual and not self.detection.enable_isolation_forest:
            # Counterfactuals work better with multiple detectors
            pass  # Warning could be logged here
        return self
    
    def to_dict(self) -> dict[str, Any]:
        """Convert settings to dictionary."""
        return {
            "clickhouse": self.clickhouse.model_dump(),
            "redis": self.redis.model_dump(),
            "neo4j": self.neo4j.model_dump(),
            "detection": self.detection.model_dump(),
            "causal_graph": self.causal_graph.model_dump(),
            "counterfactual": self.counterfactual.model_dump(),
            "alert": self.alert.model_dump(),
            "api": self.api.model_dump(),
            "logging": self.logging.model_dump(),
            "features": self.features.model_dump(),
        }


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get global settings instance."""
    return settings


def reload_settings() -> Settings:
    """Reload settings from environment."""
    global settings
    settings = Settings()
    return settings
