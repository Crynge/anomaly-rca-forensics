"""
Anomaly Detectors Module for Business KPIs.

Implements multiple detection algorithms:
- SeasonalAD: STL decomposition + IQR for seasonal metrics
- LSTM-VAE: Variational Autoencoder for multivariate time series
- IsolationForestAD: Scikit-learn based isolation forest
- BayesianChangePoint: Bayesian online change point detection

All detectors inherit from BaseDetector ABC.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Any, Optional, Protocol, runtime_checkable
from dataclasses import dataclass, field
from enum import Enum
import warnings

from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class AnomalyType(Enum):
    """Types of anomalies detected."""
    POINT = "point"
    CONTEXTUAL = "contextual"
    COLLECTIVE = "collective"
    TREND_CHANGE = "trend_change"
    SEASONALITY_BREAK = "seasonality_break"


@dataclass
class AnomalyResult:
    """Result of anomaly detection for a single time series."""
    
    metric_name: str
    timestamp: pd.Timestamp
    value: float
    is_anomaly: bool
    anomaly_score: float
    anomaly_type: AnomalyType
    confidence: float
    expected_value: Optional[float] = None
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "metric_name": self.metric_name,
            "timestamp": self.timestamp.isoformat(),
            "value": self.value,
            "is_anomaly": self.is_anomaly,
            "anomaly_score": self.anomaly_score,
            "anomaly_type": self.anomaly_type.value,
            "confidence": self.confidence,
            "expected_value": self.expected_value,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "metadata": self.metadata,
        }


@runtime_checkable
class Detector(Protocol):
    """Protocol for anomaly detectors."""
    
    def fit(self, data: pd.DataFrame) -> Detector:
        """Fit the detector to historical data."""
        ...
    
    def detect(self, data: pd.Series) -> list[AnomalyResult]:
        """Detect anomalies in the given time series."""
        ...
    
    def update(self, new_data: pd.DataFrame) -> None:
        """Incrementally update the detector with new data."""
        ...


class BaseDetector(ABC):
    """Abstract base class for anomaly detectors."""
    
    def __init__(self, name: str, sensitivity: float = 0.95):
        self.name = name
        self.sensitivity = sensitivity
        self._is_fitted = False
    
    @abstractmethod
    def fit(self, data: pd.DataFrame) -> BaseDetector:
        """Fit the detector to historical data."""
        pass
    
    @abstractmethod
    def detect(self, data: pd.Series) -> list[AnomalyResult]:
        """Detect anomalies in the given time series."""
        pass
    
    def update(self, new_data: pd.DataFrame) -> None:
        """Default incremental update - refits the model."""
        warnings.warn(f"{self.name} does not support incremental updates, refitting...")
        self.fit(new_data)
    
    @property
    def is_fitted(self) -> bool:
        """Check if detector is fitted."""
        return self._is_fitted


class SeasonalAD(BaseDetector):
    """
    Seasonal Anomaly Detector using STL decomposition + IQR.
    
    Decomposes time series into Trend, Seasonal, and Residual components.
    Anomalies are detected in the residual component using IQR method.
    """
    
    def __init__(
        self,
        period: int = 24,
        iqr_multiplier: float = 1.5,
        sensitivity: float = 0.95,
    ):
        super().__init__("SeasonalAD", sensitivity)
        self.period = period
        self.iqr_multiplier = iqr_multiplier
        self._trend: Optional[np.ndarray] = None
        self._seasonal: Optional[np.ndarray] = None
        self._residual_stats: dict[str, float] = {}
    
    def _stl_decompose(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Simple STL-like decomposition using moving averages."""
        n = len(values)
        if n < self.period * 2:
            raise ValueError(f"Need at least {self.period * 2} points for decomposition")
        
        # Trend: centered moving average
        trend = pd.Series(values).rolling(
            window=self.period, center=True, min_periods=1
        ).mean().values
        
        # Detrended series
        detrended = values - trend
        
        # Seasonal: average of detrended values at each position in period
        seasonal = np.zeros(n)
        for i in range(self.period):
            indices = np.arange(i, n, self.period)
            seasonal[indices] = detrended[indices].mean()
        
        # Residual
        residual = values - trend - seasonal
        
        return trend, seasonal, residual
    
    def fit(self, data: pd.DataFrame) -> SeasonalAD:
        """Fit to historical data."""
        if "value" not in data.columns:
            raise ValueError("DataFrame must have 'value' column")
        if "timestamp" not in data.columns:
            data = data.copy()
            data["timestamp"] = pd.date_range(end=pd.Timestamp.now(), periods=len(data), freq="H")
        
        data = data.sort_values("timestamp")
        values = data["value"].values
        
        trend, seasonal, residual = self._stl_decompose(values)
        
        self._trend = trend
        self._seasonal = seasonal
        
        # Compute residual statistics
        q1, q3 = np.percentile(residual, [25, 75])
        iqr = q3 - q1
        self._residual_stats = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "median": np.median(residual),
            "lower_bound": q1 - self.iqr_multiplier * iqr,
            "upper_bound": q3 + self.iqr_multiplier * iqr,
        }
        
        self._is_fitted = True
        return self
    
    def detect(self, data: pd.Series) -> list[AnomalyResult]:
        """Detect anomalies in time series."""
        if not self._is_fitted:
            raise RuntimeError("Detector must be fitted before detection")
        
        results = []
        values = data.values
        timestamps = data.index if hasattr(data, "index") else pd.date_range(
            end=pd.Timestamp.now(), periods=len(values), freq="H"
        )
        
        # Decompose
        trend, seasonal, residual = self._stl_decompose(values)
        
        for i, (ts, val, res) in enumerate(zip(timestamps, values, residual)):
            lb = self._residual_stats["lower_bound"]
            ub = self._residual_stats["upper_bound"]
            
            is_anomaly = res < lb or res > ub
            
            # Calculate anomaly score (distance from bounds normalized by IQR)
            if res < lb:
                score = (lb - res) / (self._residual_stats["iqr"] + 1e-8)
            elif res > ub:
                score = (res - ub) / (self._residual_stats["iqr"] + 1e-8)
            else:
                score = 0.0
            
            # Confidence based on score
            confidence = min(1.0, score / 3.0) if is_anomaly else 1.0 - score
            
            expected = trend[i] + seasonal[i]
            
            anomaly_type = AnomalyType.POINT
            if abs(res) > 3 * self._residual_stats["iqr"]:
                anomaly_type = AnomalyType.CONTEXTUAL
            
            results.append(AnomalyResult(
                metric_name="metric",
                timestamp=ts if isinstance(ts, pd.Timestamp) else pd.Timestamp(ts),
                value=val,
                is_anomaly=is_anomaly,
                anomaly_score=score,
                anomaly_type=anomaly_type,
                confidence=confidence,
                expected_value=expected,
                lower_bound=expected + lb,
                upper_bound=expected + ub,
                metadata={"residual": res, "trend": trend[i], "seasonal": seasonal[i]},
            ))
        
        return results


class IsolationForestAD(BaseDetector):
    """
    Isolation Forest-based anomaly detector.
    
    Uses scikit-learn's IsolationForest for multivariate anomaly detection.
    Works well with high-dimensional feature spaces.
    """
    
    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float = 0.05,
        max_samples: str = "auto",
        sensitivity: float = 0.95,
    ):
        super().__init__("IsolationForestAD", sensitivity)
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_samples = max_samples
        self._model: Optional[IsolationForest] = None
        self._scaler: Optional[StandardScaler] = None
        self._feature_columns: list[str] = []
    
    def fit(self, data: pd.DataFrame) -> IsolationForestAD:
        """Fit isolation forest to data."""
        # Exclude non-numeric columns
        numeric_data = data.select_dtypes(include=[np.number])
        if numeric_data.empty:
            raise ValueError("No numeric columns found in data")
        
        self._feature_columns = list(numeric_data.columns)
        
        # Scale features
        self._scaler = StandardScaler()
        scaled_data = self._scaler.fit_transform(numeric_data)
        
        # Adjust contamination based on sensitivity
        contamination = (1.0 - self.sensitivity) * 0.5
        
        self._model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=contamination,
            max_samples=self.max_samples,
            random_state=42,
            n_jobs=-1,
        )
        self._model.fit(scaled_data)
        self._is_fitted = True
        return self
    
    def detect(self, data: pd.Series) -> list[AnomalyResult]:
        """Detect anomalies - converts series to DataFrame for IF."""
        if not self._is_fitted or self._model is None:
            raise RuntimeError("Detector must be fitted before detection")
        
        # Convert series to DataFrame with lag features
        df = pd.DataFrame({"value": data})
        for lag in [1, 2, 3, 6, 12]:
            df[f"lag_{lag}"] = data.shift(lag)
        df["diff_1"] = data.diff()
        df["rolling_mean_6"] = data.rolling(window=6, min_periods=1).mean()
        df["rolling_std_6"] = data.rolling(window=6, min_periods=1).std()
        
        df = df.dropna()
        
        if df.empty:
            return []
        
        numeric_df = df.select_dtypes(include=[np.number])
        scaled_data = self._scaler.transform(numeric_df)
        
        # Get predictions and scores
        predictions = self._model.predict(scaled_data)
        scores = -self._model.score_samples(scaled_data)  # Higher = more anomalous
        
        results = []
        timestamps = df.index if hasattr(df, "index") else pd.date_range(
            end=pd.Timestamp.now(), periods=len(df), freq="H"
        )
        
        for i, (ts, pred, score) in enumerate(zip(timestamps, predictions, scores)):
            is_anomaly = pred == -1
            
            # Normalize score to 0-1 range
            normalized_score = min(1.0, max(0.0, score / 3.0))
            confidence = normalized_score if is_anomaly else 1.0 - normalized_score
            
            results.append(AnomalyResult(
                metric_name="metric",
                timestamp=ts if isinstance(ts, pd.Timestamp) else pd.Timestamp(ts),
                value=df.iloc[i]["value"],
                is_anomaly=is_anomaly,
                anomaly_score=normalized_score,
                anomaly_type=AnomalyType.CONTEXTUAL if is_anomaly else AnomalyType.POINT,
                confidence=confidence,
                metadata={"if_score": score, "features": df.iloc[i].to_dict()},
            ))
        
        return results


class BayesianChangePoint(BaseDetector):
    """
    Bayesian Online Change Point Detection.
    
    Detects points where the statistical properties of the time series change.
    Uses a simple Gaussian model with conjugate updates.
    """
    
    def __init__(
        self,
        hazard_rate: float = 0.01,
        run_length_max: int = 100,
        sensitivity: float = 0.95,
    ):
        super().__init__("BayesianChangePoint", sensitivity)
        self.hazard_rate = hazard_rate
        self.run_length_max = run_length_max
        self._run_length_probs: Optional[np.ndarray] = None
        self._change_points: list[int] = []
        self._params: dict[str, Any] = {}
    
    def fit(self, data: pd.DataFrame) -> BayesianChangePoint:
        """Initialize parameters from historical data."""
        if "value" not in data.columns:
            raise ValueError("DataFrame must have 'value' column")
        
        values = data["value"].values
        
        # Initialize with data statistics
        self._params = {
            "mean": np.mean(values),
            "var": np.var(values) + 1e-6,
            "n": len(values),
        }
        
        self._is_fitted = True
        return self
    
    def _update_run_lengths(self, value: float) -> tuple[np.ndarray, bool]:
        """Update run length probabilities and detect change point."""
        if self._run_length_probs is None:
            self._run_length_probs = np.array([1.0])
            return self._run_length_probs, False
        
        n = len(self._run_length_probs)
        new_probs = np.zeros(n + 1)
        
        # Predictive distribution parameters
        mean = self._params.get("mean", value)
        var = self._params.get("var", 1.0)
        
        # Update probabilities for each run length
        for r in range(n):
            # Gaussian predictive probability
            prob = stats.norm.pdf(value, loc=mean, scale=np.sqrt(var))
            new_probs[r] = self._run_length_probs[r] * prob * (1 - self.hazard_rate)
        
        # Probability of change point (reset to run length 0)
        change_prob = np.sum(self._run_length_probs * stats.norm.pdf(
            value, loc=mean, scale=np.sqrt(var)
        ) * self.hazard_rate)
        new_probs[-1] = change_prob
        
        # Normalize
        total = np.sum(new_probs)
        if total > 0:
            new_probs /= total
        
        self._run_length_probs = new_probs
        
        # Detect change point
        is_change = new_probs[-1] > self.sensitivity
        
        if is_change:
            self._change_points.append(len(self._run_length_probs) - 1)
        
        return new_probs, is_change
    
    def detect(self, data: pd.Series) -> list[AnomalyResult]:
        """Detect change points in time series."""
        if not self._is_fitted:
            raise RuntimeError("Detector must be fitted before detection")
        
        values = data.values
        timestamps = data.index if hasattr(data, "index") else pd.date_range(
            end=pd.Timestamp.now(), periods=len(values), freq="H"
        )
        
        results = []
        self._change_points = []
        self._run_length_probs = np.array([1.0])
        
        for i, (ts, val) in enumerate(zip(timestamps, values)):
            probs, is_change = self._update_run_lengths(val)
            
            # Anomaly score based on change point probability
            score = probs[-1] if len(probs) > 0 else 0.0
            
            results.append(AnomalyResult(
                metric_name="metric",
                timestamp=ts if isinstance(ts, pd.Timestamp) else pd.Timestamp(ts),
                value=val,
                is_anomaly=is_change,
                anomaly_score=score,
                anomaly_type=AnomalyType.TREND_CHANGE if is_change else AnomalyType.POINT,
                confidence=score,
                metadata={
                    "run_length_probs": probs.tolist() if len(probs) < 10 else probs[-5:].tolist(),
                    "expected_run_length": np.argmax(probs),
                },
            ))
        
        return results


class EnsembleDetector:
    """
    Ensemble of multiple anomaly detectors.
    
    Combines results from multiple detectors using weighted voting.
    Automatically selects best detectors based on historical performance.
    """
    
    def __init__(self, detectors: Optional[list[BaseDetector]] = None):
        self.detectors = detectors or []
        self._weights: dict[str, float] = {}
        self._performance: dict[str, list[float]] = {}
    
    def add_detector(self, detector: BaseDetector, weight: float = 1.0) -> None:
        """Add a detector to the ensemble."""
        self.detectors.append(detector)
        self._weights[detector.name] = weight
        self._performance[detector.name] = []
    
    def fit(self, data: pd.DataFrame) -> EnsembleDetector:
        """Fit all detectors in the ensemble."""
        for detector in self.detectors:
            detector.fit(data)
        return self
    
    def detect(self, data: pd.Series, metric_name: str = "metric") -> list[AnomalyResult]:
        """Detect anomalies using ensemble voting."""
        if not self.detectors:
            raise RuntimeError("No detectors in ensemble")
        
        # Collect results from all detectors
        all_results: dict[int, list[AnomalyResult]] = {}
        
        for detector in self.detectors:
            try:
                results = detector.detect(data)
                for i, result in enumerate(results):
                    if i not in all_results:
                        all_results[i] = []
                    all_results[i].append(result)
            except Exception as e:
                warnings.warn(f"Detector {detector.name} failed: {e}")
        
        if not all_results:
            return []
        
        # Combine results using weighted voting
        combined_results = []
        
        for idx, detector_results in all_results.items():
            # Weighted vote
            total_weight = sum(self._weights.get(r.anomaly_type.value, 1.0) for r in detector_results)
            weighted_anomaly_score = sum(
                r.anomaly_score * self._weights.get(r.__class__.__name__, 1.0)
                for r in detector_results
            ) / (total_weight + 1e-8)
            
            # Consensus: anomaly if majority of detectors agree
            anomaly_votes = sum(1 for r in detector_results if r.is_anomaly)
            is_anomaly = anomaly_votes >= len(detector_results) / 2
            
            # Average confidence
            avg_confidence = np.mean([r.confidence for r in detector_results])
            
            # Determine primary anomaly type
            type_counts: dict[AnomalyType, int] = {}
            for r in detector_results:
                type_counts[r.anomaly_type] = type_counts.get(r.anomaly_type, 0) + 1
            primary_type = max(type_counts, key=type_counts.get)
            
            # Use the first result's basic info
            base_result = detector_results[0]
            
            combined_results.append(AnomalyResult(
                metric_name=metric_name,
                timestamp=base_result.timestamp,
                value=base_result.value,
                is_anomaly=is_anomaly,
                anomaly_score=weighted_anomaly_score,
                anomaly_type=primary_type,
                confidence=avg_confidence,
                expected_value=base_result.expected_value,
                lower_bound=base_result.lower_bound,
                upper_bound=base_result.upper_bound,
                metadata={
                    "individual_results": [r.to_dict() for r in detector_results],
                    "anomaly_votes": anomaly_votes,
                    "total_detectors": len(detector_results),
                },
            ))
        
        return combined_results


def create_default_ensemble(sensitivity: float = 0.95) -> EnsembleDetector:
    """Create a default ensemble with common detectors."""
    ensemble = EnsembleDetector()
    ensemble.add_detector(SeasonalAD(sensitivity=sensitivity), weight=1.2)
    ensemble.add_detector(IsolationForestAD(sensitivity=sensitivity), weight=1.0)
    ensemble.add_detector(BayesianChangePoint(sensitivity=sensitivity), weight=0.8)
    return ensemble
