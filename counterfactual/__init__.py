"""
Counterfactual Explanation Module.

Implements Gaussian Process Counterfactuals (GP-CF) to generate
synthetic "what would have happened" scenarios for anomaly explanation.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Any, Optional, Tuple
from dataclasses import dataclass
import warnings

try:
    import torch
    import gpytorch
    from gpytorch.mlls import ExactMarginalLogLikelihood
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None  # type: ignore
    gpytorch = None  # type: ignore


@dataclass
class CounterfactualResult:
    """Result of counterfactual analysis."""
    
    metric_name: str
    timestamp: pd.Timestamp
    actual_value: float
    counterfactual_mean: float
    counterfactual_std: float
    counterfactual_samples: np.ndarray
    confidence_interval_lower: float
    confidence_interval_upper: float
    marginal_impact: float
    explanation: str
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "metric_name": self.metric_name,
            "timestamp": self.timestamp.isoformat(),
            "actual_value": self.actual_value,
            "counterfactual_mean": self.counterfactual_mean,
            "counterfactual_std": self.counterfactual_std,
            "counterfactual_samples": self.counterfactual_samples.tolist()[:10],
            "confidence_interval_lower": self.confidence_interval_lower,
            "confidence_interval_upper": self.confidence_interval_upper,
            "marginal_impact": self.marginal_impact,
            "explanation": self.explanation,
        }


class GPCounterfactual:
    """
    Gaussian Process Counterfactual Generator.
    
    Uses GPyTorch to fit a GP model and generate counterfactual predictions
    for "what would have happened without the cause" scenarios.
    """
    
    def __init__(
        self,
        kernel_type: str = "rbf_linear",
        num_samples: int = 100,
        confidence_level: float = 0.95,
    ):
        self.kernel_type = kernel_type
        self.num_samples = num_samples
        self.confidence_level = confidence_level
        self._model: Optional[Any] = None
        self._likelihood: Optional[Any] = None
        self._train_x: Optional[torch.Tensor] = None
        self._train_y: Optional[torch.Tensor] = None
        self._is_fitted = False
    
    def fit(self, data: pd.Series, remove_effect: Optional[pd.Series] = None) -> GPCounterfactual:
        """
        Fit GP model to historical data.
        
        Args:
            data: Time series data
            remove_effect: Optional series representing effect to remove
        """
        if not TORCH_AVAILABLE:
            warnings.warn("PyTorch/GPyTorch not available, using simple baseline")
            return self._fit_baseline(data, remove_effect)
        
        try:
            # Prepare data
            values = data.values
            n = len(values)
            
            # Create time indices
            x = np.arange(n).reshape(-1, 1).astype(np.float32)
            y = values.astype(np.float32)
            
            # If removing an effect, adjust y
            if remove_effect is not None:
                y = y - remove_effect.values.astype(np.float32)
            
            self._train_x = torch.from_numpy(x)
            self._train_y = torch.from_numpy(y)
            
            # Define model
            self._model = self._create_model()
            self._likelihood = gpytorch.mlls.ExactMarginalLogLikelihood(
                self._model.likelihood, self._model
            )
            
            # Train
            self._train()
            self._is_fitted = True
            
        except Exception as e:
            warnings.warn(f"GP training failed: {e}, using baseline")
            return self._fit_baseline(data, remove_effect)
        
        return self
    
    def _create_model(self) -> Any:
        """Create GP model with specified kernel."""
        if gpytorch is None:
            raise ImportError("gpytorch not available")
        
        class ExactGPModel(gpytorch.models.ExactGP):
            def __init__(self, train_x, train_y, likelihood, kernel_type="rbf"):
                super().__init__(train_x, train_y, likelihood)
                self.mean_module = gpytorch.means.ConstantMean()
                
                if kernel_type == "rbf_linear":
                    self.covar_module = gpytorch.kernels.ScaleKernel(
                        gpytorch.kernels.RBFKernel() + gpytorch.kernels.LinearKernel()
                    )
                elif kernel_type == "rbf":
                    self.covar_module = gpytorch.kernels.ScaleKernel(
                        gpytorch.kernels.RBFKernel()
                    )
                elif kernel_type == "matern":
                    self.covar_module = gpytorch.kernels.ScaleKernel(
                        gpytorch.kernels.MaternKernel(nu=2.5)
                    )
                else:
                    self.covar_module = gpytorch.kernels.ScaleKernel(
                        gpytorch.kernels.RBFKernel()
                    )
            
            def forward(self, x):
                mean_x = self.mean_module(x)
                covar_x = self.covar_module(x)
                return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
        
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        model = ExactGPModel(self._train_x, self._train_y, likelihood, self.kernel_type)
        return model
    
    def _train(self, iterations: int = 100) -> None:
        """Train the GP model."""
        if self._model is None or self._likelihood is None:
            raise RuntimeError("Model not initialized")
        
        self._model.train()
        self._likelihood.train()
        
        optimizer = torch.optim.Adam(self._model.parameters(), lr=0.1)
        
        for i in range(iterations):
            optimizer.zero_grad()
            output = self._model(self._train_x)
            loss = -self._likelihood(output, self._train_y)
            loss.backward()
            optimizer.step()
    
    def predict_counterfactual(
        self,
        time_point: int,
        actual_value: float,
        cause_effect: float = 0.0,
    ) -> CounterfactualResult:
        """
        Generate counterfactual prediction.
        
        Args:
            time_point: Time index for prediction
            actual_value: Observed actual value
            cause_effect: Estimated effect of the cause to remove
        
        Returns:
            CounterfactualResult with predictions
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted first")
        
        # Create test point
        test_x = torch.tensor([[float(time_point)]], dtype=torch.float32)
        
        if TORCH_AVAILABLE and self._model is not None:
            self._model.eval()
            self._likelihood.eval()
            
            with torch.no_grad():
                output = self._model(test_x)
                samples = output.sample(torch.Size([self.num_samples]))
                mean = output.mean.item()
                std = output.stddev.item()
        else:
            # Fallback
            samples = torch.randn(self.num_samples) * 0.1 + actual_value
            mean = actual_value
            std = 0.1
        
        # Adjust for cause effect
        counterfactual_mean = mean - cause_effect
        counterfactual_samples = samples.numpy() - cause_effect
        
        # Confidence interval
        z_score = 1.96 if self.confidence_level == 0.95 else 1.645
        ci_lower = counterfactual_mean - z_score * std
        ci_upper = counterfactual_mean + z_score * std
        
        # Marginal impact
        marginal_impact = actual_value - counterfactual_mean
        
        # Generate explanation
        explanation = self._generate_explanation(
            actual_value, counterfactual_mean, marginal_impact, std
        )
        
        return CounterfactualResult(
            metric_name="metric",
            timestamp=pd.Timestamp.now(),
            actual_value=actual_value,
            counterfactual_mean=counterfactual_mean,
            counterfactual_std=std,
            counterfactual_samples=counterfactual_samples,
            confidence_interval_lower=ci_lower,
            confidence_interval_upper=ci_upper,
            marginal_impact=marginal_impact,
            explanation=explanation,
        )
    
    def _generate_explanation(
        self,
        actual: float,
        counterfactual: float,
        impact: float,
        std: float,
    ) -> str:
        """Generate human-readable explanation."""
        pct_change = ((actual - counterfactual) / abs(counterfactual + 1e-8)) * 100
        
        direction = "increase" if impact > 0 else "decrease"
        magnitude = "significant" if abs(pct_change) > 10 else "moderate" if abs(pct_change) > 5 else "small"
        
        return (
            f"Without the identified cause, the metric would have been {counterfactual:.2f} "
            f"(±{std:.2f}). The cause resulted in a {magnitude} {direction} of {abs(pct_change):.1f}%. "
            f"Actual value: {actual:.2f}."
        )
    
    def _fit_baseline(
        self,
        data: pd.Series,
        remove_effect: Optional[pd.Series] = None,
    ) -> GPCounterfactual:
        """Simple baseline when GP is not available."""
        self._baseline_mean = data.mean()
        self._baseline_std = data.std()
        
        if remove_effect is not None:
            self._baseline_mean -= remove_effect.mean()
        
        self._is_fitted = True
        return self
    
    def predict_counterfactual_baseline(
        self,
        actual_value: float,
        cause_effect: float = 0.0,
    ) -> CounterfactualResult:
        """Baseline counterfactual prediction."""
        if not hasattr(self, "_baseline_mean"):
            self._baseline_mean = actual_value
            self._baseline_std = 0.1
        
        counterfactual_mean = self._baseline_mean - cause_effect
        counterfactual_std = self._baseline_std
        
        samples = np.random.normal(counterfactual_mean, counterfactual_std, self.num_samples)
        
        z_score = 1.96 if self.confidence_level == 0.95 else 1.645
        ci_lower = counterfactual_mean - z_score * counterfactual_std
        ci_upper = counterfactual_mean + z_score * counterfactual_std
        
        marginal_impact = actual_value - counterfactual_mean
        
        explanation = (
            f"Baseline counterfactual: expected {counterfactual_mean:.2f} (±{counterfactual_std:.2f}). "
            f"Impact: {marginal_impact:.2f}."
        )
        
        return CounterfactualResult(
            metric_name="metric",
            timestamp=pd.Timestamp.now(),
            actual_value=actual_value,
            counterfactual_mean=counterfactual_mean,
            counterfactual_std=counterfactual_std,
            counterfactual_samples=samples,
            confidence_interval_lower=ci_lower,
            confidence_interval_upper=ci_upper,
            marginal_impact=marginal_impact,
            explanation=explanation,
        )


def generate_counterfactual_explanation(
    historical_data: pd.Series,
    actual_value: float,
    cause_effect: float,
    kernel_type: str = "rbf_linear",
) -> CounterfactualResult:
    """
    Convenience function to generate counterfactual explanation.
    
    Args:
        historical_data: Historical time series
        actual_value: Observed anomalous value
        cause_effect: Estimated effect of root cause
        kernel_type: GP kernel type
    
    Returns:
        CounterfactualResult
    """
    gp = GPCounterfactual(kernel_type=kernel_type)
    gp.fit(historical_data)
    
    if TORCH_AVAILABLE:
        return gp.predict_counterfactual(
            time_point=len(historical_data),
            actual_value=actual_value,
            cause_effect=cause_effect,
        )
    else:
        return gp.predict_counterfactual_baseline(actual_value, cause_effect)
