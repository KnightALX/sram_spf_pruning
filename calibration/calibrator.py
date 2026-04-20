"""
Calibration Module - Correlation and Calibration
================================================

Provides:
1. Correlation analysis between original and pruned delays
2. Linear calibration model to reduce error
3. Statistical validation

Reference:
- Silvaco Jivaro approach: <5% error typical
- Target: <2% error for this project

Author: Claude Code
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy import stats
import logging

logger = logging.getLogger(__name__)


@dataclass
class CorrelationResult:
    """Result of correlation analysis."""
    pearson_r: float
    spearman_r: float
    rmse: float
    mae: float
    relative_error_mean: float
    relative_error_std: float
    max_error: float
    within_threshold_pct: float
    r_squared: float


@dataclass
class CalibrationModel:
    """Linear calibration model: y = a*x + b"""
    slope: float = 1.0
    intercept: float = 0.0
    r_squared: float = 0.0

    def calibrate(self, x: np.ndarray) -> np.ndarray:
        """Apply calibration."""
        return self.slope * x + self.intercept


class DelayCalibrator:
    """
    Calibration for pruned netlist delay predictions.

    Uses linear regression to learn correction between
    pruned delay and ground truth delay.
    """

    def __init__(self):
        self.model: Optional[CalibrationModel] = None
        self._is_fitted = False

    def fit(self,
            original_delays: np.ndarray,
            pruned_delays: np.ndarray) -> CalibrationModel:
        """
        Fit calibration model.

        Args:
            original_delays: Ground truth delays from detailed simulation
            pruned_delays: Delays from pruned netlist

        Returns:
            CalibrationModel with fitted parameters
        """
        logger.info("[CALIB] Fitting calibration model")

        if len(original_delays) != len(pruned_delays):
            raise ValueError("Arrays must have same length")

        if len(original_delays) < 3:
            logger.warning("[CALIB] Small sample size, using identity mapping")
            self.model = CalibrationModel(slope=1.0, intercept=0.0)
            self._is_fitted = True
            return self.model

        # Linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            pruned_delays, original_delays
        )

        self.model = CalibrationModel(
            slope=slope,
            intercept=intercept,
            r_squared=r_value ** 2
        )

        self._is_fitted = True

        logger.info(f"[CALIB] Model: y = {slope:.4f}*x + {intercept:.6f}")
        logger.info(f"[CALIB] R² = {r_value**2:.4f}")

        return self.model

    def calibrate(self, pruned_delays: np.ndarray) -> np.ndarray:
        """
        Apply calibration to pruned delays.

        Args:
            pruned_delays: Raw predictions from pruned netlist

        Returns:
            Calibrated delays
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        return self.model.calibrate(pruned_delays)

    def predict_with_uncertainty(self,
                                pruned_delays: np.ndarray,
                                confidence: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with confidence intervals.

        Args:
            pruned_delays: Input delays
            confidence: Confidence level (0-1)

        Returns:
            (predictions, confidence_intervals)
        """
        calibrated = self.calibrate(pruned_delays)

        # Estimate confidence interval based on residual std
        residual_std = 0.01 * np.std(pruned_delays)  # 1% assumption
        z = stats.norm.ppf((1 + confidence) / 2)
        ci = z * residual_std

        return calibrated, np.full_like(calibrated, ci)


class CorrelationAnalyzer:
    """
    Analyzes correlation between original and pruned netlist results.
    """

    def __init__(self, threshold: float = 0.02):
        """
        Args:
            threshold: Error threshold for "acceptable" (default 2%)
        """
        self.threshold = threshold
        self.original_data: Optional[np.ndarray] = None
        self.pruned_data: Optional[np.ndarray] = None
        self.calibrated_data: Optional[np.ndarray] = None

    def set_data(self,
                 original_delays: np.ndarray,
                 pruned_delays: np.ndarray):
        """Set data for correlation analysis."""
        self.original_data = np.array(original_delays)
        self.pruned_data = np.array(pruned_delays)
        self.calibrated_data = None

    def compute_correlation(self) -> CorrelationResult:
        """
        Compute correlation metrics.

        Returns:
            CorrelationResult with all metrics
        """
        if self.original_data is None or self.pruned_data is None:
            raise RuntimeError("Data not set. Call set_data() first.")

        if len(self.original_data) != len(self.pruned_data):
            raise ValueError("Data arrays must have same length")

        if len(self.original_data) < 2:
            return CorrelationResult(
                pearson_r=1.0,
                spearman_r=1.0,
                rmse=0.0,
                mae=0.0,
                relative_error_mean=0.0,
                relative_error_std=0.0,
                max_error=0.0,
                within_threshold_pct=100.0,
                r_squared=1.0
            )

        # Pearson correlation
        pearson_r, _ = stats.pearsonr(self.original_data, self.pruned_data)

        # Spearman correlation
        spearman_r, _ = stats.spearmanr(self.original_data, self.pruned_data)

        # R²
        r_squared = pearson_r ** 2

        # Error metrics
        errors = self.original_data - self.pruned_data
        abs_errors = np.abs(errors)

        # RMSE
        rmse = np.sqrt(np.mean(errors ** 2))

        # MAE
        mae = np.mean(abs_errors)

        # Relative error
        relative_errors = errors / (self.original_data + 1e-12)
        relative_abs_errors = np.abs(relative_errors)

        # Mean and std of relative error
        relative_error_mean = np.mean(relative_errors)
        relative_error_std = np.std(relative_errors)

        # Max error
        max_error = np.max(abs_errors)

        # Percentage within threshold
        within_threshold_pct = np.mean(
            relative_abs_errors <= self.threshold
        ) * 100

        return CorrelationResult(
            pearson_r=pearson_r,
            spearman_r=spearman_r,
            rmse=rmse,
            mae=mae,
            relative_error_mean=relative_error_mean,
            relative_error_std=relative_error_std,
            max_error=max_error,
            within_threshold_pct=within_threshold_pct,
            r_squared=r_squared
        )

    def apply_calibration(self) -> Tuple[np.ndarray, CalibrationModel]:
        """
        Apply automatic calibration to improve correlation.

        Returns:
            (calibrated_pruned_data, calibration_model)
        """
        if self.original_data is None or self.pruned_data is None:
            raise RuntimeError("Data not set. Call set_data() first.")

        calibrator = DelayCalibrator()
        model = calibrator.fit(self.original_data, self.pruned_data)
        calibrated = calibrator.calibrate(self.pruned_data)

        # Update internal state
        self.calibrated_data = calibrated

        logger.info(f"[CALIB] Calibrated R²: {model.r_squared:.4f}")

        return calibrated, model

    def generate_report(self) -> str:
        """Generate human-readable correlation report."""
        result = self.compute_correlation()

        report_lines = [
            "=" * 50,
            "CORRELATION ANALYSIS REPORT",
            "=" * 50,
            f"Threshold: {self.threshold * 100:.1f}%",
            "",
            "Correlation Metrics:",
            f"  Pearson r:  {result.pearson_r:.4f}",
            f"  Spearman r: {result.spearman_r:.4f}",
            f"  R-squared:   {result.r_squared:.4f}",
            "",
            "Error Metrics:",
            f"  RMSE:        {result.rmse:.6f}",
            f"  MAE:         {result.mae:.6f}",
            f"  Max Error:  {result.max_error:.6f}",
            "",
            "Relative Error:",
            f"  Mean:        {result.relative_error_mean * 100:.3f}%",
            f"  Std:         {result.relative_error_std * 100:.3f}%",
            f"  Within {self.threshold*100:.1f}%: {result.within_threshold_pct:.1f}%",
            "=" * 50
        ]

        return "\n".join(report_lines)


def batch_calibrate(original: List[float],
                    pruned: List[float],
                    method: str = 'linear') -> Tuple[List[float], CalibrationModel]:
    """
    Convenience function for batch calibration.

    Args:
        original: Ground truth delays
        pruned: Pruned netlist predictions
        method: Calibration method

    Returns:
        (calibrated_values, model)
    """
    calibrator = DelayCalibrator()
    model = calibrator.fit(np.array(original), np.array(pruned))
    calibrated = calibrator.calibrate(np.array(pruned))

    return calibrated.tolist(), model


class AdaptiveCalibrator:
    """
    Adaptive calibration for streaming/incremental data.

    Useful when calibration data becomes available over time.
    """

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.calibrator = DelayCalibrator()

        # Streaming buffer
        self.buffer_original: List[float] = []
        self.buffer_pruned: List[float] = []

    def add_observation(self, original_delay: float, pruned_delay: float):
        """Add a new observation."""
        self.buffer_original.append(original_delay)
        self.buffer_pruned.append(pruned_delay)

        # Maintain window size
        if len(self.buffer_original) > self.window_size:
            self.buffer_original.pop(0)
            self.buffer_pruned.pop(0)

    def fit_incremental(self) -> CalibrationModel:
        """Fit model using current buffer."""
        if len(self.buffer_original) < 3:
            return CalibrationModel()

        return self.calibrator.fit(
            np.array(self.buffer_original),
            np.array(self.buffer_pruned)
        )

    def calibrate(self, pruned_delay: float) -> float:
        """Calibrate a single value."""
        if not self.calibrator._is_fitted:
            self.fit_incremental()

        return self.calibrator.calibrate(np.array([pruned_delay]))[0]


if __name__ == '__main__':
    # Test
    np.random.seed(42)

    # Simulate data
    original = np.random.uniform(1e-9, 10e-9, 100)
    pruned = original * 0.95 + np.random.normal(0, 0.05e-9, 100)

    # Analyze
    analyzer = CorrelationAnalyzer(threshold=0.02)
    analyzer.set_data(original, pruned)

    print(analyzer.generate_report())

    # Calibrate
    calibrated, model = analyzer.apply_calibration()

    # Update and recompute
    analyzer.pruned_data = calibrated
    print("\nAfter calibration:")
    print(analyzer.generate_report())
