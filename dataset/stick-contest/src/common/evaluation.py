"""Evaluation metrics and statistical utilities."""

from typing import List, Optional, Tuple
import numpy as np


def spearman_correlation(x: List[float], y: List[float]) -> Tuple[float, Optional[float]]:
    """
    Compute Spearman rank correlation coefficient.
    
    Args:
        x, y: Lists of numeric values
        
    Returns:
        Tuple of (correlation coefficient, p-value or None)
    """
    try:
        from scipy.stats import spearmanr
        rho, p = spearmanr(x, y)
        return float(rho), float(p)
    except ImportError:
        # Fallback implementation without scipy
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        rx = _rankdata(x_arr)
        ry = _rankdata(y_arr)
        rho = _pearson_correlation(rx, ry)
        return float(rho), None


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Compute ranks of array elements (scipy.stats.rankdata fallback)."""
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(len(a))
    a_sorted = a[sorter]
    obs = np.r_[True, a_sorted[1:] != a_sorted[:-1]]
    dense_rank = np.cumsum(obs) - 1
    counts = np.bincount(dense_rank)
    cumsums = np.cumsum(counts)
    ranks = (cumsums[dense_rank] + cumsums[dense_rank] - counts[dense_rank] + 1) / 2.0
    out = ranks[inv]
    return out


def _pearson_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson correlation coefficient."""
    x = x - x.mean()
    y = y - y.mean()
    denom = (np.linalg.norm(x) * np.linalg.norm(y))
    if denom == 0:
        return 0.0
    return float(np.dot(x, y) / denom)


def value_to_bin(value: Optional[float], num_bins: int = 10, min_val: float = 0, max_val: float = 100) -> Optional[int]:
    """
    Convert a continuous value to a bin number.
    
    Args:
        value: Value to bin
        num_bins: Number of bins (default 10)
        min_val: Minimum value (default 0)
        max_val: Maximum value (default 100)
        
    Returns:
        Bin number (1-based) or None if value is None
    """
    if value is None:
        return None
        
    v = int(round(value))
    if v <= min_val:
        return 1
    if v >= max_val:
        return num_bins
        
    # Map to 1-based bins: 1-10 -> 1, 11-20 -> 2, etc.
    bin_size = (max_val - min_val) / num_bins
    return int((v - min_val - 1) // bin_size) + 1