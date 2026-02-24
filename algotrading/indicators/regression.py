"""Regression and factor model indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ols_regression(y: pd.Series, X: pd.DataFrame) -> dict:
    """Simple OLS regression. Returns dict with alpha, betas, r_squared, residuals."""
    aligned = pd.concat([y, X], axis=1).dropna()
    if len(aligned) < 3:
        return {
            "alpha": 0,
            "betas": {},
            "r_squared": 0,
            "residuals": pd.Series(dtype=float),
        }

    y_vals = aligned.iloc[:, 0].values
    X_vals = aligned.iloc[:, 1:].values

    # Add intercept
    X_with_intercept = np.column_stack([np.ones(len(X_vals)), X_vals])
    try:
        coeffs, residuals_sum, rank, sv = np.linalg.lstsq(
            X_with_intercept, y_vals, rcond=None
        )
    except np.linalg.LinAlgError:
        return {
            "alpha": 0,
            "betas": {},
            "r_squared": 0,
            "residuals": pd.Series(dtype=float),
        }

    alpha = coeffs[0]
    betas = {col: coeffs[i + 1] for i, col in enumerate(X.columns)}

    y_pred = X_with_intercept @ coeffs
    ss_res = np.sum((y_vals - y_pred) ** 2)
    ss_tot = np.sum((y_vals - y_vals.mean()) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    residuals = pd.Series(y_vals - y_pred, index=aligned.index)

    return {
        "alpha": alpha,
        "betas": betas,
        "r_squared": r_squared,
        "residuals": residuals,
    }


def rolling_beta(
    asset_returns: pd.Series,
    market_returns: pd.Series,
    window: int = 60,
) -> pd.Series:
    """Calculate rolling beta of an asset vs market."""
    aligned = pd.concat([asset_returns, market_returns], axis=1).dropna()
    if len(aligned) < window:
        return pd.Series(dtype=float)

    cov = aligned.iloc[:, 0].rolling(window).cov(aligned.iloc[:, 1])
    var = aligned.iloc[:, 1].rolling(window).var()
    return cov / var


def rolling_alpha(
    asset_returns: pd.Series,
    market_returns: pd.Series,
    window: int = 60,
    risk_free_rate: float = 0.0,
) -> pd.Series:
    """Calculate rolling Jensen's alpha."""
    beta = rolling_beta(asset_returns, market_returns, window)
    mean_asset = asset_returns.rolling(window).mean()
    mean_market = market_returns.rolling(window).mean()
    daily_rf = risk_free_rate / 252
    return mean_asset - (daily_rf + beta * (mean_market - daily_rf))


def pca_risk_factors(
    returns: pd.DataFrame, n_factors: int = 5
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Extract principal component risk factors from returns.

    Returns:
        factors: DataFrame of factor returns (n_dates x n_factors)
        eigenvalues: array of eigenvalues
        loadings: array of factor loadings (n_assets x n_factors)
    """
    clean = returns.dropna()
    if len(clean) < n_factors:
        return pd.DataFrame(), np.array([]), np.array([])

    # Standardize
    mean = clean.mean()
    std = clean.std()
    standardized = (clean - mean) / std.replace(0, 1)

    # SVD
    U, S, Vt = np.linalg.svd(standardized.values, full_matrices=False)
    eigenvalues = (S**2) / (len(clean) - 1)

    factors = pd.DataFrame(
        U[:, :n_factors] * S[:n_factors],
        index=clean.index,
        columns=[f"PC{i + 1}" for i in range(n_factors)],
    )
    loadings = Vt[:n_factors, :].T

    return factors, eigenvalues[:n_factors], loadings


def effective_rank(eigenvalues: np.ndarray) -> int:
    """Compute effective rank (Roy-Vetterli) from eigenvalues.

    Used in the dispersion trading strategy (Section 6.3.1).
    """
    if len(eigenvalues) == 0:
        return 0
    p = eigenvalues / eigenvalues.sum()
    p = p[p > 0]
    entropy = -np.sum(p * np.log(p))
    return int(np.round(np.exp(entropy)))


def fama_french_regression(
    returns: pd.Series,
    mkt: pd.Series,
    smb: pd.Series,
    hml: pd.Series,
    mom: pd.Series | None = None,
) -> dict:
    """Run Fama-French 3 or 4 factor regression."""
    factors = pd.DataFrame({"MKT": mkt, "SMB": smb, "HML": hml})
    if mom is not None:
        factors["MOM"] = mom
    return ols_regression(returns, factors)
