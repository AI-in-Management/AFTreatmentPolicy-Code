"""Exploratory checks for already held-out causal effect predictions.

These functions resample patients, keeping their ICU stays together. They do not
refit nuisance models, CATE models, a learned policy, or the support filter.
Intervals therefore describe fixed-score sampling uncertainty, not uncertainty
of the complete training and model-selection procedure. A mean effect near zero
does not imply that treatment effects are homogeneous.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


FIXED_SCORE_UNCERTAINTY = (
    "Exploratory 95% patient-cluster percentile bootstrap; predictions, effect "
    "scores, retained cohort, and ranking thresholds are fixed. This excludes "
    "full-pipeline training/model-selection uncertainty. The estimand is a "
    "stay-weighted mean, not an equally weighted patient mean."
)


def _aligned_finite_inputs(groups, **arrays):
    if groups is None:
        raise ValueError("Patient groups are required; row-wise fallback is disabled.")
    groups = np.asarray(groups)
    if groups.ndim != 1:
        raise ValueError("Patient groups must be one-dimensional.")
    converted = {}
    keep = np.ones(len(groups), dtype=bool)
    for name, values in arrays.items():
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or len(values) != len(groups):
            raise ValueError(f"{name} and patient groups must be aligned 1D arrays.")
        keep &= np.isfinite(values)
        converted[name] = values
    if pd.isna(groups[keep]).any():
        raise ValueError("Finite analysis rows must have a patient group.")
    codes, unique_groups = pd.factorize(groups[keep], sort=False)
    return (
        {name: values[keep] for name, values in converted.items()},
        codes,
        len(unique_groups),
        int((~keep).sum()),
    )


def _bootstrap_weights(n_patients, n_boot, seed):
    if isinstance(n_boot, bool) or int(n_boot) != n_boot or n_boot < 1:
        raise ValueError("n_boot must be a positive integer.")
    rng = np.random.default_rng(seed)
    for _ in range(int(n_boot)):
        sampled = rng.integers(0, n_patients, size=n_patients)
        yield np.bincount(sampled, minlength=n_patients)


def _percentile_interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def patient_cluster_mean_ci(values, groups, n_boot=1000, seed=1):
    """Stay-weighted mean and 95% CI from resampling whole patients.

    Nonfinite values are removed with the same mask applied to patient IDs.
    Patients are sampled uniformly; each sampled patient contributes all their
    retained stays. Repeated draws replicate all those stays, preserving the
    stay-weighted ratio estimand even when patients have unequal stay counts.
    At least two patients are required to estimate an interval.
    """
    clean, codes, n_patients, n_dropped = _aligned_finite_inputs(groups, values=values)
    values = clean["values"]
    result = dict(
        mean=float(values.mean()) if len(values) else np.nan,
        lo=np.nan,
        hi=np.nan,
        n_stays=len(values),
        n_patients=n_patients,
        n_dropped=n_dropped,
        uncertainty=FIXED_SCORE_UNCERTAINTY,
        status="ok" if n_patients >= 2 else "insufficient_patients",
    )
    if n_patients < 2:
        return result
    sums = np.bincount(codes, weights=values, minlength=n_patients)
    counts = np.bincount(codes, minlength=n_patients)
    means = [
        float(weights @ sums / (weights @ counts))
        for weights in _bootstrap_weights(n_patients, n_boot, seed)
    ]
    result["lo"], result["hi"] = _percentile_interval(means)
    return result


def treatment_support_summary(W, Y, groups):
    """Aggregate binary treatment/outcome counts without exposing patient IDs.

    A patient with stays in both treatment arms appears in both patient counts.
    These are sample counts; propensity overlap requires a separate diagnostic.
    """
    clean, codes, _, n_dropped = _aligned_finite_inputs(groups, W=W, Y=Y)
    W, Y = clean["W"], clean["Y"]
    if not np.isin(W, [0, 1]).all() or not np.isin(Y, [0, 1]).all():
        raise ValueError("W and Y must contain binary 0/1 values.")
    rows = []
    for arm in (0, 1):
        selected = W == arm
        y_arm = Y[selected]
        rows.append(dict(
            treatment=arm,
            n_stays=int(selected.sum()),
            n_patients=len(np.unique(codes[selected])),
            outcome_0=int((y_arm == 0).sum()),
            outcome_1=int((y_arm == 1).sum()),
            outcome_rate=float(y_arm.mean()) if len(y_arm) else np.nan,
        ))
    result = pd.DataFrame(rows)
    result.attrs["n_dropped"] = n_dropped
    return result


def assess_cate_ranking(tau, score, groups, n_boot=1000, seed=1):
    """Regress held-out effect scores on centered predicted CATE and an intercept.

    The slope is a descriptive best linear projection, not proof of identified
    individual effects. Its 95% interval uses a whole-patient bootstrap. The
    high-minus-low contrast compares scores above the empirical 75th percentile
    of tau with those below its 25th percentile; those cutoffs are held fixed
    across bootstrap replicates. Ties are included together and constant or
    nonseparable ranks are reported as unidentifiable instead of broken randomly.
    Inputs must have matching stay order and patient-independent held-out scores;
    this function cannot establish that training/evaluation independence itself.
    """
    clean, codes, n_patients, n_dropped = _aligned_finite_inputs(groups, tau=tau, score=score)
    tau, score = clean["tau"], clean["score"]
    result = dict(
        n_stays=len(tau), n_patients=n_patients, n_dropped=n_dropped,
        mean_tau=float(tau.mean()) if len(tau) else np.nan,
        mean_score=float(score.mean()) if len(score) else np.nan,
        slope=np.nan, slope_ci_lo=np.nan, slope_ci_hi=np.nan,
        high_low_difference=np.nan, high_low_ci_lo=np.nan, high_low_ci_hi=np.nan,
        low_cutoff=np.nan, high_cutoff=np.nan, low_n_stays=0, high_n_stays=0,
        slope_bootstrap_valid=0, high_low_bootstrap_valid=0,
        uncertainty=FIXED_SCORE_UNCERTAINTY,
        status="ok" if n_patients >= 2 else "insufficient_patients",
    )
    if n_patients < 2:
        return result
    centered_tau = tau - tau.mean()
    if np.ptp(tau) == 0:
        result["status"] = "constant_predictions"
        return result
    denominator = float(centered_tau @ centered_tau)
    result["slope"] = float(centered_tau @ (score - score.mean()) / denominator)
    low_cutoff, high_cutoff = np.quantile(tau, [0.25, 0.75])
    result["low_cutoff"], result["high_cutoff"] = float(low_cutoff), float(high_cutoff)
    separable = high_cutoff > low_cutoff
    low = tau <= low_cutoff if separable else np.zeros(len(tau), dtype=bool)
    high = tau >= high_cutoff if separable else np.zeros(len(tau), dtype=bool)
    result["low_n_stays"], result["high_n_stays"] = int(low.sum()), int(high.sum())
    if separable:
        result["high_low_difference"] = float(score[high].mean() - score[low].mean())
    else:
        result["status"] = "quartile_cutoffs_not_separable"

    # Cluster sufficient statistics avoid constructing or exposing individual IDs.
    def grouped_sum(values):
        return np.bincount(codes, weights=values, minlength=n_patients)

    counts = grouped_sum(np.ones(len(tau)))
    sum_tau, sum_score = grouped_sum(centered_tau), grouped_sum(score)
    sum_tau_sq = grouped_sum(centered_tau ** 2)
    sum_product = grouped_sum(centered_tau * score)
    low_counts, high_counts = grouped_sum(low), grouped_sum(high)
    low_scores, high_scores = grouped_sum(score * low), grouped_sum(score * high)
    slopes, high_low_differences = [], []
    for weights in _bootstrap_weights(n_patients, n_boot, seed):
        n = weights @ counts
        x_sum, y_sum = weights @ sum_tau, weights @ sum_score
        x_ss = weights @ sum_tau_sq - x_sum ** 2 / n
        scale = max(float(weights @ sum_tau_sq), np.finfo(float).tiny)
        if x_ss > np.finfo(float).eps * scale * 16:
            slopes.append(float((weights @ sum_product - x_sum * y_sum / n) / x_ss))
        n_low, n_high = weights @ low_counts, weights @ high_counts
        if n_low > 0 and n_high > 0:
            high_low_differences.append(float(
                weights @ high_scores / n_high - weights @ low_scores / n_low
            ))
    result["slope_ci_lo"], result["slope_ci_hi"] = _percentile_interval(slopes)
    result["high_low_ci_lo"], result["high_low_ci_hi"] = _percentile_interval(high_low_differences)
    result["slope_bootstrap_valid"] = len(slopes)
    result["high_low_bootstrap_valid"] = len(high_low_differences)
    return result
