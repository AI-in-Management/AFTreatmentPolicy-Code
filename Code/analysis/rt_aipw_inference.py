"""AIPW score comparisons in fixed MIMIC benefit groups; no model fitting.

Intervals are approximate pointwise normal intervals for stay-weighted group
means, using patient-cluster score variation and a G/(G-1) correction. They
condition on the trained ranker, empirical group boundaries and selected support.
They do not propagate refitting or estimated-support selection uncertainty.
Valid causal interpretation additionally requires identification, overlap, honest
patient-wise cross-fitting and sufficiently accurate nuisance estimates.

References:
https://doi.org/10.1111/ectj.12097
https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_cluster.html
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from group_count_sensitivity import (
    GROUP_COUNTS, GROUP_NAMES, _array_hash, _compute_group_count_sensitivity, _groups,
)


METHODS = ("baseline AIPW", "T-outcome AIPW", "R-outcome AIPW")
NORMAL_95 = 1.959963984540054


def _finite_vector(value, name, length=None):
    values = np.asarray(value, dtype=float)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or (length is not None and len(values) != length)):
        raise ValueError(f"{name} must be a nonempty aligned finite one-dimensional array.")
    return values


def aipw_scores(y, w, e, mu0, mu1):
    """Return mu1-mu0 + W(Y-mu1)/e - (1-W)(Y-mu0)/(1-e).

    Inputs must already contain the identical retained stays in identical order.
    Propensities are used exactly as supplied: no clipping, trimming, refitting or
    method-specific row exclusion occurs here. Outcome probabilities are checked,
    not silently projected. The caller owns any prespecified R reconstruction.
    """
    y = _finite_vector(y, "y")
    w, e, mu0, mu1 = (_finite_vector(value, name, len(y)) for value, name in
                       ((w, "w"), (e, "e"), (mu0, "mu0"), (mu1, "mu1")))
    if not np.isin(y, (0, 1)).all() or not np.isin(w, (0, 1)).all():
        raise ValueError("Outcomes and treatment must be observed binary values.")
    if not ((e > 0) & (e < 1)).all():
        raise ValueError("Every supplied propensity must lie strictly between zero and one.")
    if not (((mu0 >= 0) & (mu0 <= 1)).all() and ((mu1 >= 0) & (mu1 <= 1)).all()):
        raise ValueError("Outcome predictions must be probabilities in [0, 1].")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        scores = mu1 - mu0 + w * (y - mu1) / e - (1 - w) * (y - mu0) / (1 - e)
    if not np.isfinite(scores).all():
        raise ValueError("AIPW scores overflowed; the supplied propensities are numerically unstable.")
    return scores


def _patient_codes(patient_ids, n):
    patients = np.asarray(patient_ids)
    if patients.ndim != 1 or len(patients) != n or pd.isna(patients).any():
        raise ValueError("Observed patient identifiers must align with every retained stay.")
    try:
        codes, _ = pd.factorize(patients, sort=False)
    except TypeError as exc:
        raise ValueError("Patient identifiers must be scalar, hashable values.") from exc
    return codes


def _cluster_summary(scores, patient_codes):
    """CR1 intercept-only sandwich for a stay-weighted score mean."""
    mean = float(np.mean(scores))
    codes, patients = pd.factorize(patient_codes, sort=False)
    count = len(patients)
    if count < 2:
        return mean, np.nan, np.nan, np.nan, count
    # Patients with several stays contribute one summed influence, not several
    # independent influences. Stay weights remain equal in the point estimate.
    cluster_sums = np.bincount(codes, weights=scores - mean, minlength=count)
    variance = (count / (count - 1)) * float(np.dot(cluster_sums, cluster_sums)) / len(scores)**2
    se = float(np.sqrt(variance))
    return mean, se, mean - NORMAL_95 * se, mean + NORMAL_95 * se, count


def summarize_fixed_groups(ranking_tau, scores_by_method, treatment, patient_ids,
                           seed, reference_qdt=None):
    """Return (36-row table, metadata) for the unchanged 3/4/5 benefit groups.

    ``scores_by_method`` must contain exactly the three names in ``METHODS``.
    All arrays must already share the same retained cohort; no filtering occurs.
    ``reference_qdt``, when supplied, is the original descending four-group AIPW
    table with ``ate`` and its original iid ``se`` (and optional ``n``). It checks
    baseline identity only. All newly reported methods, including the baseline,
    use the patient-cluster SE rather than that historical iid SE.

    No group count, model, score direction or seed is selected from these results.
    """
    tau = _finite_vector(ranking_tau, "ranking_tau")
    treatment = _finite_vector(treatment, "treatment", len(tau))
    if not np.isin(treatment, (0, 1)).all():
        raise ValueError("Treatment must be an aligned observed binary array.")
    if not isinstance(scores_by_method, Mapping) or set(scores_by_method) != set(METHODS):
        raise ValueError(f"scores_by_method must contain exactly {METHODS}.")
    scores = {method: _finite_vector(scores_by_method[method], method, len(tau)) for method in METHODS}
    patient_codes = _patient_codes(patient_ids, len(tau))
    base, metadata = _compute_group_count_sensitivity(
        tau, scores[METHODS[0]], seed=seed, method="analytic", n_boot=2,
        treatment=treatment, reference_qdt=reference_qdt,
    )
    records = []
    for count in GROUP_COUNTS:
        for rank, indices in enumerate(_groups(tau, count, seed, "analytic"), 1):
            row = base.loc[(base.group_count == count) & (base.group_rank == rank)].iloc[0]
            common = dict(
                group_count=count, group_rank=rank, group=row["group"], n=len(indices),
                n_treated=int(row.n_treated), n_control=int(row.n_control),
                ranking_available=bool(row.ranking_available),
                flag_boundary_tie=bool(row.flag_boundary_tie),
                flag_low_support=bool(row.flag_low_support),
            )
            for method in METHODS:
                effect, se, lo, hi, patients = _cluster_summary(scores[method][indices], patient_codes[indices])
                records.append(dict(
                    **common, method=method, n_patients=patients,
                    effect=effect, se=se, ci_lo=lo, ci_hi=hi,
                    ci_available=bool(np.isfinite(se)), flag_insufficient_clusters=patients < 2,
                    quantity="mean cross-fitted AIPW score", ci_level=.95,
                    uncertainty="patient-cluster CR1 normal pointwise 95% interval",
                ))
    metadata.update(
        schema="aftreatmentpolicy.rt-aipw-inference.v1", methods=list(METHODS),
        group_counts=list(GROUP_COUNTS), model_fits=0, grouping_changes=False,
        same_retained_stays=True, n_patients=int(len(np.unique(patient_codes))),
        patient_cluster_partition_sha256=_array_hash(patient_codes),
        score_sha256={method: _array_hash(values) for method, values in scores.items()},
        weighting="equal weight per retained stay; clustering by patient",
        effect_contrast="success probability with amiodarone minus without amiodarone",
        ci_level=.95, critical_value=NORMAL_95, interval_type="pointwise normal",
        cluster_variance="G/(G-1) * sum_g(sum_i_in_g(score_i - group_mean))^2 / n_group^2",
        insufficient_cluster_rule="fewer than two patients: no SE or confidence interval",
        uncertainty_scope="Fixed trained ranker, empirical group boundaries and selected support; no refitting or support-selection uncertainty; no simultaneous adjustment.",
        inference_requirements="Independent patients, honest patient-wise cross-fitting, overlap and sufficiently accurate nuisance estimates; causal identification is additionally required.",
        support_caveat="Support selected using estimated propensity is treated as fixed; coverage for a population target with re-estimated trimming is not established by these intervals.",
        reference_check="Original baseline effects and iid SE verify group identity; displayed baseline intervals use patient-cluster SE.",
    )
    return pd.DataFrame(records), metadata


def plot_fixed_group_comparison(table, title):
    """Plot all three AIPW methods with pointwise patient-cluster 95% intervals."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 5.7), sharey=True)
    styles = {
        METHODS[0]: (-.17, "o", "#222222", "Baseline AIPW"),
        METHODS[1]: (0., "D", "#c66715", "T-outcome AIPW"),
        METHODS[2]: (.17, "s", "#2563eb", "R-outcome AIPW"),
    }
    ranking_available = bool(table.ranking_available.all())
    for count, ax in zip(GROUP_COUNTS, axes):
        ax.set_title(GROUP_NAMES[count][0])
        ax.spines[["top", "right"]].set_visible(False)
        if not ranking_available:
            ax.text(.5, .5, "No predicted heterogeneity\nBenefit ranking unavailable",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            continue
        ax.axhline(0, color=".5", linestyle=":", linewidth=1)
        for method, (offset, marker, color, label) in styles.items():
            frame = table.loc[(table.group_count == count) & (table.method == method)]
            x, mean = frame.group_rank.to_numpy() + offset, 100 * frame.effect.to_numpy()
            available = frame.ci_available.to_numpy(dtype=bool)
            if available.any():
                errors = 100 * np.vstack((frame.effect - frame.ci_lo, frame.ci_hi - frame.effect))
                ax.errorbar(x[available], mean[available], yerr=errors[:, available], fmt=marker,
                            color=color, capsize=3, label=label, markersize=5)
            if (~available).any():
                ax.plot(x[~available], mean[~available], marker=marker, linestyle="None",
                        color=color, markerfacecolor="white", label=None if available.any() else label)
        ax.set_xticks(np.arange(1, count + 1))
        ax.set_xticklabels([f"{GROUP_NAMES[count][1]}{rank}" for rank in range(1, count + 1)])
        ax.set_xlim(.5, count + .5)
        ax.set_xlabel("Fixed MIMIC benefit group (1 = highest)")
    axes[0].set_ylabel("AIPW effect (percentage points)")
    fig.suptitle(title + " - outcome-model sensitivity", fontsize=12)
    if ranking_available:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .19), ncol=3, frameon=False)
    note = ("Pointwise 95% normal intervals from patient-cluster score variation; equal weight per stay.\n"
            "Fixed trained ranker, empirical groups and selected support; no refitting or support-selection uncertainty.\n"
            "Success with amiodarone minus without amiodarone; positive = estimated benefit.")
    if table.flag_boundary_tie.any():
        note += "\nTied ranking predictions span groups."
    if table.flag_low_support.any():
        note += "\nSome groups contain fewer than 10 treated or untreated stays."
    if table.flag_insufficient_clusters.any():
        note += "\nHollow markers: fewer than two patients; no confidence interval available."
    fig.text(.5, .015, note, fontsize=8, ha="center", va="bottom")
    fig.tight_layout(rect=(0, .32, 1, .94))
    return fig, axes
