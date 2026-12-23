"""Conditional AIPW values for a frozen capacity-constrained treatment rule.

Treatment-specific scores are supplied by the verified caller. For survival,
the caller must supply censoring-adjusted scores and a factual reference in
the same time-gain units. This module never fits models or selects a policy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nature_r_quartile_plots import NATURE_RC
from policy_rule import fixed_capacity_rule
from rt_aipw_inference import _cluster_summary, _finite_vector, _patient_codes


POLICIES = (
    "Personalized rule",
    "Same-rate random policy",
    "Observed practice",
    "Personalized minus observed practice",
    "Personalized minus same-rate random",
)


def _display_settings(unit, scale):
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("A nonempty display unit is required.")
    if isinstance(scale, (bool, np.bool_)) or not np.isscalar(scale):
        raise ValueError("Display scale must be a finite positive number.")
    try:
        scale = float(scale)
    except (TypeError, ValueError) as exc:
        raise ValueError("Display scale must be a finite positive number.") from exc
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Display scale must be a finite positive number.")
    difference_unit = "percentage points" if unit in ("%", "percent") else unit
    return unit, difference_unit, scale


def summarize_aipw_policy(ranking_tau, w, patient_ids, score0, score1, practice,
                          *, outcome_name, unit, scale=100):
    """Summarize policy values and paired differences on the same full cohort.

    The random comparator independently treats at the achieved treatment rate
    of the fixed rule. Its value is the exact arm-score mixture, without random
    simulation. The factual reference is observed Y for a binary endpoint or
    the caller's censoring-adjusted factual time gain for a survival endpoint.

    Estimates remain in native score units. ``scale`` and ``unit`` describe
    display only. Confidence intervals are patient-cluster CR1 normal intervals
    conditional on the fitted models, empirical rule and retained population.
    """
    unit, difference_unit, scale = _display_settings(unit, scale)
    if not isinstance(outcome_name, str) or not outcome_name.strip():
        raise ValueError("A nonempty outcome name is required.")
    tau = _finite_vector(ranking_tau, "ranking_tau")
    w = _finite_vector(w, "w", len(tau))
    score0, score1, practice = (
        _finite_vector(value, name, len(tau)) for value, name in
        ((score0, "score0"), (score1, "score1"), (practice, "practice"))
    )
    codes = _patient_codes(patient_ids, len(tau))
    recommendation, rule_metadata = fixed_capacity_rule(tau, w)
    rate = float(recommendation.mean())
    with np.errstate(over="ignore", invalid="ignore"):
        personalized = np.where(recommendation, score1, score0)
        random_policy = rate * score1 + (1 - rate) * score0
        vectors = (
            personalized, random_policy, practice,
            personalized - practice, personalized - random_policy,
        )
    if any(not np.isfinite(vector).all() for vector in vectors):
        raise ValueError("The supplied policy scores overflowed during aggregation.")
    rows = []
    for index, (name, values) in enumerate(zip(POLICIES, vectors)):
        mean, se, lo, hi, patients = _cluster_summary(values, codes)
        difference = index >= 3
        rows.append(dict(
            policy=name, estimate=mean, se=se, ci_lo=lo, ci_hi=hi,
            n=len(tau), n_patients=patients, ci_available=bool(np.isfinite(se)),
            ci_level=.95, outcome=outcome_name,
            quantity="paired policy-value difference" if difference else "policy value",
            method="Factual reference mean" if index == 2 else "R-outcome AIPW",
            display_unit=difference_unit if difference else unit, display_scale=scale,
            uncertainty="Patient-cluster CR1 pointwise normal 95% interval",
        ))
    metadata = dict(
        schema="aftreatmentpolicy.fixed-policy-aipw.v1", **rule_metadata,
        outcome=outcome_name, display_unit=unit,
        difference_display_unit=difference_unit, display_scale=scale,
        stored_estimate_units="Native supplied score units; display scaling is not applied to the table",
        n_retained=len(tau), n_patients=int(len(np.unique(codes))),
        policy_scores="V(d)=d*score1+(1-d)*score0",
        random_policy="Independent treatment with probability equal to the fixed rule's achieved treatment fraction",
        random_treatment_fraction=rate,
        random_policy_scores="q*score1+(1-q)*score0; deterministic expectation, no simulated assignments",
        factual_reference="Supplied factual outcome in the same units as arm scores; binary Y or censoring-adjusted factual time gain",
        contrasts=list(POLICIES[3:]), paired_contrasts=True,
        weighting="Equal weight per retained stay; clustering by patient",
        ci_level=.95, interval_type="Patient-cluster CR1 pointwise normal",
        uncertainty_scope=(
            "Conditional on trained models, empirical capacity rule and retained support; "
            "excludes model refitting, capacity estimation, support selection and censor-model "
            "estimation uncertainty; no simultaneous adjustment"
        ),
        identification=(
            "Requires consistency, conditional treatment exchangeability, positivity, independent "
            "patients and sufficiently accurate patient-wise cross-fitted nuisance estimates. "
            "Censoring-adjusted inputs additionally require their stated censoring assumptions; "
            "treatment double robustness does not establish robustness to censor-model misspecification"
        ),
        interpretation="Exploratory off-policy evaluation after prior external-result inspection; not an independent confirmatory validation",
        model_fits=0, score_transformation=False, observed_concordance_means=False,
        estimates_clipped=False, confidence_limits_clipped=False,
    )
    return pd.DataFrame(rows), metadata


def plot_aipw_policy(table, title, *, unit, scale=100):
    """Plot values and paired gains, retaining out-of-range estimates and CIs."""
    import matplotlib.pyplot as plt

    unit, difference_unit, scale = _display_settings(unit, scale)
    required = {"policy", "estimate", "se", "ci_lo", "ci_hi", "ci_available",
                "display_unit", "display_scale"}
    if not isinstance(table, pd.DataFrame) or not required.issubset(table.columns):
        raise ValueError("A complete fixed-policy AIPW summary table is required.")
    if table.policy.tolist() != list(POLICIES):
        raise ValueError("The five policy-value rows must have their documented order.")
    if (not np.all(table.display_scale.to_numpy() == scale)
            or table.display_unit.tolist() != [unit] * 3 + [difference_unit] * 2):
        raise ValueError("Plot units must match the summary's declared display units.")
    estimates = _finite_vector(table.estimate, "estimate", 5)
    available = table.ci_available.to_numpy(dtype=bool)
    intervals = table[["ci_lo", "ci_hi"]].to_numpy(dtype=float)
    if (not np.isfinite(intervals[available]).all()
            or np.any(intervals[available, 0] > estimates[available])
            or np.any(intervals[available, 1] < estimates[available])):
        raise ValueError("Available confidence limits must be finite and contain the estimate.")
    with plt.rc_context(NATURE_RC):
        fig, axes = plt.subplots(2, 1, figsize=(88 / 25.4, 90 / 25.4), facecolor="white")
        fig.suptitle(title, fontsize=7, y=.98)
        fig.text(.55, .935, "R-outcome AIPW; patient-cluster 95% CI",
                 ha="center", fontsize=5.5)
        frames = (table.iloc[:3], table.iloc[3:])
        colors = (("#FC0F3F", "#166FE8", "#555555"), ("#FC0F3F", "#166FE8"))
        labels = (("Personalized\nrule", "Same-rate\nrandom", "Observed\npractice"),
                  ("Versus observed\npractice", "Versus same-rate\nrandom"))
        for index, (ax, frame, palette, tick_labels) in enumerate(zip(axes, frames, colors, labels)):
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(direction="out", width=.6, length=2.5, pad=2)
            for x, (row, color) in enumerate(zip(frame.itertuples(), palette)):
                if row.ci_available:
                    ax.errorbar(x, scale * row.estimate,
                                yerr=scale * np.array([[row.estimate - row.ci_lo], [row.ci_hi - row.estimate]]),
                                fmt="o", color=color, markersize=3.5, markeredgewidth=.6,
                                elinewidth=.8, capthick=.8, capsize=2)
                else:
                    ax.plot(x, scale * row.estimate, "o", color=color, markersize=3.5,
                            markerfacecolor="white", markeredgewidth=.8)
            ax.set_xticks(np.arange(len(frame)), tick_labels)
            ax.set_xlim(-.5, len(frame) - .5)
            ax.margins(y=.16)
            if index == 0:
                ax.set_ylabel(f"Policy value ({unit})", labelpad=3)
            else:
                ax.axhline(0, color=".5", linewidth=.6, linestyle=(0, (2, 2)), zorder=0)
                ax.set_ylabel(f"Difference\n({difference_unit})", labelpad=3)
        axes[0].set_position([.22, .60, .75, .26])
        axes[1].set_position([.22, .17, .75, .26])
        fig.text(.55, .035, "Fixed rule and models; exploratory conditional intervals",
                 ha="center", fontsize=5)
    return fig, axes
