"""Summarize and plot matched outcomes for a fixed treatment policy."""

import numpy as np
import pandas as pd

from nature_r_quartile_plots import NATURE_RC
from paper_export import _nearest_propensity_pairs
from policy_rule import fixed_capacity_rule
from rt_aipw_inference import _cluster_summary, _finite_vector, _patient_codes


def summarize_concordance(ranking_tau, y, w, propensity, patient_ids, *, seed=1, n_boot=1000,
                          ranking_model="Current MIMIC-trained T-learner predictions"):
    """Describe matched outcomes under an original-cohort frozen policy.

    Stays are sampled with replacement, then each control is paired with its
    nearest treated stay within an absolute propensity caliper of 0.01.
    Treated stays may be reused. Recommendations are fixed before resampling.
    Bars are mean bootstrap group rates; whiskers are descriptive bootstrap
    SDs, not validated standard errors or confidence intervals for matching.
    The practice reference is the exact mean of the original full cohort.
    """
    tau = _finite_vector(ranking_tau, "ranking_tau")
    y, w, propensity = [_finite_vector(value, name, len(tau)) for value, name in (
        (y, "y"), (w, "w"), (propensity, "propensity"))]
    if len(tau) < 10 or not np.isin(y, (0, 1)).all() or not np.isin(w, (0, 1)).all():
        raise ValueError("Concordance requires at least ten aligned stays with binary outcomes and treatment.")
    if not 0 < w.mean() < 1 or np.any((propensity < 0) | (propensity > 1)):
        raise ValueError("Concordance requires both treatment arms and valid propensity probabilities.")
    if (isinstance(n_boot, (bool, np.bool_)) or not isinstance(n_boot, (int, np.integer)) or n_boot < 20
            or isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("Use at least 20 bootstrap draws and a nonnegative integer seed.")
    codes = _patient_codes(patient_ids, len(tau))
    recommendation, rule_metadata = fixed_capacity_rule(tau, w)
    rng = np.random.default_rng(seed)
    means, counts, matched_practice = [], [], []
    rejected_matching, rejected_groups = 0, 0
    for _ in range(n_boot):
        boot = rng.integers(0, len(tau), len(tau))
        tau_b, w_b, y_b = tau[boot], w[boot], y[boot]
        matched = _nearest_propensity_pairs(propensity[boot], w_b)
        if len(matched) < 4:
            rejected_matching += 1
            continue
        tau_b, w_b, y_b = tau_b[matched], w_b[matched], y_b[matched]
        concordant = recommendation[boot][matched] == w_b
        if not concordant.any() or not (~concordant).any():
            rejected_groups += 1
            continue
        first, second = float(np.mean(y_b[concordant])), float(np.mean(y_b[~concordant]))
        means.append((first, second, float(np.mean(y)), first-second))
        matched_practice.append(float(np.mean(y_b)))
        counts.append((int(concordant.sum()), int((~concordant).sum()), len(matched)))
    if len(means) < max(20, n_boot // 10):
        raise ValueError("Too few valid propensity-matched concordance bootstrap resamples.")
    values, group_counts = np.asarray(means), np.asarray(counts)
    rows = []
    for column, name in enumerate(("Concordant", "Discordant", "Current practice", "Concordant minus discordant")):
        lo, hi = np.percentile(values[:, column], [2.5, 97.5])
        mean, se = float(np.mean(values[:, column])), float(np.std(values[:, column]))
        is_reference = column == 2
        if is_reference:
            mean, se, lo, hi, _ = _cluster_summary(y, codes)
        rows.append(dict(
            policy=name, estimate=mean, se=se, ci_lo=float(lo), ci_hi=float(hi),
            error_lo=mean-se, error_hi=mean+se,
            ci_level=.95 if is_reference else np.nan, ci_available=is_reference,
            n=len(tau), n_patients=int(len(np.unique(codes))),
            mean_group_entries=len(y) if is_reference else float(np.mean(group_counts[:, min(column, 2)])),
            valid_bootstrap_resamples=len(means),
            plotted_error="Reference line only" if is_reference else "Descriptive matching-bootstrap SD; not a validated SE or 95% interval",
            method="Full-cohort observed mean" if is_reference else "Observed outcome rate after propensity matching under a frozen rule",
            interval_type="Conditional patient-cluster 95% interval" if is_reference else "Descriptive 2.5th-97.5th bootstrap percentiles; coverage not established",
            quantity="observed success-rate difference" if column == 3 else "observed success rate",
        ))
    metadata = dict(
        estimand="Mean bootstrap observed outcome rates in matched concordant and discordant subgroups",
        observed_concordance_means=True, aipw_policy_values=False, outcome_model=None,
        ranking_model=ranking_model,
        matching="Each control is paired with its nearest treated stay; strict absolute caliper <0.01; treated stays may be reused",
        matching_caliper=.01, matching_with_replacement=True,
        n_input=len(tau), n_patients=int(len(np.unique(codes))),
        practice_reference="Exact observed outcome mean in the full original retained AUMC cohort, before matching",
        practice_reference_estimate=float(y.mean()),
        matched_practice_mean_diagnostic_only=float(np.mean(matched_practice)),
        mean_matched_entries=float(np.mean(group_counts[:, 2])),
        min_matched_entries=int(np.min(group_counts[:, 2])), max_matched_entries=int(np.max(group_counts[:, 2])),
        bootstrap_seed=int(seed), bootstrap_resamples=int(n_boot), valid_bootstrap_resamples=len(means),
        rejected_matching_resamples=rejected_matching, rejected_empty_group_resamples=rejected_groups,
        resampling_unit="ICU stay, as in the original paper plotting algorithm; not patient-cluster bootstrap",
        plotted_error="plus/minus one descriptive bootstrap SD; np.std(ddof=0)", plotted_ci_level=None,
        numeric_ci="Group percentile ranges are descriptive, not validated confidence intervals; full-cohort reference uses patient-cluster normal interval",
        interpretation="Descriptive observed concordance comparison, not a counterfactual AIPW policy value or a standalone causal effect",
        uncertainty_scope="Fixed models and original-cohort policy; descriptive stay bootstrap with matching, without model refitting or patient-cluster adjustment",
        model_fits=0, score_transformation=False, seed_selection=False,
    )
    metadata.update(rule_metadata)
    return pd.DataFrame(rows), metadata


def plot_concordance(table, title, outcome_label="Outcome (%)"):
    """Red/blue observed-outcome bars with descriptive matching-bootstrap SD."""
    import matplotlib.pyplot as plt

    if table.policy.tolist() != ["Concordant", "Discordant", "Current practice", "Concordant minus discordant"]:
        raise ValueError("A complete ordered observed-concordance summary is required.")
    frame = table.iloc[:2]
    with plt.rc_context(NATURE_RC):
        fig, ax = plt.subplots(figsize=(88/25.4, 75/25.4), facecolor="white")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(direction="out", width=.6, length=2.5, pad=2)
        x = np.arange(2)
        ax.bar(x, 100*frame.estimate.to_numpy(), color=["#FC0F3F", "#166FE8"], alpha=.90, width=.52)
        ax.errorbar(x, 100*frame.estimate.to_numpy(), yerr=100*frame.se.to_numpy(),
                    fmt="none", color="black", capsize=2.5, elinewidth=.8, capthick=.8)
        ax.axhline(100*float(table.iloc[2].estimate), color="grey", linewidth=.7,
                   linestyle=(0, (2, 2)), label="Current practice (full cohort)")
        ax.set_xticks(x, ["Concordant", "Discordant"])
        ax.set_xlim(-.6, 1.6)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(outcome_label)
        ax.set_title(title, pad=16)
        ax.text(.5, 1.025, "Observed outcomes (descriptive bootstrap SD)",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=6)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.20))
        fig.subplots_adjust(left=.19, right=.97, bottom=.25, top=.80)
    return fig, ax
