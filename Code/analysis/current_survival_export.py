"""Summarize survival quartiles and draw the manuscript's survival panels."""

import textwrap

import numpy as np
import pandas as pd

from group_count_sensitivity import _groups, _ranking_diagnostics
from rt_aipw_inference import _cluster_summary, _finite_vector, _patient_codes


SURVIVAL_PREDICTOR_LABELS = {
    "inr_pt": "International normalized ratio (INR)",
    "crea": "Creatinine",
    "noaf_time": "Time to new-onset atrial fibrillation",
    "wbc": "White blood cell count",
    "egcs": "Glasgow Coma Scale: eye-opening score",
    "hct": "Hematocrit",
    "hr": "Heart rate",
    "ptt": "Partial thromboplastin time",
    "plt": "Platelet count",
    "bun": "Blood urea nitrogen",
    "temp": "Body temperature",
    "norepi": "Norepinephrine infusion rate",
    "nacl": "0.9% sodium chloride volume (prior 4 h)",
    "supp": "Dietary supplements (prior 24 h)",
    "ph": "Blood pH",
    "mcv": "Mean corpuscular volume",
    "map": "Mean arterial pressure",
    "sbp": "Systolic blood pressure",
    "dbp": "Diastolic blood pressure",
    "mch": "Mean corpuscular hemoglobin",
}


def summarize_survival_quartiles(arrays, seed=1):
    """Fix membership from T predictions, never from evaluated effects."""
    tau = _finite_vector(arrays["ranking_tau"], "ranking_tau")
    scores = _finite_vector(arrays["effect_scores"], "effect_scores", len(tau))
    w = _finite_vector(arrays["w"], "w", len(tau))
    if not np.isin(w, [0, 1]).all() or len(tau) < 8:
        raise ValueError("Survival quartiles require aligned binary treatment and at least eight stays.")
    codes = _patient_codes(arrays["patient_ids"], len(tau))
    groups = list(reversed(_groups(tau, 4, seed, "analytic")))
    diagnostic = _ranking_diagnostics(tau, groups)
    if not diagnostic["ranking_available"]:
        raise ValueError("Constant survival predictions cannot define benefit quartiles.")
    records, labels = [], np.empty(len(tau), dtype=int)
    for rank, indices in enumerate(groups, 1):
        labels[indices] = rank
        effect, se, lo, hi, patients = _cluster_summary(scores[indices], codes[indices])
        treated = int(w[indices].sum())
        records.append(dict(
            group=f"Q{rank}", group_rank=rank, n=len(indices), n_patients=patients,
            n_treated=treated, n_control=len(indices)-treated,
            predicted_effect=float(np.mean(tau[indices])), effect=effect,
            se=se, ci_lo=lo, ci_hi=hi, ci_level=.95,
            ci_available=bool(np.isfinite(se)),
            flag_boundary_tie=bool(diagnostic["shared_prediction_rows"][indices].any()),
            flag_low_support=treated < 10 or len(indices)-treated < 10,
            unit="hours", method="IPCW + R-outcome treatment AIPW",
        ))
    return pd.DataFrame(records), labels


def _points(ax, frame, x, column):
    valid = frame.ci_available.to_numpy(dtype=bool)
    values = frame[column].to_numpy()
    if valid.any():
        errors = np.vstack((values-frame.ci_lo, frame.ci_hi-values))
        ax.errorbar(np.asarray(x)[valid], values[valid], yerr=errors[:, valid], fmt="o",
                    color="black", markersize=3.4, markeredgewidth=.6,
                    elinewidth=.75, capthick=.75, capsize=2)
    if (~valid).any():
        ax.plot(np.asarray(x)[~valid], values[~valid], "o", color="black",
                markerfacecolor="white", markersize=3.4)


def _small_panel(title, subtitle):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(88/25.4, 75/25.4))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", width=.6, length=2.5, pad=2)
    ax.set_title(title, pad=16)
    ax.text(.5, 1.025, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=6)
    fig.subplots_adjust(left=.20, right=.97, bottom=.28, top=.80)
    return fig, ax


def plot_survival_quartiles(table):
    fig, ax = _small_panel("Hemodynamic stabilization", "IPCW + R-outcome AIPW (conditional 95% CI)")
    _points(ax, table, table.group_rank.to_numpy(), "effect")
    ax.axhline(0, color=".45", linewidth=.5, linestyle=(0, (2, 2)))
    ax.set_xticks([1, 2, 3, 4], ["Q1", "Q2", "Q3", "Q4"])
    ax.set_xlim(.5, 4.5)
    ax.set_ylabel("Treatment benefit: RMST difference (h)")
    ax.set_xlabel("Predicted-benefit quartile\nQ1 lowest; Q4 highest", fontsize=6)
    if table.flag_low_support.any():
        ax.text(.5, -.34, "Sparse treatment arm in some quartiles", transform=ax.transAxes,
                ha="center", va="top", fontsize=5)
    return fig


def plot_survival_distributions(arrays, bins=None):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(180/25.4, 75/25.4), sharex=True, sharey=True)
    values = [arrays["mimic_tau_oof"], arrays["ranking_tau"]]
    if bins is None:
        bins = np.linspace(min(np.min(x) for x in values), max(np.max(x) for x in values), 26)
    for label, ax, val, title in zip("ab", axes, values, ["MIMIC-IV: out-of-fold", "AUMCdb: transported"]):
        # Overlay sign-specific contributions using the same bins and full-sample normalization.
        counts, edges = np.histogram(val, bins=bins)
        negative, _ = np.histogram(np.asarray(val)[np.asarray(val) < 0], bins=bins)
        widths = np.diff(edges)
        scale = counts.sum() * widths
        ax.bar(edges[:-1], negative / scale, width=widths, align="edge",
               color=(1., .6, .6, .5), edgecolor="black", linewidth=.5,
               label="Predicted benefit < 0")
        ax.bar(edges[:-1], (counts - negative) / scale,
               width=widths, align="edge", color=(.6, .8, 1., .5), edgecolor="black", linewidth=.5,
               label="Predicted benefit ≥ 0")
        ax.axvline(0, color=".5", linestyle=(0, (2, 2)), linewidth=.5)
        ax.set_title(title)
        ax.set_xlabel("T-predicted RMST benefit (h)")
        ax.legend(loc="upper right", fontsize=5.5, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(-.08, 1.08, label, transform=ax.transAxes, fontweight="bold")
    axes[0].set_ylabel("Density")
    fig.subplots_adjust(left=.09, right=.98, bottom=.22, top=.83, wspace=.18)
    return fig


def plot_survival_importance(arrays):
    """Describe prediction sensitivity, not causal effects of covariates."""
    import matplotlib.pyplot as plt
    features = np.asarray(arrays["features"]).astype(str)
    left, right = [np.asarray(arrays[key], float) for key in ("importance_mimic", "importance_aumc")]
    if len(left) != len(features) or len(right) != len(features):
        raise ValueError("Feature reliance is not aligned with the survival feature schema.")
    order = np.argsort(left, kind="stable")[-20:]
    fig, axes = plt.subplots(1, 2, figsize=(180/25.4, 130/25.4), sharey=True, sharex=True)
    y = np.arange(len(order))
    names = [textwrap.fill(SURVIVAL_PREDICTOR_LABELS.get(name, name.replace("_", " ").capitalize()),
                           width=44) for name in features[order]]
    for ax, values, title in zip(axes, (left, right), ("MIMIC-IV", "AUMCdb")):
        ax.barh(y, values[order], color="#808080", height=.65)
        ax.set_title(title)
        ax.set_yticks(y, names, fontsize=6.5)
        ax.set_xlabel("Prediction sensitivity (h)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("MIMIC-trained T-learner: prediction sensitivity", y=.98, fontsize=7)
    fig.subplots_adjust(left=.34, right=.98, bottom=.12, top=.90, wspace=.18)
    return fig
