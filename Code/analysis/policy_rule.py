"""Outcome-independent capacity rule frozen before evaluation or matching."""
import numpy as np

from rt_aipw_inference import _finite_vector


def fixed_capacity_rule(ranking_tau, w):
    """Use the original cohort treatment fraction; exact ties receive control.

    The empirical threshold and decisions are fixed once on the original
    evaluation cohort. Outcomes and matched/bootstrap samples are never used.
    Inference elsewhere is conditional on this estimated capacity and threshold.
    """
    tau = _finite_vector(ranking_tau, "ranking_tau")
    treatment = _finite_vector(w, "w", len(tau))
    if not np.isin(treatment, (0, 1)).all() or not 0 < treatment.mean() < 1:
        raise ValueError("A capacity rule requires binary treatment and both arms.")
    if np.unique(tau).size < 2:
        raise ValueError("Constant predictions do not define a personalized rule.")
    capacity = float(treatment.mean())
    threshold = float(np.quantile(tau, 1 - capacity))
    recommendation = tau > threshold
    if not recommendation.any() or recommendation.all():
        raise ValueError("The threshold must define both treatment decisions.")
    return recommendation, dict(
        policy_definition="Treat above the original-cohort (1-observed treatment fraction) quantile; freeze before matching and resampling",
        threshold=threshold, threshold_tie_count=int(np.count_nonzero(tau == threshold)),
        threshold_tie_rule="Assign control without outcome-dependent or random tie breaking",
        observed_treatment_fraction=capacity,
        recommended_treatment_fraction=float(recommendation.mean()),
        n_recommended_treated=int(recommendation.sum()),
        n_recommended_control=int((~recommendation).sum()),
        threshold_reestimated_in_bootstrap=False, outcomes_used_for_policy=False,
    )
