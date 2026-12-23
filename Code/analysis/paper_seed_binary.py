"""Binary reference fits for ranking checks, S1, S8, S13 and AIPW evaluation."""

import numpy as np

from estimator_comparison import run_matched_comparison
from paper_seed_fits import ENDPOINTS
from study_inputs import patient_fold_labels
from t_ranker import fit_mimic_t_ranker


def _evaluation(ns, outcome, offset, seed):
    cohort = ns["aumc"]
    w, y, patients = cohort["W"], cohort[outcome], cohort["patient_ids"]
    split = ns["make_stratified_two_way_split"](w, seed=1+offset, train_prop=.5, group_ids=patients)
    out = {k: np.empty(len(w)) for k in ("r_mu0", "r_mu1", "reference_ps")}
    cache = ns.setdefault("seed_panel_propensity_parameters", {})
    for number, (tr, te) in enumerate(((split["aipw"], split["eval"]), (split["eval"], split["aipw"])), 1):
        if len(np.intersect1d(patients[tr], patients[te])):
            raise ValueError("Patient overlap in binary validation.")
        rbase = 1 + offset + 30000 + 100*number
        model = ns["fit_rlearner_forest"](
            ns["X_aumc_mat"][tr], y[tr], w[tr], seed=rbase+seed-1, split_seed=rbase,
            nuisance_params=ns["FOREST_PARAMS"], tau_params=ns["RLEARNER_TAU_PARAMS"],
            group_ids=patients[tr], tune_hyperparams=False)
        r = ns["predict_rlearner_components"](model, ns["X_aumc_mat"][te])
        out["r_mu0"][te] = np.clip(r["m"]-r["ps"]*r["tau"], 0, 1)
        out["r_mu1"][te] = np.clip(r["m"]+(1-r["ps"])*r["tau"], 0, 1)
        pbase = 1+offset+(3000 if offset == 0 else 700)*number
        x = ns["X_aumc_own"]
        if pbase not in cache:
            cache[pbase], _ = ns["tune_aipw_rf_classifier_params"](
                x[tr], w[tr], pbase, ns["FOREST_PARAMS"], ns["AIPW_PROPENSITY_PARAM_DISTRIBUTIONS"],
                role="propensity", group_ids=patients[tr])
        k = ns["_safe_binary_group_cv_splits"](w[tr], patients[tr], ns["PROPENSITY_CALIBRATION_CV"])
        parts = ns["make_stratified_kfold_indices"](w[tr], K=k, seed=pbase, group_ids=patients[tr])
        propensity = ns["_make_calibrated_classifier"](
            ns["_rf_classifier"](pbase+seed-1, cache[pbase]),
            method=ns["PROPENSITY_CALIBRATION_METHOD"], cv=ns["_fold_indices_to_cv"](parts, len(tr)))
        propensity.fit(x[tr], w[tr])
        out["reference_ps"][te] = ns["_predict_binary_forest_or_mean"](propensity, x[te])
    return out


def fit_seed(ns, branch, seed):
    outcome, _, offset, _ = ENDPOINTS[branch]
    source, external = ns["miiv"], ns["aumc"]
    t = fit_mimic_t_ranker(ns, outcome_key=outcome, seed=seed+offset)
    out = dict(rank=t["tau"], mimic_ids=source["stay_ids"], ext_ids=external["stay_ids"],
               features=np.asarray(source["feature_names"], dtype=str))
    if branch == "hemo":
        # S1 and S13 use the actual held-out propensities for this endpoint.
        cv = ns["crossfit_rlearner_train_predictions"](
            ns["X_miiv_imp"], source[outcome], source["W"], np.arange(len(source["W"])),
            seed=seed, split_seed=1, n_splits=5, nuisance_params=ns["FOREST_PARAMS"],
            tau_params=ns["RLEARNER_TAU_PARAMS"], tune_hyperparams=False, group_ids=source["patient_ids"])
        model = cv["full_model"]
        r = ns["predict_rlearner_components"](model, ns["X_aumc_mat"])
        out.update(mimic_fold=cv["fold_id"], mimic_e=cv["oof_ps"], ext_e=r["ps"])
        context = dict(ns, MASTER_SEED=seed, RLEARNER_SPLIT_SEED=1,
                       rlearner_full=model, tau_aumc_rank_all=r["tau"])
        out["dr"], out["cf"] = run_matched_comparison(context)
        del cv
    else:
        # Rhythm and rate only need the MIMIC fold assignments for the T-learner.
        out["mimic_fold"] = patient_fold_labels(ns, source["W"], count=5, seed=1+offset)
    out.update(_evaluation(ns, outcome, offset, seed))
    return out
