"""T-learner effects and SHAP values for the three binary endpoints."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from external_model_validation import _folds_checked, _parameters
from fold_safe_preprocessing import TrainOnlyImputer
from main_cohort_survival import historical
from paper_seed_fits import DATA, ENDPOINTS, SEEDS, ensure_reference_fits
from study_inputs import load_namespace
from t_learner import BinaryTLearner, _probability_prediction


def fit_t(settings, matrix, y, w, seed):
    pipeline = Pipeline([
        ("impute", TrainOnlyImputer(tuple(settings["mode_indices"]))),
        ("model", RandomForestClassifier(random_state=seed, **settings["t_params"])),
    ])
    return BinaryTLearner(pipeline).fit(matrix, y, w)


def held_out(settings, matrix, cohort, folds, seed, outcome_key="Y"):
    mu = np.full((2, len(matrix)), np.nan)
    for fold, (train, test) in enumerate(folds, 1):
        model = fit_t(settings, matrix[train], cohort[outcome_key][train], cohort["W"][train],
                      seed + 40000 + 100 * fold)
        for arm, pipeline in enumerate((model.model0_, model.model1_)):
            mu[arm, test] = _probability_prediction(pipeline, matrix[test])
    if not np.isfinite(mu).all() or np.any((mu < 0) | (mu > 1)):
        raise ValueError("Incomplete held-out outcome probabilities")
    return mu


def tree_shap_inputs(forest, matrix):
    # sklearn compares float32 inputs with float64 thresholds. SHAP's interventional
    # kernel rounds some thresholds to float32. Encode tree intervals by integer
    # ranks with exactly representable half-integer splits to preserve every path.
    encoded_forest = deepcopy(forest)
    cuts = [[] for _ in range(matrix.shape[1])]
    for estimator in forest.estimators_:
        tree = estimator.tree_
        for column in np.unique(tree.feature[tree.feature >= 0]):
            cuts[column].extend(tree.threshold[tree.feature == column])
    cuts = [np.unique(values) for values in cuts]
    encoded = np.column_stack([np.searchsorted(thresholds, matrix[:, j].astype(np.float32), side="left")
                               for j, thresholds in enumerate(cuts)])
    for estimator in encoded_forest.estimators_:
        tree = estimator.tree_
        for column in np.unique(tree.feature[tree.feature >= 0]):
            nodes = tree.feature == column
            tree.threshold[nodes] = np.searchsorted(cuts[column], tree.threshold[nodes]) + .5
    np.testing.assert_array_equal(forest.apply(matrix), encoded_forest.apply(encoded))
    return encoded_forest, encoded


def effect_shap(model, rows, background):
    # Both arms integrate over exactly the same raw MIMIC background stays.
    # Arm-specific imputers are feature-wise, so subtraction explains mu1(X) - mu0(X).
    contributions, baselines = [], []
    for pipeline in (model.model0_, model.model1_):
        imputer, forest = pipeline.named_steps["impute"], pipeline.named_steps["model"]
        if len(forest.classes_) == 1:
            contributions.append(np.zeros_like(rows))
            baselines.append(float(forest.classes_[0]))
            continue
        class_one = list(forest.classes_).index(1)
        exact_forest, encoded = tree_shap_inputs(forest, imputer.transform(np.vstack((background, rows))))
        explainer = shap.TreeExplainer(exact_forest, data=encoded[:len(background)].astype(float),
                                       feature_perturbation="interventional", model_output="probability")
        values = explainer.shap_values(encoded[len(background):].astype(float), check_additivity=False)
        positive = np.asarray(values)[:, :, class_one]
        base = float(explainer.expected_value[class_one])
        np.testing.assert_allclose(base + positive.sum(axis=1), _probability_prediction(pipeline, rows),
                                   rtol=0, atol=2e-6)
        contributions.append(positive)
        baselines.append(base)
    phi, base = contributions[1] - contributions[0], baselines[1] - baselines[0]
    np.testing.assert_allclose(base + phi.sum(axis=1), model.predict(rows), rtol=0, atol=2e-6)
    return phi, base


def fit_seed_set(destination, branch="hemo"):
    ns = load_namespace(DATA)
    outcome, _, offset, _ = ENDPOINTS[branch]
    miiv, aumc = ns["miiv"], ns["aumc"]
    for site in ("miiv", "aumc"):
        cohort = ns[site]
        expected = historical(site)
        ids = cohort["stay_ids"]
        np.testing.assert_array_equal(np.sort(ids), expected.index)
        for key, column in (("Y", "hemo_control"), ("Y_rhythm", "rhythm_control"), ("Y_rate", "rate_control"),
                            ("W", "treated"), ("patient_ids", "patient_id")):
            np.testing.assert_array_equal(cohort[key], expected.loc[ids, column])
    x, external = np.asarray(miiv["raw_X"]), np.asarray(ns["X_aumc_mat"])
    names = list(miiv["feature_names"])
    np.testing.assert_array_equal(external, aumc["raw_X"][:, [list(aumc["feature_names"]).index(k) for k in names]])
    background = x[np.random.default_rng(1).choice(len(x), 64, replace=False)]
    # The manuscript uses the same 220 sampled stays for every seed within an endpoint.
    sample = np.random.default_rng(1 + offset)
    i = sample.choice(len(x), size=min(220, len(x)), replace=False)
    j = sample.choice(len(external), size=min(220, len(external)), replace=False)
    rows = np.vstack([x[i], external[j]])
    cache = ensure_reference_fits(branch)
    destination.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        print(f"Fitting {branch} T-learner models and SHAP for seed {seed}", flush=True)
        with np.load(cache / f"seed_{seed:02d}.npz", allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref["mimic_ids"], miiv["stay_ids"])
            np.testing.assert_array_equal(ref["ext_ids"], aumc["stay_ids"])
            np.testing.assert_array_equal(ref["features"], names)
            labels = ref["mimic_fold"]
            np.testing.assert_array_equal(np.unique(labels), np.arange(1, 6))
            folds = _folds_checked([(np.flatnonzero(labels != k), np.flatnonzero(labels == k))
                                    for k in range(1, 6)], miiv["patient_ids"], miiv["W"])
            model_seed = seed + offset
            settings = _parameters(ns, model_seed)
            m0, m1 = held_out(settings, x, miiv, folds, model_seed, outcome)
            model = fit_t(settings, x, miiv[outcome], miiv["W"], model_seed + 40000)
            ext0, ext1 = (_probability_prediction(arm, external) for arm in (model.model0_, model.model1_))
            external_tau = ext1 - ext0
            np.testing.assert_allclose(external_tau, ref["rank"], rtol=0, atol=1e-10)
            phi, _ = effect_shap(model, rows, background)
            result = dict(mimic_tau=m1-m0, ext_tau=external_tau,
                          mimic_factual=np.where(miiv["W"], m1, m0), ext_factual=np.where(aumc["W"], ext1, ext0),
                          shap_mimic=phi[:len(i)], shap_aumc=phi[len(i):],
                          shap_x_mimic=x[i], shap_x_aumc=external[j], features=np.asarray(names),
                          shap_idx_mimic=i, shap_idx_aumc=j, mimic_fold=labels,
                          mimic_ids=miiv["stay_ids"], ext_ids=aumc["stay_ids"])
            with TemporaryDirectory(dir=destination) as tmp:
                path = Path(tmp) / f"seed_{seed:02d}.npz"
                np.savez_compressed(path, **result)
                path.replace(destination / path.name)
    return ns
