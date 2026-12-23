"""Recalculate aggregate results and revision tables from the analysis inputs.

This submission helper connects the original notebook, fit caches and statistical
functions. It does not read manuscript numbers, export rows, or edit the paper.
The table formatting and subgroup replay implement the revision's descriptions.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import baseline_smd
from paper_export import _ci_mean, _ci_prop_positive, _cohort_macros
from paper_seed_fits import ROOT, DATA, ENDPOINTS, cache_folder


def overall_ate(ns):
    """Recreate the separate tuned AIPW models in AF_analysis.ipynb.

    The overall ATE uses one fit per fold irrespective of the ten T-learner
    seeds used for the figures. The R-learner itself is unnecessary here.
    """
    results = []
    seed = ns["MASTER_SEED"]
    for site, key, step in (("miiv", "X_miiv_imp", 2000), ("aumc", "X_aumc_own", 3000)):
        cohort = ns[site]
        x, y, w, ids = ns[key], cohort["Y"], cohort["W"], cohort["patient_ids"]
        if site == "miiv":
            folds = ns["make_stratified_kfold_indices"](
                w, K=ns["MIMIC_RLEARNER_CV_FOLDS"], seed=ns["RLEARNER_SPLIT_SEED"],
                group_ids=ids)
            splits = [(np.setdiff1d(np.arange(len(y)), test), test) for test in folds]
        else:
            halves = ns["make_stratified_two_way_split"](w, seed=seed, train_prop=.5, group_ids=ids)
            splits = [(halves["aipw"], halves["eval"]), (halves["eval"], halves["aipw"])]
        scores = np.full(len(y), np.nan)
        coverage = np.zeros(len(y), dtype=int)
        for fold, (train, test) in enumerate(splits, 1):
            if np.intersect1d(ids[train], ids[test]).size:
                raise ValueError(f"{site} has patients in both parts of fold {fold}")
            print(f"Overall ATE, {site}, fold {fold} of {len(splits)}", flush=True)
            fit = ns["fit_aipw_forest_nuisance"](
                x[train], y[train], w[train], seed=seed + step * fold,
                params=dict(ns["FOREST_PARAMS"]), group_ids=ids[train])
            pred = ns["predict_aipw_components"](fit, x[test])
            scores[test] = ns["aipw_scores_from_components"](
                pred["mu1"], pred["mu0"], pred["ps"], y[test], w[test],
                ps_trim=ns["PS_COMMON_SUPPORT"] if site == "miiv" else None)
            coverage[test] += 1
        # Use the original MIMIC common-support scores
        # and the full untrimmed AUMC vector. In the archived run all AUMC
        # scores were within the propensity cutoffs.
        if not (coverage == 1).all() or not np.isfinite(scores).any():
            raise ValueError(f"Incomplete held-out AIPW computation for {site}")
        values = scores[np.isfinite(scores)] * 100
        low, high = _ci_mean(values, seed=seed)
        results.append(dict(site=site, n=len(values), total=len(scores), ate_pp=values.mean(),
                            bootstrap_lo_pp=low, bootstrap_hi_pp=high))
    return pd.DataFrame(results)


OUTCOMES = {"hemo_control": "Hemodynamic stability", "rhythm_control": "Rhythm control",
            "rate_control": "Rate control"}
BINARY = {"treated", "sex", "mech_vent", "inotropes", *OUTCOMES}
SUBGROUP = {
    "ite": "Predicted effect (pp)", "treated": "Treated with amiodarone", "age": "Age (years)",
    "sex": "Recorded as female", "noaf_time": "Time of NOAF (h)", "hemo_time_rel_noaf": "AF duration (h)",
    "map": "MAP (mmHg)", "sbp": "SBP (mmHg)", "dbp": "DBP (mmHg)", "hr": "Heart rate (bpm)",
    "resp": "Respiratory rate (breaths/min)", "spo2": "SpO2 (%)", "wbc": "WBC (10^9/L)",
    "rbc": "RBC (10^12/L)", "norepi": "IV norepinephrine (ug/kg/min)",
    "mech_vent": "Mechanical ventilation",
}


def fraction(count, total):
    return f"{count:,.0f} ({100 * (count / total):.1f}%)"


def describe(values):
    if values.name in BINARY:
        # As in baseline_smd.py, the recorded-positive proportion uses all stays.
        return fraction(values.sum(), len(values))
    digits = 3 if values.name == "norepi" else 1
    return f"{values.mean():.{digits}f} ({values.std():.{digits}f})"


def compare(a, b):
    if a.name in BINARY:
        table = [[v.sum(), len(v) - v.sum()] for v in (a, b)]
        return stats.chi2_contingency(table, correction=True).pvalue
    return stats.ttest_ind(a.to_numpy(dtype=float), b.to_numpy(dtype=float),
                           equal_var=True, nan_policy="omit").pvalue


def baseline_tables(frames, output):
    table = {}
    for site, data in frames.items():
        for treatment, arm in [(1, "treated"), (0, "control")]:
            group = data.loc[data.treated == treatment]
            cells = {"Sample size": fraction(len(group), len(data))}
            cells.update({label: describe(group[key])
                          for key, label in {**OUTCOMES, **baseline_smd.CHARACTERISTICS}.items()})
            table[f"{site}_{arm}"] = cells
    pd.DataFrame(table).to_csv(output / "table1.csv", index_label="Characteristic")
    rows = [baseline_smd.row(label, frames["miiv"][key], frames["aumc"][key])
            for key, label in baseline_smd.CHARACTERISTICS.items()]
    rows.append(baseline_smd.row("Female among stays with known sex",
                                 frames["miiv"].sex.dropna(), frames["aumc"].sex.dropna()))
    (output / "baseline_smd_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    counts = _cohort_macros({"df_miiv": frames["miiv"], "df_aumc": frames["aumc"]})
    pd.Series(counts).to_csv(output / "cohort_summary.csv", index_label="quantity", header=["value"])


def subgroup_table(frames, fit):
    columns = {}
    for site, key in (("miiv", "mimic"), ("aumc", "ext")):
        data = frames[site].set_index("stay_id", verify_integrity=True).loc[fit[key + "_ids"]].copy()
        data["ite"] = fit[key + "_tau"] * 100
        positive = data.loc[data.ite > 0]
        nonpositive = data.loc[data.ite <= 0]
        for group, label in ((positive, "positive"), (nonpositive, "nonpositive")):
            columns[f"{site}_{label}"] = {
                "Sample size": len(group),
                **{name: describe(group[k]) for k, name in SUBGROUP.items()},
            }
        columns[f"{site}_p"] = {name: compare(positive[k], nonpositive[k]) for k, name in SUBGROUP.items()}
    return pd.DataFrame(columns)


def distribution(branch, site, values, unit):
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite effect in {branch} for {site}")
    lower, upper = _ci_mean(values)
    frac_low, frac_high = _ci_prop_positive(values)
    q25, median, q75 = np.quantile(values, [.25, .50, .75])
    return dict(endpoint=branch, site=site, unit=unit, n=len(values), mean=values.mean(),
                mean_lo=lower, mean_hi=upper, minimum=values.min(), q25=q25, median=median,
                q75=q75, maximum=values.max(), n_positive=int((values > 0).sum()),
                percent_positive=100 * np.mean(values > 0), positive_lo=100 * frac_low,
                positive_hi=100 * frac_high)


def importance_comparison(series_a, series_b):
    # Rank the two complete feature sets independently, align names for Pearson's r.
    overlap = set(series_a.nlargest(20).index) & set(series_b.nlargest(20).index)
    common = series_a.index.intersection(series_b.index)
    r, p = stats.pearsonr(series_a.loc[common], series_b.loc[common])
    return dict(first=series_a.name, second=series_b.name, shared_features=len(common),
                shared_top20=len(overlap), pearson_r=r, two_sided_p=p)


def survival_results(frames, rows):
    from paper_seed_plots import variants
    from paper_survival_overlap import audited_inputs

    paths, _ = audited_inputs()
    fixed = ("patient_ids", "stay_ids", "w", "time", "event", "mimic_patient_ids",
             "mimic_stay_ids", "features", "mimic_fold_id", "fold_id", "split_audit")
    _, fit = variants("survival", fixed, paths)
    for site, ids, key in (("miiv", "mimic_stay_ids", "mimic_tau_oof"),
                           ("aumc", "stay_ids", "ranking_tau")):
        if not np.array_equal(np.sort(fit[ids].astype(str)), np.sort(frames[site].stay_id.astype(str))):
            raise ValueError(f"Survival and binary populations differ in {site}")
        rows.append(distribution("survival", site, fit[key], "hours"))
    return pd.Series(np.abs(fit["permutation_changes_aumc"]).mean(axis=0),
                     index=fit["features"], name="AUMCdb survival prediction sensitivity (hours)")


def fitted_results(ns, frames, output):
    from current_policy_export import summarize_concordance
    from paper_seed_plots import binary_validation_scores, quartiles
    from policy_aipw import summarize_aipw_policy
    from t_rank_r_outcome_paper import CACHE, FIXED, REFERENCE_FIXED, paired

    missing = ns["MISSING_COVARIATE_REPORT"]
    missing.to_csv(output / "covariates_with_missing_values.csv", index=False)
    rows, comparisons = [], []
    survival = survival_results(frames, rows)
    for branch in ("hemo", "rhythm", "rate"):
        outcome, _, offset, label = ENDPOINTS[branch]
        _, fit = paired(branch, CACHE / branch, FIXED)
        reference = cache_folder(branch)
        first, scores = paired(branch, reference, REFERENCE_FIXED)
        for site, key in (("miiv", "mimic"), ("aumc", "ext")):
            expected = ns[site]["stay_ids"]
            if not all(np.array_equal(v[key + "_ids"], expected) for v in (fit, scores)):
                raise ValueError(f"Misaligned {branch} predictions for {site}")
            rows.append(distribution(branch, site, fit[key + "_tau"] * 100, "pp"))
        np.testing.assert_allclose(fit["ext_tau"], scores["rank"], rtol=0, atol=1e-10)
        lower, upper = ns["PS_COMMON_SUPPORT"]
        keep = (first["reference_ps"] >= lower) & (first["reference_ps"] <= upper)
        w, y, ids = (ns["aumc"][key][keep] for key in ("W", outcome, "patient_ids"))
        tau = fit["ext_tau"][keep]
        a0, a1 = binary_validation_scores(scores, keep, w, y)
        groups, _ = quartiles(tau, a1 - a0, w, ids, 1 + offset)
        groups.to_csv(output / f"{branch}_quartiles.csv", index=False)
        rates, _ = summarize_concordance(tau, y, w, scores["reference_ps"][keep], ids, seed=1 + offset)
        rates.to_csv(output / f"{branch}_concordance.csv", index=False)
        values, _ = summarize_aipw_policy(tau, w, ids, a0, a1, y, outcome_name=label, unit="%")
        delta = values.quantity.eq("paired policy-value difference")
        values.loc[delta, "two_sided_wald_p"] = 2 * stats.norm.sf(
            np.abs(values.loc[delta, "estimate"] / values.loc[delta, "se"]))
        values.to_csv(output / f"{branch}_policy_values.csv", index=False)
        importance = [pd.Series(np.abs(fit[f"shap_{key}"]).mean(axis=0) * 100,
                                index=fit["features"], name=f"{branch} {site} mean absolute SHAP (pp)")
                      for key, site in (("mimic", "MIMIC-IV"), ("aumc", "AUMCdb"))]
        pd.concat(importance, axis=1).to_csv(output / f"{branch}_importance.csv", index_label="feature")
        comparisons.append(importance_comparison(*importance))
        if branch == "hemo":
            subgroup_table(frames, fit).to_csv(output / "ite_subgroups.csv", index_label="Characteristic")
            comparisons.append(importance_comparison(importance[1], survival))
            pd.DataFrame({"T-learner": fit["ext_tau"], "DR-learner": scores["dr"],
                          "CF": scores["cf"]}).corr().to_csv(output / "S08_pearson.csv")
    pd.DataFrame(rows).to_csv(output / "effect_distributions.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "importance_comparisons.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tables-only", action="store_true", help="Cohort counts, Table 1 and SMDs only")
    mode.add_argument("--ate-only", action="store_true", help="Fit separate models for the two overall ATEs")
    mode.add_argument("--skip-ate", action="store_true", help="All results except the separate ATE model fits")
    parser.add_argument("--output", type=Path, default=ROOT / "output/revision_numbers")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not args.ate_only:
        frames = {"miiv": baseline_smd.cohort("miiv", 1318, 1287),
                  "aumc": baseline_smd.cohort("aumc", 395, 391)}
        baseline_tables(frames, output)
    if not args.tables_only:
        from study_inputs import load_namespace
        ns = load_namespace(DATA)
        if not args.ate_only:
            fitted_results(ns, frames, output)
        if not args.skip_ate:
            overall_ate(ns).to_csv(output / "overall_ate.csv", index=False)
    print(f"Aggregate results written to {output}")


if __name__ == "__main__":
    main()
