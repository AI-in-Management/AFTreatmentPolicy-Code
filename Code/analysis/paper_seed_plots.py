"""Build the manuscript figures from aligned, held-out model predictions."""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter

from current_policy_export import summarize_concordance, plot_concordance
from current_survival_export import (summarize_survival_quartiles, plot_survival_quartiles,
                                     plot_survival_distributions, plot_survival_importance)
from group_count_sensitivity import _groups, _ranking_diagnostics
from ite_histogram_style import _histogram_panels, plot_ite_histograms
from paper_figure_registry import PAPER_FIGURES
from paper_seed_fits import SEEDS, SURVIVAL_INPUT
from rt_aipw_inference import _patient_codes, _cluster_summary
from shap_feature_labels import shap_feature_label
from survival_rt_analysis import arm_aipw_scores, ipcw_time_gain


REGISTRY = {item.review_filename.split("_")[1]: item.review_filename for item in PAPER_FIGURES
            if item.asset_type != "static_artwork"}
BINARY_FIGURES = {"hemo": ("03ab", "04ab", "05a", "05b"),
                  "rhythm": ("S02ab", "S03ab", "S04a", "S04b"),
                  "rate": ("S05ab", "S06ab", "S07a", "S07b")}


def variants(branch, fixed, paths):
    """Seed one fixes the support and plot scales. The paper uses the ten-seed mean."""
    acc = {}
    one = None
    for seed in SEEDS:
        path = paths[seed]
        with np.load(path, allow_pickle=False) as data:
            if one is None:
                one = {k: data[k] for k in data.files}
                acc = {k: np.zeros_like(v, dtype=float) for k,v in one.items() if k not in fixed}
            for k in fixed:
                np.testing.assert_array_equal(data[k], one[k], err_msg=f"{branch}: {k} changed at seed {seed}")
            for k in acc:
                if not np.isfinite(data[k]).all():
                    raise ValueError(f"{branch}: nonfinite {k} at seed {seed}")
                acc[k] += data[k]
    return (one, {**{k:one[k] for k in fixed}, **{k:v/len(SEEDS) for k,v in acc.items()}})


def save_ensemble(plots, folder):
    """Use the original shared axis limits and save only the ten-seed plot."""
    single, ensemble = plots
    if single.keys() != ensemble.keys():
        raise ValueError("Missing counterpart in the seed comparison")
    for key, left in single.items():
        right = ensemble[key]
        try:
            if len(left.axes) != len(right.axes):
                raise ValueError(f"Axis count differs for {key}")
            for a, b in zip(left.axes, right.axes):
                for dimension in ("x", "y"):
                    axis = getattr(a, dimension + "axis")
                    limits = [getattr(ax, "get_" + dimension + "lim")() for ax in (a, b)]
                    bounds = [np.min(limits), np.max(limits)]
                    if axis.get_inverted():
                        bounds.reverse()
                    for ax in (a, b):
                        getattr(ax, "set_" + dimension + "lim")(bounds)
            right.savefig(folder / REGISTRY[key])
        finally:
            plt.close(left)
            plt.close(right)


def shap_figure(v, title):
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    missing_features = set()
    for ax, c, label in zip(axes, ("mimic","aumc"), ("MIMIC-IV","AUMCdb")):
        s, x = 100*v["shap_"+c], v["shap_x_"+c]
        magnitude = np.abs(s).mean(axis=0)
        ordered = np.argsort(-magnitude, kind="stable")
        rng = np.random.default_rng(1)
        for row, j in enumerate(ordered[:20][::-1]):
            values = x[:,j]
            observed = np.isfinite(values)
            low, high = np.percentile(values[observed], [5,95]) if observed.any() else (0, 1)
            color = np.clip((values[observed]-low)/max(high-low,1e-9), 0, 1)
            y = row+rng.uniform(-.24,.24,len(s))
            if (~observed).any():
                ax.scatter(s[~observed,j],y[~observed],c="0.65",s=6,linewidths=0)
                missing_features.add(v["features"][j])
            ax.scatter(s[observed,j],y[observed],c=color,cmap="viridis",vmin=0,vmax=1,
                       s=6,alpha=.75,linewidths=0)
        ax.axvline(0,color=".55",lw=.65)
        labels=[textwrap.fill(shap_feature_label(v["features"][i]), 38) for i in ordered[:20][::-1]]
        ax.set_yticks(np.arange(20),labels,fontsize=6.8)
        ax.set_xlabel("SHAP contribution to predicted benefit (pp)")
        ax.set_title(label)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(title)
    fig.subplots_adjust(left=.215,right=.985,bottom=.17,top=.91,wspace=.85)
    cax=fig.add_axes([.38,.065,.25,.018])
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap="viridis"),cax=cax,orientation="horizontal")
    bar.set_ticks([0,1],labels=["Low","High"]);bar.set_label("Feature value")
    if missing_features:
        missing_label = "Grey: baseline HR missing" if missing_features == {"hr"} else "Grey: feature value missing"
        fig.text(.68,.068,missing_label,fontsize=8)
    return fig


def quartiles(tau, effects, w, patients, seed):
    groups=list(reversed(_groups(tau,4,seed,"analytic")))
    diag=_ranking_diagnostics(tau,groups)
    codes=_patient_codes(patients,len(tau))
    frame=[]; labels=np.zeros(len(tau),int)
    for rank, idx in enumerate(groups,1):
        labels[idx]=rank
        val,se,lo,hi,n_patients=_cluster_summary(effects[idx],codes[idx])
        frame.append(dict(group=f"Q{rank}",group_rank=rank,n=len(idx),n_patients=n_patients,
                          effect=val,se=se,ci_lo=lo,ci_hi=hi,ci_available=np.isfinite(se),
                          n_treated=int(w[idx].sum()),n_control=int((1-w[idx]).sum()),
                          ranking_available=diag["ranking_available"],
                          flag_low_support=min(w[idx].sum(),(1-w[idx]).sum())<10,
                          flag_boundary_tie=bool(diag["shared_prediction_rows"][idx].any())))
    return pd.DataFrame(frame),labels


def distributions(v, edges):
    panels=_histogram_panels({"MIMIC-IV":v["mimic_tau"], "AUMCdb":v["ext_tau"]},edges)
    return plot_ite_histograms(panels)


def distribution_table(values, unit):
    rows = []
    for label, v in values.items():
        rows.append(dict(series=label, unit=unit, n=len(v), mean=np.mean(v), sd=np.std(v, ddof=1),
                         minimum=np.min(v), p05=np.quantile(v, .05), median=np.median(v),
                         p95=np.quantile(v, .95), maximum=np.max(v), fraction_positive=np.mean(v > 0)))
    return pd.DataFrame(rows)


def binary_validation_scores(predictions, keep, treatment, outcome):
    """Held-out arm-specific AIPW scores for the retained Amsterdam stays."""
    propensity, mu0, mu1 = (predictions[k][keep] for k in
                            ("reference_ps", "r_mu0", "r_mu1"))
    untreated = mu0 + (1 - treatment) * (outcome - mu0) / (1 - propensity)
    treated = mu1 + treatment * (outcome - mu1) / propensity
    return untreated, treated


def mark_survival_sensitivity(path):
    from io import BytesIO
    from pypdf import Transformation
    page=PdfReader(path).pages[0]
    width,height=float(page.mediabox.width),float(page.mediabox.height)
    fig=plt.figure(figsize=(width/72,(height+28)/72))
    fig.text(.5,11/(height+28),"Sensitivity analysis: individual seeds crossed the 5% propensity threshold.",
             ha="center",fontsize=min(8,width/61),color="#70421b")
    stream=BytesIO()
    fig.savefig(stream,format="pdf")
    plt.close(fig)
    stream.seek(0)
    writer=PdfWriter()
    marked=writer.add_page(PdfReader(stream).pages[0])
    marked.merge_transformed_page(page,Transformation().translate(0,28))
    with path.open("wb") as dest:
        writer.write(dest)


def make_survival(folder, paths, sensitivity):
    fixed = ("patient_ids", "stay_ids", "w", "time", "event", "mimic_patient_ids",
             "mimic_stay_ids", "features", "mimic_fold_id", "fold_id", "split_audit")
    data = variants("survival", fixed, paths)
    for source, prefix in (("aumc", ""), ("miiv", "mimic_")):
        raw = pd.read_csv(SURVIVAL_INPUT / f"df_{source}_survival.csv",
                          dtype={"stay_id": str, "patient_id": str}).sort_values("stay_id")
        np.testing.assert_array_equal(data[0][prefix + "stay_ids"], raw.stay_id)
        np.testing.assert_array_equal(data[0][prefix + "patient_ids"], raw.patient_id)
        if source == "aumc":
            for model_col, source_col in (("w", "treated"), ("time", "hemo_control"), ("event", "hemo_control_event")):
                np.testing.assert_allclose(data[0][model_col], raw[source_col], rtol=0, atol=1e-9)
    pooled = np.concatenate([v[k] for v in data for k in ("mimic_tau_oof", "ranking_tau")])
    bins = np.linspace(pooled.min(), pooled.max(), 26)
    plots = [{}, {}]
    for index, (v, panels) in enumerate(zip(data, plots)):
        for site in ("mimic","aumc"):
            v["importance_"+site]=np.abs(v["permutation_changes_"+site]).mean(axis=0)
        v["z"]=ipcw_time_gain(v["time"],v["event"],v["censor_g"],17.)
        a0,a1=arm_aipw_scores(v["z"],v["w"],v["propensity"],v["mu0"],v["mu1"])
        v["effect_scores"]=a1-a0
        panels["S09ab"] = plot_survival_distributions(v, bins=bins)
        panels["S10"] = plot_survival_importance(v)
        q, _ = summarize_survival_quartiles(v, seed=1)
        panels["S11b"] = plot_survival_quartiles(q)
        rates, _ = summarize_concordance(v["ranking_tau"], v["event"], v["w"], v["propensity"],
                                         v["patient_ids"], seed=12001)
        panels["S11a"], _ = plot_concordance(rates, "Hemodynamic stabilization",
                                             outcome_label="Observed hemodynamic restoration (%)")
        if index == 1:  # ten-seed summary
            distribution_table({"MIMIC-IV": v["mimic_tau_oof"], "AUMCdb": v["ranking_tau"]}, "h").to_csv(
                folder / "S09ab_distribution.csv", index=False)
            pd.DataFrame({k: v[k] for k in ("features", "importance_mimic", "importance_aumc")}).to_csv(
                folder / "S10_importance.csv", index=False)
            rates.to_csv(folder / "S11a_concordance.csv", index=False)
            if sensitivity:
                q["analysis_status"] = "Raw-propensity sensitivity; strict per-seed support rule failed"
            q.to_csv(folder / "S11b_quartiles.csv", index=False)
    save_ensemble(plots, folder)
    if sensitivity:
        mark_survival_sensitivity(folder / REGISTRY["S11b"])


def make_refutation(hemo, folder, ref):
    labels = {"T": "Randomized treatment", "y": "Randomized outcome", "X": "Added random covariates"}
    for token, key in zip(("S12a", "S12b", "S12c"), ("T", "y", "X")):
        title = f"{labels[key]} (T-learner)"
        edges=np.histogram_bin_edges(100*np.concatenate([v[key] for v in ref]+[v["mimic_tau"] for v in hemo]),bins=40)
        plots = [{}, {}]
        for v, h, panels in zip(ref, hemo, plots):
            np.testing.assert_array_equal(v["mimic_ids"],h["mimic_ids"])
            series=[{"key":label,"counts":np.histogram(x*100,bins=edges)[0]} for label,x in
                    (("observed",h["mimic_tau"]),("refutation",v[key]))]
            fig=plot_ite_histograms([dict(title=title,edges=edges,series=series)],kind="refutation")
            panels[token] = fig
        distribution_table({"Observed analysis": 100*hemo[1]["mimic_tau"], title: 100*ref[1][key]}, "pp").to_csv(
            folder / (token + "_distribution.csv"), index=False)
        save_ensemble(plots, folder)
