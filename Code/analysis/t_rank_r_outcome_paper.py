"""Build the complete manuscript bundle with T-learner effects and R-outcome AIPW."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from current_policy_export import plot_concordance, summarize_concordance
from main_cohort_survival import OUTPUT as MAIN_COHORT
from nature_r_quartile_plots import NATURE_RC, _draw
from paper_export import _corr_heatmap, _plot_overlap_pair
from paper_figure_registry import PAPER_FIGURES
from paper_seed_fits import DATA, ENDPOINTS, ROOT, SEEDS, cache_folder
from paper_seed_plots import (BINARY_FIGURES, REGISTRY, binary_validation_scores, distributions,
                             make_refutation, quartiles, save_ensemble, shap_figure, variants)
from study_inputs import load_namespace
from t_figure_models import fit_seed_set
from t_paper_refutations import fit_refutations


CACHE = ROOT / "tmp/t_rank_r_outcome"
OUT = ROOT / "output/Amiodaron_T_Ranking_R_AIPW"
ARCHIVE = "Amiodaron_Alle_Abbildungen_T_Learner_R_AIPW.zip"
REFERENCE_FIXED = ("mimic_ids", "ext_ids", "features", "mimic_fold")
FIXED = REFERENCE_FIXED + ("shap_idx_mimic", "shap_idx_aumc", "shap_x_mimic", "shap_x_aumc")


def paired(branch, folder, fixed):
    return variants(branch, fixed, paths={s:folder/f"seed_{s:02d}.npz" for s in SEEDS})


def render_endpoint(ns, branch, folder):
    outcome, _, offset, endpoint = ENDPOINTS[branch]
    dist, importance, policy, quart = BINARY_FIGURES[branch]
    fits = paired(branch, CACHE/branch, FIXED)
    source = cache_folder(branch)
    original = paired(branch, source, REFERENCE_FIXED)
    w, y, patients = (ns["aumc"][k] for k in ("W", outcome, "patient_ids"))
    lo, hi = ns["PS_COMMON_SUPPORT"]
    support = (original[0]["reference_ps"] >= lo) & (original[0]["reference_ps"] <= hi)
    edges = np.histogram_bin_edges(100*np.concatenate([v[k] for v in fits for k in ("mimic_tau","ext_tau")]),bins=40)
    panels = []
    for index, (v, ref) in enumerate(zip(fits, original)):
        for field,site in (("mimic_ids","miiv"),("ext_ids","aumc")):
            np.testing.assert_array_equal(v[field], ns[site]["stay_ids"])
            np.testing.assert_array_equal(v[field], ref[field])
        np.testing.assert_allclose(v["ext_tau"], ref["rank"], atol=1e-10, rtol=0)
        dist_fig = distributions(v, edges)
        dist_fig.suptitle(endpoint.capitalize()+" (T-learner)", y=.99, fontsize=9)
        shap = shap_figure(v, endpoint.capitalize()+" (T-learner SHAP)")
        p, tau = ref["reference_ps"][support], v["ext_tau"][support]
        if np.any((p < lo) | (p > hi)):
            raise ValueError(f"Common support differs for {branch}")
        wk, yk, pk = w[support], y[support], patients[support]
        a0,a1 = binary_validation_scores(ref, support, wk, yk)
        q,_ = quartiles(tau, a1-a0, wk, pk, 1+offset)
        rates,_ = summarize_concordance(tau, yk, wk, p, pk, seed=1+offset)
        title = endpoint.capitalize()+" (T-learner ranking)"
        pol,_ = plot_concordance(rates,title,outcome_label=endpoint.capitalize()+" (%)")
        qfig,ax = plt.subplots(figsize=(88/25.4,75/25.4))
        _draw(ax,q,title,outcome_model="R")
        qfig.subplots_adjust(left=.19,right=.96,top=.81,bottom=.27)
        panels.append({dist:dist_fig, importance:shap, policy:pol, quart:qfig})
        if index == 1:  # ten-seed summary
            rates.to_csv(folder / (policy + "_concordance.csv"), index=False)
            q.to_csv(folder / (quart + "_quartiles.csv"), index=False)
    save_ensemble(panels, folder)
    if branch == "hemo":
        ref = original[1]
        corr = pd.DataFrame({"T-learner": fits[1]["ext_tau"], "DR-learner": ref["dr"], "CF": ref["cf"]}).corr()
        if not _corr_heatmap(corr, folder / REGISTRY["S08"], "External predicted treatment-effect correlation"):
            raise ValueError("Estimator comparison unavailable")
        if not _plot_overlap_pair(ref["mimic_e"], ns["miiv"]["W"], ref["ext_e"], w, folder / REGISTRY["S01ab"]):
            raise ValueError("Unable to draw the propensity overlap plot")
    return fits


def export():
    """Collect the 22 fitted panels. The final pass adds the artwork and S13 quintiles."""
    from legacy_cohort_figure import load_counts, render as draw_selection

    ns = load_namespace(DATA)
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp, plt.rc_context(NATURE_RC):
        stage = Path(tmp)
        hemo = render_endpoint(ns, "hemo", stage)
        for branch in ("rhythm", "rate"):
            render_endpoint(ns, branch, stage)
        ref = paired("refutation", CACHE / "refutation", ("mimic_ids", "fold_T", "fold_y", "fold_X"))
        make_refutation(hemo, stage, ref)
        counts = load_counts(cache_folder("hemo") / "seed_01.npz")
        with plt.rc_context({"pdf.fonttype": 42, "text.color": "black", "lines.solid_capstyle": "projecting"}):
            draw_selection(counts, stage / REGISTRY["01"])

        with ZipFile(stage / ARCHIVE, "w", ZIP_DEFLATED) as out:
            for figure in PAPER_FIGURES:
                name = figure.review_filename
                token = name.split("_")[1]
                if figure.asset_type == "static_artwork" or token.startswith("S13"):
                    continue
                section = "Supplementary" if token.startswith("S") else "Main"
                source = MAIN_COHORT / "ten_seed_mean" if token in ("S09ab", "S10", "S11a", "S11b") else stage
                out.write(source / name, f"Amiodaron_Paper_Figures/10_Seeds/{section}/{name}")
        with ZipFile(stage / ARCHIVE) as out:
            if len(set(out.namelist())) != 22 or out.testzip() is not None:
                raise ValueError("Incomplete fitted panels")
        final = OUT / "10_Seeds"
        final.mkdir(exist_ok=True)
        for path in stage.glob("*.csv"):
            path.replace(final / path.name)
        (stage / ARCHIVE).replace(OUT / ARCHIVE)
    return OUT / ARCHIVE


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-fits",action="store_true",help="Render completed fits from this run")
    if not parser.parse_args().from_fits:
        for branch in BINARY_FIGURES:
            ns=fit_seed_set(CACHE/branch,branch)
        fit_refutations(ns,CACHE/"refutation")
    print(export(),flush=True)
