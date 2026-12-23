"""Recreate the four revision calibration plots from the ten fitted seeds.

Use equal-count quintiles of the mean prediction within each panel. Compute
95% intervals from 1,000 patient-level bootstrap draws with fixed boundaries.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


# S13a,b use the propensity model and S13c,d the factual T-learner.
PANELS = [
    ("a", "miiv", "treatment", "mimic_e", "treated"),
    ("b", "aumc", "treatment", "ext_e", "treated"),
    ("c", "miiv", "outcome", "mimic_factual", "hemo_control"),
    ("d", "aumc", "outcome", "ext_factual", "hemo_control"),
]


def panel_data(panel, folder, fits):
    letter, site, kind, key, outcome = panel
    cohort = pd.read_parquet(folder / f"df_{site}_main.parquet")
    people = pd.read_parquet(folder / f"df_{site}_main_with_ids.parquet", columns=["stay_id", "patient_id"])
    cohort = cohort.join(people.set_index("stay_id"), validate="one_to_one").dropna(
        subset=["treated", "hemo_control", "rhythm_control", "rate_control"]
    )
    scores = []
    for seed in range(1, 11):
        with np.load(fits / f"seed_{seed:02d}.npz", allow_pickle=False) as fit:
            ids = fit[key.split("_")[0] + "_ids"]
            if seed == 1:
                if not np.array_equal(np.sort(ids), np.sort(cohort.index)):
                    raise ValueError(f"{site}: cohort does not match the fitted stays")
                first_ids = ids.copy()
                cohort = cohort.loc[ids]
            if not np.array_equal(ids, first_ids):
                raise ValueError(f"{site}: inconsistent stay order across fits")
            score = fit[key]
            if score.shape != ids.shape or not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
                raise ValueError(f"{site}: invalid {key} probabilities for seed {seed}")
            scores.append(score)
    predicted = np.mean(scores, axis=0)
    observed = cohort[outcome].to_numpy(dtype=float)
    assert np.isfinite(predicted).all() and ((0 <= predicted) & (predicted <= 1)).all()
    assert np.isin(observed, [0, 1]).all() and cohort.patient_id.notna().all()
    bins = np.asarray(pd.qcut(predicted, 5, labels=False))
    counts = np.bincount(bins, minlength=5)
    events = np.bincount(bins, weights=observed, minlength=5)
    means = np.bincount(bins, weights=predicted, minlength=5) / counts
    rates = events / counts
    assert counts.max() - counts.min() <= 1 and counts.sum() == len(cohort)
    assert np.all(np.diff(means) > 0)
    np.testing.assert_allclose(np.average(means, weights=counts), predicted.mean())
    assert events.sum() == observed.sum()

    # Fixed prediction quintiles; resample people with all of their stays together.
    patient, unique_people = pd.factorize(cohort.patient_id)
    by_patient = np.zeros((len(unique_people), 5), dtype=int)
    events_by_patient = np.zeros_like(by_patient)
    np.add.at(by_patient, (patient, bins), 1)
    np.add.at(events_by_patient, (patient, bins), observed.astype(int))
    rng = np.random.default_rng(1)
    draws = []
    for _ in range(20):
        ids = rng.integers(len(unique_people), size=(50, len(unique_people)))
        totals = by_patient[ids].sum(axis=1)
        assert (totals > 0).all()
        draws.extend(events_by_patient[ids].sum(axis=1) / totals)
    lower, upper = np.quantile(draws, [.025, .975], axis=0)
    assert np.all(lower <= rates) and np.all(upper >= rates)
    return dict(letter=letter, site=site, kind=kind,
                n=len(cohort), n_patients=len(unique_people), counts=counts, events=events.astype(int),
                means=means, rates=rates, lower=lower, upper=upper)


def draw(frame, data):
    treatment = data["kind"] == "treatment"
    title = "Amiodarone treatment" if treatment else "Hemodynamic stabilization"
    site = "MIMIC-IV" if data["site"] == "miiv" else "AmsterdamUMCdb"
    frame.text(.12, .95, f"S13{data['letter']}   {title}", weight="bold", fontsize=12, color="#181d22")
    frame.text(.12, .895, f"{site}  ·  {data['n']:,} ICU stays  ·  {data['n_patients']:,} patients",
               fontsize=9.4, color="#43505a")
    ax = frame.add_axes([.16, .305, .79, .51])
    right = .15 if treatment else .40
    ax.plot([0, right], [0, right], color="#888e94", lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax.errorbar(data["means"], data["rates"],
                yerr=[data["rates"] - data["lower"], data["upper"] - data["rates"]],
                fmt="o-", color="#175c84", ecolor="#4684a5", lw=1.25, elinewidth=1.25,
                markersize=5, capsize=3.1, zorder=3)
    ax.set(xlim=(0, right), ylim=(0, .57), xlabel="Mean predicted probability",
           ylabel="Observed proportion", xticks=np.linspace(0, right, 4 if treatment else 5),
           yticks=np.arange(0, .56, .1))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(labelsize=8, length=3, color="#78848a")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linewidth=.55, color="#e1e5e8")
    for name in ("left", "bottom"):
        ax.spines[name].set_color("#849096")
        ax.spines[name].set_linewidth(.7)
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)

    rows = [("Quintile", [f"Q{i}" for i in range(1, 6)]),
            ("ICU stays", data["counts"]),
            ("Treated" if treatment else "Stabilized", data["events"])]
    for row, (name, values) in enumerate(rows):
        y = .155 - row * .045
        frame.text(.12, y, name, fontsize=8.4, weight="bold" if row == 0 else "normal")
        for x, v in zip(np.linspace(.38, .91, 5), values):
            frame.text(x, y, str(v), ha="center", fontsize=8.4, weight="bold" if row == 0 else "normal")


def render_calibration(data, r_fits, t_fits, paths, summary):
    """Write intermediate Matplotlib PDFs and an aggregate quintile table."""
    rows = []
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.labelsize": 9}):
        for panel in PANELS:
            token = "S13" + panel[0]
            fits = r_fits if panel[2] == "treatment" else t_fits
            result = panel_data(panel, data, fits)
            fig = plt.figure(figsize=(4.95, 5.24))
            try:
                grid = fig.add_gridspec(2, 1, height_ratios=(1, .077), hspace=.01)
                draw(fig.add_subfigure(grid[0]), result)
                fig.savefig(paths[token])
            finally:
                plt.close(fig)
            for i in range(5):
                rows.append(dict(
                    panel=token, cohort=result["site"], model=result["kind"], quintile=i + 1,
                    stays=result["counts"][i], events=result["events"][i],
                    predicted=result["means"][i], observed=result["rates"][i],
                    lower_95=result["lower"][i], upper_95=result["upper"][i],
                ))
    pd.DataFrame(rows).to_csv(summary, index=False)
