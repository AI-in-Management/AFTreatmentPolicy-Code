"""Fit and publish the 17-hour survival analysis in the exact Figure 1 population."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

import cohort_tables as rebuild
import survival_rt_analysis as rt
from legacy_cohort_counts import verified_flow
from paper_seed_fits import ROOT, DATA, FixedFoldSurvival, SEEDS, SURVIVAL_INPUT as INPUT


WORK = INPUT.parent
OUTPUT = ROOT / "output/Amiodaron_Survival_Hauptkohorte"
REQUIRED = ["treated", "hemo_control", "rhythm_control", "rate_control"]
BASELINES = ["map_baseline", "dobu_baseline", "dopa_baseline", "norepi_baseline", "epi_baseline", "milri_baseline"]
KEYS = ["noaf_time", "hemo_time", "treated", "los", *BASELINES]
EVENT = ["hemo_control", "hemo_control_event"]


def historical(site):
    source = DATA / f"df_{site}_main_with_ids.parquet"
    reference = verified_flow(site, source)
    ids = pd.read_parquet(source, columns=["stay_id", "patient_id"]).set_index("stay_id", verify_integrity=True)
    # The binary notebook takes clinical values at original parquet precision. The second file supplies IDs.
    df = pd.read_parquet(DATA / f"df_{site}_main.parquet").join(ids, how="left", validate="one_to_one")
    if df.patient_id.isna().any():
        raise ValueError("Missing patient ID")
    df = df.dropna(subset=REQUIRED).sort_index()
    if len(df) != reference["stages"]["complete"]:
        raise ValueError(f"Figure 1 count differs for {site}")
    return df


def build(site):
    sys.path.insert(0, str(rebuild.PREPROCESSING_DIR))
    import load_concepts
    from preprocessing_helper import get_outcomes

    frame = historical(site)
    cfg = yaml.safe_load((ROOT / "Code/config/config.yaml").read_text())["preprocessing"]
    args = {k: cfg[k] for k in inspect.signature(get_outcomes).parameters if k in cfg}
    args.update(control_type="survival", verbose=False, ref_col="hemo_time")
    concepts = json.loads((rebuild.PREPROCESSING_DIR / "concept-dict-python.json").read_text())
    selection = frame.loc[:, KEYS]
    output = []
    for ids in np.array_split(frame.index, 2):
        # Include the same source concepts as the existing survival pipeline, retaining its measurement clock.
        with rebuild.memory_bounded_concept_reads(concepts, {site: ids}):
            raw = load_concepts.load_concept(site, stay_ids=list(ids),
                    concepts=["amio_iv", "hry", "hr", "death", "map", "norepi", "epi", "dobu", "dopa", "milri", "cv", "na"],
                    aumc_care_type=cfg["aumc_care_type"], time_upper_bound=cfg["time_upper_bound"])
            raw = raw.loc[raw.index.get_level_values("stay_id").isin(ids)].join(selection[["los"]], how="left")
            outcomes = get_outcomes(raw, selection.loc[ids].copy(), source=site, **args)
        if isinstance(outcomes.index, pd.MultiIndex):
            outcomes = outcomes.droplevel("time")
        output.append(outcomes[EVENT])
    endpoints = pd.concat(output).sort_index()
    pd.testing.assert_index_equal(endpoints.index, frame.index)
    covs = list(dict.fromkeys(["patient_id", "adm", *rt.BASE_FEATURES, *KEYS]))
    merged = frame[covs].join(endpoints, validate="one_to_one")
    limit = np.minimum(17., merged.los - merged.hemo_time)
    times, event = merged.hemo_control, merged.hemo_control_event
    if not event.isin([0, 1]).all() or not np.isfinite(times).all() or (times < 0).any() or (times > limit + 1e-8).any():
        raise ValueError(f"Invalid event time in {site}")
    np.testing.assert_allclose(times[event == 0], limit[event == 0], atol=1e-8, rtol=0)
    # Cross-check against an independently built event file only when time zero and clinical baselines coincide.
    comparison = ROOT / f"Code/analysis/output/paper_inputs_no_hr/df_{site}_survival.csv"
    if not comparison.exists():
        comparison = DATA / comparison.name
    available = pd.read_csv(comparison).set_index("stay_id")
    common = merged.index.intersection(available.index)
    matched = np.ones(len(common), dtype=bool)
    for key in KEYS:
        matched &= np.isclose(merged.loc[common,key], available.loc[common,key], atol=1e-9, rtol=0, equal_nan=True)
    check = common[matched]
    if not len(check):
        raise ValueError("No comparable source events")
    np.testing.assert_allclose(merged.loc[check, EVENT], available.loc[check, EVENT], rtol=0, atol=1e-8)
    INPUT.mkdir(parents=True, exist_ok=True)
    path = INPUT / f"df_{site}_survival.csv"
    with TemporaryDirectory(dir=INPUT) as temp:
        staged = Path(temp) / path.name
        merged.to_csv(staged)
        validated = rt._read_cohort(staged, FixedFoldSurvival(), restrict_baseline_hr=False)
        np.testing.assert_array_equal(validated["ids"], sorted(frame.index.astype(str)))
        staged.replace(path)
    report = dict(stays=len(merged), patients=int(merged.patient_id.nunique()), treated=int(merged.treated.sum()),
                  events=int(event.sum()), early_censoring=int(((event==0)&(times<17-1e-8)).sum()),
                  administratively_censored=int(((event==0)&(times>=17-1e-8)).sum()),
                  matched_reference_events=len(check), reference_events_file=comparison.relative_to(ROOT).as_posix(),
                  hr_at_most_110=int((merged.hr<=110).sum()),
                  hr_missing=int(merged.hr.isna().sum()), input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (INPUT / f"{site}.json").write_text(json.dumps(report, indent=2))
    print(site, report, flush=True)


def validate_inputs():
    reports = {}
    for site in ("miiv", "aumc"):
        reference = historical(site)
        path = INPUT / f"df_{site}_survival.csv"
        report = json.loads((INPUT / f"{site}.json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["input_sha256"]:
            raise ValueError(f"Changed survival input for {site}")
        df = pd.read_csv(path).set_index("stay_id", verify_integrity=True)
        pd.testing.assert_index_equal(df.index, reference.index)
        np.testing.assert_array_equal(df.adm.fillna(""), reference.adm.fillna(""))
        numeric = ["patient_id", *rt.BASE_FEATURES, "treated", "hemo_time"]
        pd.testing.assert_frame_equal(df[numeric], reference[numeric], check_dtype=False, atol=1e-9, rtol=0)
        reports[site] = report
    return reports


def fit_all():
    from paper_survival_overlap import prepare
    validate_inputs()
    branch = Path(inspect.getfile(prepare))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="2", TEMP=str(WORK), TMP=str(WORK), MPLBACKEND="Agg")
    if os.name == "nt" and not env.get("RSCRIPT"):
        r_versions = sorted((Path(sys.base_prefix).parents[1] / "R").glob("R-*/bin/x64/Rscript.exe"))
        if r_versions:
            env["RSCRIPT"] = str(r_versions[-1])
    def fit(pair):
        log = WORK / f"fit_{pair[0]:02}.log"
        with log.open("w") as fh:
            subprocess.run([sys.executable, "-u", str(branch),
                            "--seeds", *map(str, pair)], env=env, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, check=True)
        print(f"Completed seeds {pair}", flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fit, [SEEDS[i:i+2] for i in range(0,len(SEEDS),2)]))


def render():
    """Publish the four survival panels and the input and support audit."""
    import matplotlib.pyplot as plt
    from nature_r_quartile_plots import NATURE_RC
    from paper_seed_plots import REGISTRY, make_survival
    from paper_survival_overlap import audited_inputs
    from pypdf import PdfReader

    reports = validate_inputs()
    paths, overlap = audited_inputs()
    expected = {key: sorted(historical(site).index.astype(str))
                for site, key in (("miiv", "mimic_stay_ids"), ("aumc", "stay_ids"))}
    for path in paths.values():
        with np.load(path, allow_pickle=False) as fitted:
            for key, ids in expected.items():
                np.testing.assert_array_equal(fitted[key], ids)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as scratch:
        stage = Path(scratch)
        folder = stage / "ten_seed_mean"
        folder.mkdir()
        overlap.to_csv(stage / "survival_propensity_overlap.csv", index=False)
        exceptions = overlap.loc[(overlap.below + overlap.above) > 0]
        with plt.rc_context(NATURE_RC):
            make_survival(folder, paths, not exceptions.empty)
        dist = pd.read_csv(folder / "S09ab_distribution.csv")
        if list(dist.n) != [reports["miiv"]["stays"], reports["aumc"]["stays"]]:
            raise ValueError("Survival distribution counts differ from Figure 1")
        groups = pd.read_csv(folder / "S11b_quartiles.csv")
        if len(groups) != 4 or groups.n.sum() != reports["aumc"]["stays"]:
            raise ValueError("Incomplete external validation quartiles")
        for token in ("S09ab", "S10", "S11a", "S11b"):
            if len(PdfReader(folder / REGISTRY[token]).pages) != 1:
                raise ValueError(f"Incomplete survival panel {token}")
        report = dict(cohort="same complete-outcome stays as main Figure 1", cohorts=reports,
                      horizon_hours=FixedFoldSurvival().horizon, seeds=list(paths),
                      strict_overlap_exceptions=exceptions.to_dict("records"))
        (stage / "survival_report.json").write_text(json.dumps(report, indent=2))
        (OUTPUT / folder.name).mkdir(exist_ok=True)
        for file in stage.rglob("*"):
            if file.is_file():
                file.replace(OUTPUT / file.relative_to(stage))
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("miiv", "aumc", "fit", "render", "all"))
    step = parser.parse_args().step
    if step == "all":
        for site in ("miiv", "aumc"):
            build(site)
    elif step in ("miiv", "aumc"):
        build(step)
    if step in ("fit", "all"):
        fit_all()
    if step in ("render", "all"):
        render()
