"""Replay the historical ICU eligibility criteria for Figure 1 and verify stay membership."""
import argparse
import ast
import inspect
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml

import cohort_tables as rebuild

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).with_name("legacy_cohort_flow_counts.json")
LOCAL_AUDIT = ROOT / "tmp/cohort_audit/legacy_cohort_flow_counts.json"
HISTORICAL = "Code/preprocessing/historical/preprocessing.py"
STAGES = ("prev_arr", "hemo_instability", "af_at_hemo_instability",
          "amio_before_inbetween", "cv_inbetween")


def verified_flow(site, source):
    """Always use the manuscript counts. Accept a locally audited serialization."""
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))[site]
    digest = rebuild.sha256(source)
    if digest == reference["model_input_sha256"]:
        return reference
    expected = dict(reference, model_input_sha256=digest)
    if LOCAL_AUDIT.is_file():
        local = json.loads(LOCAL_AUDIT.read_text(encoding="utf-8"))
        if local.get(site) == expected:
            return expected
    raise ValueError(f"{site}: unverified Figure 1 input. Run python Code/run_revision.py audit.")


def total_stays(site):
    table, id_col = ("icustays", "stay_id") if site == "miiv" else ("admissions", "admissionid")
    ids = pd.read_parquet(ROOT / f"data/{site}/reduced/{table}.parquet", columns=[id_col])[id_col]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("Source admission IDs are missing or duplicated")
    return len(ids)


def select_function(destination):
    source = (ROOT / "Code/preprocessing/historical/preprocessing.py").read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    select = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "select_patients")
    # Only redirect the historic writer. Clinical expressions come from the bundled historical source.
    def output_file(filename, mode):
        return (destination / Path(filename).name).open(mode)
    ns = dict(np=np, pd=pd, json=json, open=output_file)
    exec(compile(ast.Module(body=[select], type_ignores=[]), HISTORICAL, "exec"), ns)
    return ns["select_patients"]


def audit(site, work):
    sys.path.insert(0, str(rebuild.PREPROCESSING_DIR))
    import preprocessing as prep
    import load_concepts
    config = yaml.safe_load((ROOT / "Code/config/config.yaml").read_text())
    args = dict(config["preprocessing"], treatments=config["treatments"]["all"], file_ending="main", verbose=True)
    options = {k: args[k] for k in inspect.signature(prep.load_eligible_population).parameters if k in args}
    concepts = json.loads((rebuild.PREPROCESSING_DIR / "concept-dict-python.json").read_text())
    work = work / site
    work.mkdir(parents=True, exist_ok=True)
    with rebuild.memory_bounded_concept_reads(concepts, {}):
        rhythm = load_concepts.load_concept(site, concepts=["hry"], aumc_care_type=args["aumc_care_type"],
                                            time_upper_bound=args["time_upper_bound"])
    admissions = prep.read_data("adm_info_" + site).set_index("stay_id")
    if not admissions.index.is_unique:
        raise ValueError("Duplicate source stays")
    ids, first = rebuild.original_noaf_prerequisite(rhythm, admissions, site, args["time_wo_af"])
    counts = dict(all=total_stays(site), af=first["n_stays_with_in_icu_af"], noaf=len(ids))
    counts.update({k: 0 for k in STAGES})
    del rhythm
    frames = []
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        prep.select_patients = select_function(Path(temporary))
        for i, part in enumerate(np.array_split(np.sort(ids), int(np.ceil(len(ids) / (1150 if site == "miiv" else 500))))):
            print(f"Eligibility {site}, batch {i+1}", flush=True)
            with rebuild.memory_bounded_concept_reads(concepts, {site: part}):
                _, selected, _ = prep.load_eligible_population(site, **options)
            frames.append(selected[["noaf_time", "hemo_time", "treated"]].copy())
            stage = json.loads((Path(temporary) / f"exclusion_dict_{site}_main.json").read_text())
            if stage["noaf"]["included"] != len(part) or len(selected) != stage["cv_inbetween"]["included"]:
                raise ValueError("Incomplete batch")
            for key in STAGES:
                counts[key] += stage[key]["included"]
    chosen = pd.concat(frames).sort_index()
    raw = ROOT / f"data/final/amio/df_{site}_main_with_ids.parquet"
    digest = rebuild.sha256(raw)
    legacy = pd.read_parquet(raw).set_index("stay_id").sort_index()
    kept = legacy.dropna(subset=["treated", "hemo_control", "rhythm_control", "rate_control"])
    common = chosen.index.intersection(legacy.index)
    comparison = {k: int(np.isclose(chosen.loc[common,k], legacy.loc[common,k],
                                    rtol=0, atol=1e-8, equal_nan=True).sum()) for k in chosen}
    pd.testing.assert_index_equal(chosen.index, legacy.index)
    if min(comparison.values()) != len(legacy):
        raise ValueError("Treatment or index time differs from the model input")
    record = dict(stages=counts, input_stays=len(legacy), complete=len(kept), matched_stays=len(common),
                  matches=comparison, historical_source=HISTORICAL, model_input_sha256=digest)
    (work / "comparison.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(record, flush=True)


def finalize(work):
    original = json.loads(REFERENCE.read_text(encoding="utf-8"))
    result = {}
    for site in ("miiv", "aumc"):
        audit = json.loads((work / site / "comparison.json").read_text())
        raw = ROOT / f"data/final/amio/df_{site}_main_with_ids.parquet"
        digest = rebuild.sha256(raw)
        if audit.get("model_input_sha256") != digest:
            raise ValueError(f"{site}: model input changed since eligibility audit. Repeat the audit.")
        inputs = pd.read_parquet(raw)
        expected = len(inputs)
        stages = audit["stages"]
        if not (audit["input_stays"] == expected == stages["cv_inbetween"] == audit["matched_stays"]
                and all(n == expected for n in audit["matches"].values())
                and inputs.stay_id.is_unique):
            raise ValueError(f"Historical selection differs from the fitted input in {site}")
        stages["all"] = total_stays(site)
        stages["complete"] = len(inputs.dropna(subset=["treated", "hemo_control", "rhythm_control", "rate_control"]))
        if stages["complete"] != audit["complete"]:
            raise ValueError("Outcome availability changed")
        result[site] = dict(stages=stages, verified_index_times_and_treatment=audit["matches"],
                            matched_stays=expected, historical_source=audit["historical_source"],
                            model_input_sha256=digest)
        if result[site] != dict(original[site], model_input_sha256=digest):
            raise ValueError(f"{site} eligibility audit differs from the manuscript. Check the inputs.")
    LOCAL_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LOCAL_AUDIT.parent) as temp:
        path = Path(temp) / LOCAL_AUDIT.name
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        path.replace(LOCAL_AUDIT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=("miiv", "aumc", "finalize"))
    parser.add_argument("work", type=Path)
    opts = parser.parse_args()
    if opts.site == "finalize":
        finalize(opts.work.resolve())
    else:
        audit(opts.site, opts.work.resolve())
