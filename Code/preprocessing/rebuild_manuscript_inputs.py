"""Reconstruct the binary study tables and independent survival comparison tables."""

import argparse
import gc
import inspect
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / "Code/preprocessing"
sys.path.insert(0, str(ROOT / "Code/analysis"))
sys.path.insert(0, str(PREP))

import load_concepts
import preprocessing as current
from historical import preprocessing as binary
import cohort_tables as rebuild

DATA = ROOT / "data/final/amio"
COMPARISON = ROOT / "Code/analysis/output/paper_inputs_no_hr"

# Aggregate checks of the study's original main tables, before any alternate
# preprocessing runs. Each digest represents a whole ordered ID sequence.
EXPECTED = {
    "miiv": {
        "all": (1379, 1342), "complete": (1318, 1287),
        "arm_counts": ((1238, 294, 535, 1009), (80, 14, 44, 61)),
        "stay_order": "058cf86be2f33aba695a20fe31e542f3fe11f5bb0d73d93fea92c63a72cf6f5b",
        "patient_order": "8d9737e112021a0b8ede35cbdecf339ca469e9ff3aa2882a0447aff57796a4fb",
    },
    "aumc": {
        "all": (425, 420), "complete": (395, 391),
        "arm_counts": ((315, 71, 139, 266), (80, 11, 48, 64)),
        "stay_order": "3e1ea84a382d9d562cd1071e12bc901f232ec968933b2c407f9f1f5185a0edf0",
        "patient_order": "3403b863d95a03528f97cb74510d47d89137e582c8b9eeedd140416e47516531",
    },
}


def verify(site, frame):
    """Verify membership, grouping, and arm totals without printing identifiers."""
    if (frame.index.name != "stay_id" or not frame.index.is_unique or
            frame.index.hasnans or frame.patient_id.isna().any()):
        raise ValueError(f"{site}: missing or duplicate keys")
    for column in rebuild.REQUIRED:
        if not frame[column].dropna().isin((0, 1)).all():
            raise ValueError(f"{site}: nonbinary values in {column}")
    complete = frame.dropna(subset=rebuild.REQUIRED)
    observed = {
        "all": (len(frame), frame.patient_id.nunique()),
        "complete": (len(complete), complete.patient_id.nunique()),
        "arm_counts": tuple(
            (len(arm), *map(int, arm[["hemo_control", "rhythm_control", "rate_control"]].sum()))
            for arm in (complete[complete.treated == 0], complete[complete.treated == 1])
        ),
        "stay_order": rebuild.ordered_ids_sha256(frame.index),
        "patient_order": rebuild.ordered_ids_sha256(frame.patient_id),
    }
    mismatch = [key for key, value in observed.items() if value != EXPECTED[site][key]]
    if mismatch:
        raise ValueError(f"{site}: differs from historical inputs on {mismatch}. "
                         "Check source releases, selection and outcomes before fitting.")
    print(f"{site}: {len(complete)} complete stays, {complete.patient_id.nunique()} patients. "
          "Arm totals and ordered patient and stay sequences agree.", flush=True)


def verify_files(site, folder):
    main = pd.read_parquet(folder / f"df_{site}_main.parquet", columns=rebuild.REQUIRED)
    mapped = pd.read_parquet(folder / f"df_{site}_main_with_ids.parquet",
                             columns=["stay_id", "patient_id", *rebuild.REQUIRED]).set_index("stay_id")
    if not main.index.equals(mapped.index) or not main.astype(float).equals(
            mapped[rebuild.REQUIRED].astype(float)):
        raise ValueError(f"{site}: main and patient mapping files are inconsistent")
    verify(site, mapped)


def options(config, concepts):
    fields = dict(config["preprocessing"], treatments=config["treatments"]["all"],
                  concept_dict=concepts, file_ending="main")
    fields.update({key.rstrip("_") + "_covariates": values
                   for key, values in config["covariates"].items()})
    fields.update(store=False, control_type="percentage", verbose=True)
    parameters = inspect.signature(binary.get_data)
    args = {k: v for k, v in fields.items() if k in parameters.parameters}
    parameters.bind(source="miiv", **args)
    inspect.signature(current.get_data).bind(source="miiv", minimum_baseline_hr=None, **args)
    return args


def build(site, args):
    concepts = args["concept_dict"]
    with rebuild.memory_bounded_concept_reads(concepts, {}):
        rhythm = load_concepts.load_concept(site, concepts=["hry"],
                    aumc_care_type=args["aumc_care_type"], time_upper_bound=args["time_upper_bound"])
    adm = current.read_data(f"adm_info_{site}").set_index("stay_id")
    candidates, _ = rebuild.original_noaf_prerequisite(rhythm, adm, site, args["time_wo_af"])
    del rhythm
    size = 1250 if site == "miiv" else 300
    if len(candidates) == 0:
        raise ValueError(f"{site}: empty rhythm screening cohort")
    batches = np.array_split(np.sort(candidates.to_numpy()), int(np.ceil(len(candidates) / size)))
    main_parts, comparison_parts = [], []
    DATA.mkdir(parents=True, exist_ok=True)
    COMPARISON.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA) as workspace:
        temp = Path(workspace)
        previous = current.DOC_DIR
        try:
            current.DOC_DIR = temp
            for n, ids in enumerate(batches, start=1):
                print(f"{site} batch {n} of {len(batches)}", flush=True)
                with rebuild.memory_bounded_concept_reads(concepts, {site: ids}):
                    # Preserve the historical eligibility and binary outcome implementation.
                    main = binary.get_data(site, report_dir=temp, **args)
                    main_parts.append(current.add_patient_id(main, site, adm))
                    # Independent comparison for the event-time check. The model
                    # later rebuilds survival outcomes on the binary cohort itself.
                    surv = current.get_data(site, minimum_baseline_hr=None,
                                            **dict(args, control_type="survival"))
                    comparison_parts.append(surv)
                    if not main.index.isin(ids).all() or not surv.index.isin(ids).all():
                        raise ValueError(f"{site}: batch membership mismatch")
                gc.collect()
        finally:
            current.DOC_DIR = previous
        frame = pd.concat(main_parts, verify_integrity=True).sort_index()
        survival = pd.concat(comparison_parts, verify_integrity=True).sort_index()
        frame.drop(columns="patient_id").to_parquet(temp / f"df_{site}_main.parquet")
        frame.reset_index().to_parquet(temp / f"df_{site}_main_with_ids.parquet", index=False)
        verify_files(site, temp)
        name = f"df_{site}_survival.csv"
        with TemporaryDirectory(dir=COMPARISON) as work:
            path = Path(work) / name
            survival.to_csv(path, index=True)
            path.replace(COMPARISON / name)
        for path in temp.glob("*.parquet"):
            path.replace(DATA / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", nargs="+", choices=list(EXPECTED), default=list(EXPECTED))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Check authorized existing binary tables.")
    mode.add_argument("--check-only", action="store_true", help="Check the configured reduced input files.")
    opts = parser.parse_args()
    if opts.verify_only:
        for site in opts.sites:
            verify_files(site, DATA)
        return
    config = yaml.safe_load((ROOT / "Code/config/config.yaml").read_text(encoding="utf-8"))
    concepts = json.loads((PREP / "concept-dict-python.json").read_text(encoding="utf-8"))
    args = options(config, concepts)
    paths = [p for p in rebuild.required_local_tables(config, concepts) if p.parent.parent.name in opts.sites]
    missing = [p.relative_to(ROOT).as_posix() for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Run store_data_subsets.py first. Missing reduced tables: {missing}")
    print(f"Found {len(paths)} required reduced tables.", flush=True)
    if not opts.check_only:
        for site in opts.sites:
            build(site, args)


if __name__ == "__main__":
    main()
