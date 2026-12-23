"""Read the clinical source tables in batches and verify the study inputs."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_DIR = ROOT / "Code" / "preprocessing"
REQUIRED = ["treated", "hemo_control", "rhythm_control", "rate_control"]


def literal_filter_values(value):
    """Match load_concept's pre-callback .isin contract, not regex/substring IDs."""
    if type(value) is int:
        return [value]
    if isinstance(value, (list, tuple, set, np.ndarray, pd.Index)):
        values = list(value)
        if not any(isinstance(item, (dict, list, tuple, set, np.ndarray)) for item in values):
            return values
    return None


def miiv_value_filters(concept_dict, basic_concepts):
    """Union the exact literal filters already applied before each callback.

    A table with any unfiltered spec remains unfiltered. relative_value's
    comparison rows are retained too; its table is not cohort-pushed below.
    No measurement, treatment, outcome, or time-window threshold is added.
    """
    candidates, unsafe, comparison_tables = {}, set(), set()
    for concept in basic_concepts:
        for spec in concept_dict[concept]["sources"]["miiv"]:
            table, sub_var = spec["table"], spec.get("sub_var")
            values = literal_filter_values(spec.get("ids"))
            callback = spec.get("callback", [None])
            if callback[0] == "relative_value":
                comparison_tables.add(table)
                comparison = literal_filter_values(callback[1])
                if comparison is None or values is None:
                    unsafe.add(table)
                else:
                    values += comparison
            if sub_var is None or values is None:
                unsafe.add(table)
                continue
            if table in candidates and candidates[table][0] != sub_var:
                unsafe.add(table)
                continue
            candidates.setdefault(table, (sub_var, set()))[1].update(values)
    return {table: (column, list(values)) for table, (column, values) in candidates.items()
            if table not in unsafe}, comparison_tables


def original_noaf_prerequisite(rhythm, adm_info, source, time_wo_af):
    """Apply only the original in-ICU rhythm/AF/NOAF inclusion prerequisites.

    The original get_data ICU mask has an upper bound (time <= los), but no
    additional lower bound. Keep that detail, the original AF membership test,
    and both time_wo_af branches. MAP, treatment, prior-arrhythmia exclusions,
    and outcomes are deliberately absent and still run in select_patients.
    """
    af_name = "AF (Atrial Fibrillation)" if source == "miiv" else "Atr fib"
    joined = rhythm[["hry"]].join(adm_info[["los"]], how="left")
    values = joined.loc[joined.index.get_level_values("time") <= joined["los"], "hry"].dropna()
    af_ids = values[values.apply(lambda value: af_name in value)].index.get_level_values("stay_id").unique()
    values = values.loc[af_ids]
    first = values.groupby(level="stay_id").first()
    candidates = first[first.apply(lambda value: af_name not in value)].index
    if time_wo_af > 0:
        early = values.loc[values.index.get_level_values("time") <= time_wo_af]
        early_af = early[early.apply(lambda value: af_name in value)].index.get_level_values("stay_id").unique()
        candidates = candidates[~candidates.isin(early_af)]
    return candidates, {"n_stays_with_in_icu_af": len(af_ids), "n_stays_after_original_noaf_prerequisite": len(candidates)}


@contextmanager
def memory_bounded_concept_reads(concept_dict, prefilter_candidates):
    """Push identical row filters into Parquet, without changing clinical code.

    Metadata tables stay complete. MIMIC stay/hadm/subject precedence is copied
    from load_concept. Existing AUMC filters are retained. The only omitted
    event column is valueuom in MIMIC chart/lab tables: the loaded concepts,
    callbacks, and generic time/output handling never consume this column.
    Arrow readahead and parallel decoding are disabled to bound scan buffers.
    """
    import load_concepts

    original_load, original_read = load_concepts.load_concept, pd.read_parquet
    load_signature = inspect.signature(original_load)

    def load_with_projected_reads(*args, **kwargs):
        bound = load_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        parameters = bound.arguments
        source = parameters["source"]
        requested = []
        for key in ["concepts", "predictors"]:
            values = parameters[key]
            requested.extend([values] if isinstance(values, str) else ([] if values is None else list(values)))
        if (parameters["stay_ids"] is None and source in prefilter_candidates
                and {"hry", "hr", "death", "map"}.issubset(requested)):
            # Candidates satisfy only the unchanged rhythm inclusion gates.
            # Remaining NOAF/MAP/treatment/outcome rules still run unchanged.
            parameters["stay_ids"] = prefilter_candidates[source]
            print(f"Using original rhythm prerequisite candidates: {len(parameters['stay_ids']):,} stays", flush=True)
        basics, _ = load_concepts.find_basic_concepts(concept_dict, requested)
        value_filters, comparison_tables = miiv_value_filters(concept_dict, basics) if source == "miiv" else ({}, set())
        stay_ids = parameters["stay_ids"]
        data_root = Path(parameters["path"] or ROOT / "data").resolve()
        source_root = data_root / source / "reduced"
        cohort_values = {}
        if source == "miiv" and stay_ids is not None:
            stays = original_read(source_root / "icustays.parquet", columns=["stay_id", "hadm_id", "subject_id"])
            selected = stays[stays["stay_id"].isin(stay_ids)]
            cohort_values = {"stay_id": list(pd.Index(stay_ids).dropna().unique()),
                             "hadm_id": list(selected["hadm_id"].dropna().unique()),
                             "subject_id": list(selected["subject_id"].dropna().unique())}

        def projected_read(path, *read_args, **read_kwargs):
            resolved = Path(path).resolve()
            if resolved.parent != source_root.resolve():
                return original_read(path, *read_args, **read_kwargs)
            table = resolved.stem
            schema = pq.read_schema(resolved)
            names = schema.names
            extra_filters = []
            if source == "miiv" and table not in {"adm_info", "icustays"}:
                if table in value_filters:
                    column, values = value_filters[table]
                    if column in names:
                        extra_filters.append((column, "in", values))
                if cohort_values and table not in comparison_tables:
                    for column in ["stay_id", "hadm_id", "subject_id"]:
                        if column in names:
                            extra_filters.append((column, "in", cohort_values[column]))
                            break
                if table in {"chartevents", "labevents"} and "columns" not in read_kwargs:
                    # Conservatively retain all other original columns, including
                    # value for rhythm/cpap callbacks and both lab timestamps.
                    if '"valueuom"' not in json.dumps([concept_dict[c] for c in basics]):
                        read_kwargs["columns"] = [column for column in names if column != "valueuom"]
            existing = read_kwargs.get("filters")
            if extra_filters:
                if existing and isinstance(existing[0], list):
                    read_kwargs["filters"] = [clause + extra_filters for clause in existing]
                else:
                    read_kwargs["filters"] = list(existing or []) + extra_filters
            read_kwargs.setdefault("use_threads", False)
            read_kwargs.setdefault("pre_buffer", False)
            description = [(column, operation, len(values)) for column, operation, values in read_kwargs.get("filters", [])]
            print(f"Parquet scan {source}/{table}: filter value counts={description}; columns={len(read_kwargs.get('columns', names))}", flush=True)
            started = time.monotonic()
            frame = original_read(path, *read_args, **read_kwargs)
            print(f"Read {source}/{table}: {len(frame):,} rows in {time.monotonic() - started:.1f}s", flush=True)
            return frame

        pd.read_parquet = projected_read
        try:
            return original_load(*bound.args, **bound.kwargs)
        finally:
            pd.read_parquet = original_read

    load_concepts.load_concept = load_with_projected_reads
    try:
        yield
    finally:
        load_concepts.load_concept = original_load
        pd.read_parquet = original_read


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ordered_ids_sha256(values):
    return hashlib.sha256(json.dumps([str(v) for v in values], separators=(",", ":")).encode()).hexdigest()


def required_local_tables(config, concept_dict):
    requested = set(config["treatments"]["all"])
    requested.update(["hry", "hr", "death", "map", "norepi", "epi", "dobu", "dopa", "milri", "cv", "na", "death_1year"])
    for values in config["covariates"].values():
        requested.update(values)
    pending, seen = list(requested), set()
    while pending:
        concept = pending.pop()
        if concept in seen:
            continue
        seen.add(concept)
        children = concept_dict[concept].get("concepts", [])
        pending.extend([children] if isinstance(children, str) else children)
    paths = set()
    for source in ["miiv", "aumc"]:
        tables = {"adm_info", "icustays" if source == "miiv" else "admissions"}
        for concept in seen:
            for spec in concept_dict[concept].get("sources", {}).get(source, []):
                tables.add(spec["table"])
        paths.update(ROOT / "data" / source / "reduced" / f"{table}.parquet" for table in tables)
    return sorted(paths)
