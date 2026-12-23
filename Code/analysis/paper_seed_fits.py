"""Shared input paths, reference fits and ten-seed model caches for the revision."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json

import numpy as np

import survival_rt_analysis as survival


ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).parent
SEEDS = tuple(range(1, 11))
ENDPOINTS = {
    "hemo": ("Y", "Figure_05b", 0, "hemodynamic control"),
    "rhythm": ("Y_rhythm", "Figure_S04b", 2000, "rhythm control"),
    "rate": ("Y_rate", "Figure_S07b", 4000, "rate control"),
}
DATA = ROOT / "data/final/amio"
SURVIVAL_INPUT = ROOT / "tmp/main_cohort_survival/analysis_input"


@dataclass(frozen=True)
class FixedFoldSurvival(survival.SurvivalRTConfig):
    partition_seed: int = 1


def cache_folder(branch):
    # Keep per-stay quantities local. Only figures and aggregates are distributed.
    files = [Path(__file__), SOURCE / "fold_safe_preprocessing.py", SOURCE / "patient_stratified_cv.py"]
    if branch == "survival":
        files.extend([SOURCE / "survival_rt_analysis.py", SOURCE / "survival_censor_forest.R"])
        files.extend(SURVIVAL_INPUT / f"df_{site}_survival.csv" for site in ("miiv", "aumc"))
    else:
        files.extend(SOURCE / name for name in (
            "AF_analysis.ipynb", "paper_seed_binary.py", "estimator_comparison.py", "t_ranker.py",
            "t_learner.py", "study_inputs.py", "external_model_validation.py"))
        files.extend(sorted(DATA.glob("df_*_main*.parquet")))
    key = hashlib.sha256()
    for path in files:
        key.update(path.name.encode())
        key.update(hashlib.sha256(path.read_bytes()).digest())
    cache_name = "paper_seed_fits_main_survival" if branch == "survival" else "paper_seed_fits"
    return ROOT / "tmp" / cache_name / branch / key.hexdigest()


def fit_survival(config, data):
    survival._CENSOR_BACKEND = survival.CensorForestProcess()
    try:
        arrays, diagnostics = survival._fit_analysis(*data, config, keep_permutation_changes=True)
    finally:
        survival._CENSOR_BACKEND.close()
        survival._CENSOR_BACKEND = None
    arrays["split_audit"] = np.asarray(json.dumps(diagnostics["split_audit"], sort_keys=True))
    return arrays


def ensure_reference_fits(branch):
    """Fit missing binary reference models, preserving existing fits."""
    from paper_seed_binary import fit_seed
    from study_inputs import load_namespace

    folder = cache_folder(branch)
    missing = [s for s in SEEDS if not (folder / f"seed_{s:02d}.npz").is_file()]
    if missing:
        folder.mkdir(parents=True, exist_ok=True)
        ns = load_namespace(DATA)
        for seed in missing:
            arrays = fit_seed(ns, branch, seed)
            target = folder / f"seed_{seed:02d}.npz"
            with TemporaryDirectory(dir=folder) as temporary:
                staged = Path(temporary) / target.name
                np.savez_compressed(staged, **arrays)
                staged.replace(target)
            print(f"Completed {branch} seed {seed}", flush=True)
    return folder
