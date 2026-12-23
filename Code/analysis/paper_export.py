"""Cohort statistics, matched comparisons and plots used in the revision."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "final" / "amio"
DEFAULT_MAIN_DATA_DIR = DATA_DIR


def _arr(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


def _finite(x: Any) -> np.ndarray:
    values = _arr(x)
    return values[np.isfinite(values)]


def _round1(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{float(x):.1f}"


def _ci_mean(values: np.ndarray, n_boot: int = 1000, seed: int = 1) -> tuple[float, float]:
    values = _finite(values)
    if len(values) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _ci_prop_positive(values: np.ndarray, n_boot: int = 1000, seed: int = 1) -> tuple[float, float]:
    values = _finite(values)
    if len(values) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = np.array([np.mean(rng.choice(values, size=len(values), replace=True) > 0) for _ in range(n_boot)])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _get(ns: dict[str, Any], name: str, default: Any = None) -> Any:
    return ns[name] if name in ns else default


def _configured_input_path(value: Any) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _load_clean_ids(source: str, ns: dict[str, Any] | None = None) -> pd.DataFrame:
    """Read the configured binary cohort without an implicit cohort substitution."""
    if source not in {"miiv", "aumc"}:
        raise ValueError("Expected source 'miiv' or 'aumc'.")
    ns = ns or {}
    path = _configured_input_path(ns.get(f"{source.upper()}_IDS_PATH"))
    if path is None:
        directory = _configured_input_path(ns.get("DATA_DIR", ns.get("ANALYSIS_INPUT_DIR")))
        path = (directory or DEFAULT_MAIN_DATA_DIR) / f"df_{source}_main_with_ids.parquet"
    df = pd.read_parquet(path)
    required = ["hemo_control", "rhythm_control", "rate_control", "treated"]
    missing = set(required + ["patient_id"]) - set(df.columns)
    if missing:
        raise ValueError(f"{source}: configured cohort lacks required columns: {sorted(missing)}")
    return df.dropna(subset=required).copy()


def _cohort_macros(ns: dict[str, Any]) -> dict[str, str]:
    df_miiv = _get(ns, "df_miiv")
    df_aumc = _get(ns, "df_aumc")
    if df_miiv is None:
        df_miiv = _load_clean_ids("miiv", ns)
    if df_aumc is None:
        df_aumc = _load_clean_ids("aumc", ns)

    def patient_count(df: pd.DataFrame, source: str) -> int:
        # Count patients in the actual analysis rows, not a separate full cohort.
        if "patient_id" in df.columns:
            patient_ids = df["patient_id"]
        else:
            ids = _load_clean_ids(source, ns)
            if "stay_id" not in ids.columns:
                if ids.index.name != "stay_id":
                    raise ValueError(f"{source}: configured patient mapping requires stay_id.")
                ids = ids.reset_index()
            if ids["stay_id"].isna().any() or ids["stay_id"].duplicated().any():
                raise ValueError(f"{source}: patient mapping requires unique, observed stay_id values.")
            if "stay_id" in df.columns:
                stay_ids = pd.Index(df["stay_id"])
            elif df.index.name == "stay_id":
                stay_ids = df.index
            else:
                raise ValueError(f"{source}: analysis rows require patient_id or stay_id.")
            if stay_ids.hasnans or not stay_ids.is_unique:
                raise ValueError(f"{source}: analysis rows require unique, observed stay_id values.")
            patient_ids = ids.set_index("stay_id")["patient_id"].reindex(stay_ids)
        if patient_ids.isna().any():
            raise ValueError(f"{source}: a patient ID is missing for an analyzed stay.")
        return int(patient_ids.nunique())

    def cohort(prefix: str, df: pd.DataFrame, source: str) -> dict[str, str]:
        treated = int((df["treated"].to_numpy() == 1).sum())
        n = int(len(df))
        n_patients = patient_count(df, source)
        y = df["hemo_control"].astype(float)
        t = df["treated"].astype(int)
        return {
            f"n{prefix}": str(n),
            f"nPatients{prefix}": str(n_patients),
            f"nTreated{prefix}": str(treated),
            f"nTreated{prefix}Percentage": _round1(treated / n * 100 if n else np.nan),
            f"outcomeTreated{prefix}": _round1(y[t == 1].mean() * 100),
            f"outcomeControl{prefix}": _round1(y[t == 0].mean() * 100),
        }

    out = {}
    out.update(cohort("Miiv", df_miiv, "miiv"))
    out.update(cohort("Aumc", df_aumc, "aumc"))
    out["outcomeMiiv"] = _round1(pd.Series(df_miiv["hemo_control"]).mean() * 100)
    out["outcomeAumc"] = _round1(pd.Series(df_aumc["hemo_control"]).mean() * 100)
    return out


def _nearest_propensity_pairs(propensity: np.ndarray, treatment: np.ndarray,
                              caliper: float = 0.01) -> np.ndarray:
    """Reproduce the paper pipeline's nearest-neighbour propensity matching.

    Each control is paired to the closest treated stay when the absolute
    propensity-score distance is below ``caliper``.  As in the original
    analysis, treated stays may be reused across pairs.
    """
    propensity = _arr(propensity)
    treatment = _arr(treatment).astype(int)
    control_ids = np.where(treatment == 0)[0]
    treated_ids = np.where(treatment == 1)[0]
    if len(control_ids) == 0 or len(treated_ids) == 0:
        return np.array([], dtype=int)
    treated_scores = propensity[treated_ids]
    matched = []
    for control_id in control_ids:
        distances = np.abs(treated_scores - propensity[control_id])
        nearest = int(np.argmin(distances))
        if np.isfinite(distances[nearest]) and distances[nearest] < caliper:
            matched.extend([control_id, int(treated_ids[nearest])])
    return np.asarray(matched, dtype=int)


def _plot_overlap_pair(
    ps_miiv: np.ndarray,
    w_miiv: np.ndarray,
    ps_aumc: np.ndarray,
    w_aumc: np.ndarray,
    path: Path,
) -> bool:
    """Plot Supplementary Figure S1 from live propensity predictions."""
    import matplotlib.pyplot as plt

    panels = []
    for label, ps, w in [
        ("MIMIC-IV", _arr(ps_miiv), _arr(w_miiv).astype(int)),
        ("AUMCdb", _arr(ps_aumc), _arr(w_aumc).astype(int)),
    ]:
        mask = np.isfinite(ps) & np.isfinite(w)
        ps, w = ps[mask], w[mask]
        if len(ps) < 10 or len(np.unique(w)) < 2:
            return False
        panels.append((label, ps, w))

    bins = np.arange(0, 1.025, 0.025)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    for panel_id, (ax, (label, ps, w)) in enumerate(zip(axes, panels)):
        ax.hist(ps[w == 1], bins=bins, alpha=0.55, color="red", label="T=1")
        ax.hist(ps[w == 0], bins=bins, alpha=0.55, color="blue", label="T=0")
        ax.axvline(np.min(ps[w == 1]), color="red", linestyle=":", linewidth=1.4,
                   label=f"min e(X)|T=1 = {np.min(ps[w == 1]):.3f}")
        ax.axvline(np.min(ps[w == 0]), color="blue", linestyle="--", linewidth=1.4,
                   label=f"min e(X)|T=0 = {np.min(ps[w == 0]):.3f}")
        ax.set_xlabel("Predicted propensity score")
        ax.set_ylabel("Number of stays")
        ax.set_title(label)
        ax.text(-0.10, 1.04, chr(ord("a") + panel_id), transform=ax.transAxes,
                fontsize=16, fontweight="bold")
        ax.legend(frameon=False, fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True


def _corr_heatmap(corr: pd.DataFrame, path: Path, title: str) -> bool:
    import matplotlib.pyplot as plt

    if corr.empty:
        return False
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(np.arange(len(corr.columns)))
    ax.set_yticks(np.arange(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=0)
    ax.set_yticklabels(corr.index)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            value = corr.iloc[i, j]
            label = "NA" if not np.isfinite(value) else f"{value:.2f}".rstrip("0").rstrip(".")
            ax.text(j, i, label, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True
