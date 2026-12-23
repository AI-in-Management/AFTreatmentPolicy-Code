"""Patient-cross-fitted T ranking and R-outcome IPCW/AIPW survival analysis.

The outcome is time gained before restoration, Z = D*(H-U)/G(U-|X,W).
Its conditional expectation is H-RMST(H), so positive treatment effects mean
earlier restoration. Treatment AIPW is doubly robust conditional on a correct
censoring model; this estimator is NOT doubly robust to censoring misspecification.
Fixed-nuisance score intervals do not propagate censoring-estimation uncertainty.

IPCW contrast learning: https://si.biostat.washington.edu/sites/default/files/modules/2018_SISCR_8_5.pdf
R learning: https://doi.org/10.1093/biomet/asaa076
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from fold_safe_preprocessing import ImputedClassifier, ImputedRegressor, TrainOnlyImputer
from patient_stratified_cv import PatientStratifiedGroupKFold


BASE_FEATURES = tuple((
    "age sex weight hr resp hemofilt sbp dbp map vgcs_int mech_vent amio_iv temp hct rbc "
    "spo2 dobu milri vaso dopa epi norepi ca k mg na crea plt noaf_time hemo_time_rel_noaf "
    "wbc bun inr_pt egcs mgcs fio2 bicar cl mch mchc mcv ph phos ptt rass cpap bb_iv "
    "mgso_iv abx analges antiarr anticoag antidiab antihypertens antiplat antipsych benzo bb "
    "bronchodil ccb cortico diur electr_supp inotr opioid ppi sed statin supp vasod vasop "
    "ringer_lact nacl"
).split())
ADM_LEVELS = ("csurg", "cmed", "surg", "med", "other")


@dataclass(frozen=True)
class SurvivalRTConfig:
    horizon: float = 17.0
    seed: int = 1
    folds: int = 3
    trees: int = 750
    max_depth: int = 5
    min_samples_leaf: float = .05
    max_features: str = "sqrt"
    jobs: int = 2
    censor_trees: int = 750
    censor_min_node_size: int = 5
    min_censor_survival: float = .05
    min_propensity: float = .05


def _vectors(time, event, treatment, patients, horizon):
    time, event, treatment = (np.asarray(x, dtype=float) for x in (time, event, treatment))
    patients = np.asarray(patients, dtype=str)
    if any(x.ndim != 1 or len(x) != len(time) for x in (time, event, treatment, patients)):
        raise ValueError("Survival vectors must be one-dimensional and aligned.")
    if not len(time) or not all(np.isfinite(x).all() for x in (time, event, treatment)):
        raise ValueError("Survival vectors must be finite and nonempty.")
    if not np.isin(event, (0, 1)).all() or not np.isin(treatment, (0, 1)).all():
        raise ValueError("Treatment and event indicators must be binary.")
    if np.any((time < 0) | (time > horizon)) or np.any(patients == ""):
        raise ValueError("Time must be within the horizon and patient IDs observed.")
    return time, event, treatment, patients


def ipcw_time_gain(time, event, g_left, horizon=17.0, minimum=.05):
    """Event-weighted time gain; administrative horizon events contribute zero."""
    t, d, g = (np.asarray(x, dtype=float) for x in (time, event, g_left))
    if any(x.ndim != 1 or len(x) != len(t) for x in (t, d, g)):
        raise ValueError("IPCW inputs must align.")
    if not all(np.isfinite(x).all() for x in (t, d, g)):
        raise ValueError("IPCW inputs must be finite.")
    if not np.isin(d, (0, 1)).all() or np.any((t < 0) | (t > horizon)):
        raise ValueError("Invalid survival time or event indicator.")
    if np.any((g <= 0) | (g > 1)):
        raise ValueError("Censor survival probabilities must lie in (0,1].")
    active = (d == 1) & (t < horizon)
    if np.any(g[active] < minimum):
        raise ValueError("Censoring positivity failed; no clipping or row removal is permitted.")
    z = np.zeros(len(t))
    z[active] = (horizon - t[active]) / g[active]
    return z


class RidgeCensorCox:
    """Breslow Cox censor hazard with ridge penalty on standardized covariates.

    Objective: negative partial log likelihood / number of early censor events
    plus alpha*||beta||^2/2. Administrative censoring at H is excluded because
    only G(t-) for t<=H enters the outcome. No convergence fallback or clipping.
    """
    def __init__(self, alpha=1.0, horizon=17.0):
        self.alpha, self.horizon = float(alpha), float(horizon)

    @staticmethod
    def objective(beta, x, event, risk_ends, counts):
        eta = x @ beta
        offset = float(np.max(eta))
        risk = np.exp(eta - offset)
        totals = np.cumsum(risk)
        weighted = np.cumsum(risk[:, None] * x, axis=0)
        denom = totals[risk_ends]
        n_events = float(counts.sum())
        value = (np.dot(counts, np.log(denom) + offset) - eta[event].sum()) / n_events
        gradient = ((counts[:, None] * weighted[risk_ends] / denom[:, None]).sum(axis=0)
                    - x[event].sum(axis=0)) / n_events
        return value, gradient

    def fit(self, x, time, event, treatment):
        x = np.column_stack((np.asarray(x, float), np.asarray(treatment, float)))
        self.imputer_ = TrainOnlyImputer().fit(x)
        x = self.imputer_.transform(x)
        self.center_, self.scale_ = x.mean(axis=0), x.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.
        x = (x - self.center_) / self.scale_
        time = np.asarray(time, float)
        early = (np.asarray(event) == 0) & (time < self.horizon)
        self.n_events_ = int(early.sum())
        self.beta_ = np.zeros(x.shape[1])
        self.times_ = np.unique(time[early])
        self.increments_ = np.empty(0)
        self.optimization_ = {"success": True, "iterations": 0, "early_censor_events": self.n_events_}
        if not self.n_events_:
            return self
        order = np.argsort(-time, kind="stable")
        x, time, early = x[order], time[order], early[order]
        ends = np.searchsorted(-time, -self.times_, side="right") - 1
        counts = np.asarray([np.sum(early & (time == t)) for t in self.times_], float)
        def loss(beta):
            value, gradient = self.objective(beta, x, early, ends, counts)
            return value + .5 * self.alpha * np.dot(beta, beta), gradient + self.alpha * beta
        fitted = minimize(loss, self.beta_, method="L-BFGS-B", jac=True,
                          options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-7})
        if not fitted.success or not np.isfinite(fitted.x).all():
            raise RuntimeError(f"Censor Cox optimization failed: {fitted.message}")
        self.beta_ = fitted.x
        risk = np.exp(x @ self.beta_)
        self.increments_ = counts / np.cumsum(risk)[ends]
        self.optimization_.update(iterations=int(fitted.nit), gradient_max=float(np.max(np.abs(fitted.jac))))
        return self

    def predict_left(self, x, treatment, time):
        x = np.column_stack((np.asarray(x, float), np.asarray(treatment, float)))
        x = (self.imputer_.transform(x) - self.center_) / self.scale_
        pos = np.searchsorted(self.times_, np.asarray(time, float), side="left")
        cumulative = np.r_[0., np.cumsum(self.increments_)]
        return np.exp(-cumulative[pos] * np.exp(x @ self.beta_))


def _folds(data, config, seed, audit, stage):
    seed += getattr(config, "partition_seed", config.seed) - config.seed
    w, patients = data["w"], data["patients"]
    splitter = PatientStratifiedGroupKFold(config.folds, shuffle=True, random_state=int(seed))
    folds = list(splitter.split(data["x"], w, patients))
    seen = np.zeros(len(w), int)
    for number, (train, test) in enumerate(folds, 1):
        overlap = set(patients[train]) & set(patients[test])
        if overlap or len(np.unique(w[train])) < 2 or len(np.unique(w[test])) < 2:
            raise ValueError("A survival fold has patient leakage or lacks treatment support.")
        seen[test] += 1
        audit.append(dict(stage=stage, fold=number, seed=int(seed), patient_overlap=0,
                          n_train=len(train), n_test=len(test),
                          train_ids_sha256=hashlib.sha256("|".join(data["ids"][train]).encode()).hexdigest(),
                          test_ids_sha256=hashlib.sha256("|".join(data["ids"][test]).encode()).hexdigest()))
    if not np.all(seen == 1):
        raise ValueError("Survival folds do not cover each stay exactly once.")
    return folds


def _subset(data, indices):
    return {name: values[indices] for name, values in data.items()}


def _version_key(path: Path) -> tuple[int, ...]:
    match = re.search(r"R-(\d+(?:\.\d+)*)", str(path), flags=re.IGNORECASE)
    return tuple(int(part) for part in match.group(1).split(".")) if match else ()


def find_rscript(explicit: Path | str | None = None) -> Path:
    """Find Rscript on PATH, via R_HOME/RSCRIPT, or common Windows installs."""

    candidates: list[Path] = []
    if explicit:
        text = str(explicit)
        located = shutil.which(text)
        candidates.append(Path(located) if located else Path(text).expanduser())
    env_rscript = os.environ.get("RSCRIPT")
    if env_rscript:
        candidates.append(Path(env_rscript).expanduser())
    r_home = os.environ.get("R_HOME")
    if r_home:
        candidates.extend((Path(r_home) / "bin" / "Rscript.exe", Path(r_home) / "bin" / "Rscript"))
    for executable in ("Rscript", "Rscript.exe"):
        located = shutil.which(executable)
        if located:
            candidates.append(Path(located))

    if os.name == "nt":
        roots = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "R",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "R",
        ]
        discovered: list[Path] = []
        for root in roots:
            if root.is_dir():
                discovered.extend(root.glob("R-*/bin/Rscript.exe"))
                discovered.extend(root.glob("R-*/bin/x64/Rscript.exe"))
        candidates.extend(sorted(discovered, key=_version_key, reverse=True))

    checked: list[str] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        checked.append(str(resolved))
        if resolved.is_file():
            return resolved
    suffix = f" Checked: {', '.join(checked)}" if checked else ""
    raise FileNotFoundError(f"Rscript was not found. Use --rscript to set it explicitly.{suffix}")


class CensorForestProcess:
    """Batch all nested censor fits through one R process, without refitting forks."""
    def __init__(self):
        self.process = subprocess.Popen(
            [str(find_rscript()), "--vanilla", str(Path(__file__).with_name("survival_censor_forest.R"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", bufsize=1)
        self._closed = False
        try:
            self.versions = self.request({"action": "version"})
        except BaseException:
            self.close()
            raise

    def request(self, job):
        self.process.stdin.write(json.dumps(job, allow_nan=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Censor forest R process ended without a response.")
        response = json.loads(line)
        if response["status"] != "ok":
            raise RuntimeError("Censor forest failed: " + response["message"])
        return response

    def close(self):
        if self._closed:
            return
        try:
            # Closing stdin signals EOF to the persistent R request loop. An
            # already exited child may have broken its input pipe first.
            try:
                if self.process.stdin is not None and not self.process.stdin.closed:
                    self.process.stdin.close()
            except OSError:
                pass
            if self.process.poll() is None:
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=10)
        finally:
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except OSError:
                        pass
            self._closed = True


_CENSOR_BACKEND = None


def _censor(train, test, config, censor_audit, stage):
    if set(train["patients"]) & set(test["patients"]):
        raise ValueError("Censor training and prediction patients overlap.")
    early_events = int(np.sum((train["event"] == 0) & (train["time"] < config.horizon)))
    # A training sample without an early censor has empirical G=1 before H.
    if early_events:
        if _CENSOR_BACKEND is None:
            raise RuntimeError("Censor forest process must be active during a survival fit.")
        imputer = TrainOnlyImputer().fit(train["x"])
        train_x = np.column_stack((imputer.transform(train["x"]), train["w"]))
        test_x = np.column_stack((imputer.transform(test["x"]), test["w"]))
        role_offset = int(hashlib.sha256(stage.encode()).hexdigest()[:8], 16) % 1000000000
        response = _CENSOR_BACKEND.request(dict(
            action="fit", x=train_x.tolist(), x_test=test_x.tolist(),
            time=train["time"].tolist(), event=train["event"].tolist(), test_time=test["time"].tolist(),
            patients=train["patients"].tolist(), test_patients=test["patients"].tolist(),
            horizon=config.horizon, trees=config.censor_trees, min_node_size=config.censor_min_node_size,
            seed=config.seed + role_offset, threads=config.jobs))["result"]
        g, horizon_g = np.atleast_1d(response["g"]), np.atleast_1d(response["g_horizon"])
    else:
        role_offset = 0
        g, horizon_g = np.ones(len(test["w"])), np.ones(len(test["w"]))
    z = ipcw_time_gain(test["time"], test["event"], g, config.horizon, config.min_censor_survival)
    censor_audit.append(dict(stage=stage, early_censor_events=early_events,
                             model="patient-cluster honest grf survival forest", seed=config.seed + role_offset,
                             min_g=float(g.min()),
                             min_horizon_g=float(horizon_g.min()),
                             n_event_weights=int(((test["event"] == 1) & (test["time"] < config.horizon)).sum()),
                             max_ipcw=float((1 / g).max()), patient_overlap=0))
    return z, g, horizon_g


def _censor_oof(data, config, seed, audit, censor_audit, stage):
    z, g, h = (np.empty(len(data["w"])) for _ in range(3))
    for number, (train, test) in enumerate(_folds(data, config, seed, audit, stage), 1):
        z[test], g[test], h[test] = _censor(_subset(data, train), _subset(data, test), config,
                                          censor_audit, stage + f"/{number}")
    return z, g, h


def _regressor(config, seed):
    return ImputedRegressor(RandomForestRegressor(
        n_estimators=config.trees, max_depth=config.max_depth, min_samples_leaf=config.min_samples_leaf,
        max_features=config.max_features, n_jobs=config.jobs, random_state=int(seed)))


def _propensity(data, config, seed):
    model = ImputedClassifier(RandomForestClassifier(
        n_estimators=config.trees, max_depth=config.max_depth, min_samples_leaf=config.min_samples_leaf,
        max_features=config.max_features, n_jobs=config.jobs, random_state=int(seed)))
    return model.fit(data["x"], data["w"])


def _probability(model, x, config):
    values = model.predict_proba(x)[:, list(model.classes_).index(1)]
    if np.any((values < config.min_propensity) | (values > 1 - config.min_propensity)):
        raise ValueError("Treatment positivity failed; no propensity clipping or row removal is permitted.")
    return values


def _fit_t(data, config, seed, audit, censor_audit, stage):
    z, g, h = _censor_oof(data, config, seed + 10, audit, censor_audit, stage + "/censor")
    models = [_regressor(config, seed + 100 + arm).fit(data["x"][data["w"] == arm], z[data["w"] == arm])
              for arm in (0, 1)]
    return models, (z, g, h)


def _t_predict(models, x, horizon):
    return np.clip(models[1].predict(x), 0, horizon) - np.clip(models[0].predict(x), 0, horizon)


def _fit_r(data, config, seed, audit, censor_audit, stage):
    n = len(data["w"])
    z_resid, m_oof, e_oof = (np.empty(n) for _ in range(3))
    for number, (train, test) in enumerate(_folds(data, config, seed + 20, audit, stage + "/inner"), 1):
        tr, te = _subset(data, train), _subset(data, test)
        inner_seed = seed + 1000 * number
        # Inner training targets have their own censor folds: held-out inner
        # outcomes cannot enter either the targets or fitted nuisance models.
        z_train, _, _ = _censor_oof(tr, config, inner_seed, audit, censor_audit,
                                   stage + f"/inner{number}/training_censor")
        z_resid[test], _, _ = _censor(tr, te, config, censor_audit, stage + f"/inner{number}/heldout_censor")
        m = _regressor(config, inner_seed + 100).fit(tr["x"], z_train)
        e = _propensity(tr, config, inner_seed + 200)
        m_oof[test], e_oof[test] = m.predict(te["x"]), _probability(e, te["x"], config)
    residual_w = data["w"] - e_oof
    tau = _regressor(config, seed + 300).fit(
        data["x"], (z_resid - m_oof) / residual_w, sample_weight=residual_w**2)
    z_train, _, _ = _censor_oof(data, config, seed + 30, audit, censor_audit, stage + "/full_training_censor")
    m = _regressor(config, seed + 400).fit(data["x"], z_train)
    e = _propensity(data, config, seed + 500)
    return tau, m, e


def arm_aipw_scores(z, w, e, mu0, mu1):
    z, w, e, mu0, mu1 = (np.asarray(x, float) for x in (z, w, e, mu0, mu1))
    if any(x.shape != z.shape for x in (w, e, mu0, mu1)) or not np.isfinite(np.r_[z, w, e, mu0, mu1]).all():
        raise ValueError("AIPW arm inputs must be finite and aligned.")
    if not np.isin(w, (0, 1)).all() or np.any((e <= 0) | (e >= 1)):
        raise ValueError("AIPW requires binary treatment and positive overlap.")
    return mu0 + (1 - w) * (z - mu0) / (1 - e), mu1 + w * (z - mu1) / e


def _read_cohort(path, config, *, restrict_baseline_hr=True):
    frame = pd.read_csv(path, dtype={"stay_id": str, "patient_id": str})
    required = set(BASE_FEATURES) | {"adm", "stay_id", "patient_id", "hemo_control", "hemo_control_event", "treated"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing survival inputs: {sorted(required - set(frame.columns))}")
    if frame[["stay_id", "patient_id"]].isna().any().any() or frame.stay_id.duplicated().any():
        raise ValueError("Survival identifiers must be observed and stay IDs unique.")
    if restrict_baseline_hr:
        frame = frame.loc[np.isfinite(frame.hr) & (frame.hr > 110)]
    frame = frame.sort_values("stay_id", kind="stable").reset_index(drop=True)
    t, d, w, patients = _vectors(frame.hemo_control, frame.hemo_control_event, frame.treated,
                                 frame.patient_id, config.horizon)
    # Admission categories are a fixed clinical schema, not discovered on a test fold.
    adm = frame.adm.fillna("").astype(str)
    if not adm.isin((*ADM_LEVELS, "")).all():
        raise ValueError("Unknown admission category outside the frozen schema.")
    numeric = frame.loc[:, list(BASE_FEATURES)].apply(pd.to_numeric, errors="raise").to_numpy(float)
    encoded = np.column_stack([(adm == value).to_numpy(float) for value in ADM_LEVELS])
    encoded[adm == "", :] = np.nan
    x = np.column_stack((numeric, encoded))
    if np.isinf(x).any():
        raise ValueError("Survival covariates may be missing but not infinite.")
    return dict(x=x, time=t, event=d, w=w, patients=patients, ids=frame.stay_id.to_numpy(str))


def _reliance(models, x, config, seed, signed_changes=None):
    reference = _t_predict(models, x, config.horizon)
    rng = np.random.default_rng(seed)
    importance = np.zeros(x.shape[1])
    for column in range(x.shape[1]):
        shuffled = x.copy()
        shuffled[:, column] = shuffled[rng.permutation(len(x)), column]
        change = _t_predict(models, shuffled, config.horizon) - reference
        importance[column] = np.mean(np.abs(change))
        if signed_changes is not None:
            signed_changes[:, column] = change
    return importance


def _fit_analysis(mimic, aumc, config, *, keep_permutation_changes=False):
    audit, censor_audit = [], []
    arrays = dict(patient_ids=aumc["patients"], stay_ids=aumc["ids"], w=aumc["w"],
                  time=aumc["time"], event=aumc["event"], mimic_patient_ids=mimic["patients"],
                  mimic_stay_ids=mimic["ids"],
                  features=np.asarray((*BASE_FEATURES, *("adm_" + value for value in ADM_LEVELS))))
    print("Survival T/R: fitting patient-held-out MIMIC T-learner predictions.", flush=True)
    arrays["mimic_tau_oof"] = np.empty(len(mimic["w"]))
    arrays["mimic_fold_id"] = np.empty(len(mimic["w"]), int)
    for number, (train, test) in enumerate(_folds(mimic, config, config.seed + 100, audit, "mimic_t_outer"), 1):
        models, _ = _fit_t(_subset(mimic, train), config, config.seed + 10000 * number,
                           audit, censor_audit, f"mimic_t_outer{number}")
        arrays["mimic_tau_oof"][test] = _t_predict(models, mimic["x"][test], config.horizon)
        arrays["mimic_fold_id"][test] = number
    models, (z, g, h) = _fit_t(mimic, config, config.seed + 40000, audit, censor_audit, "mimic_t_full")
    arrays.update(mimic_z=z, mimic_censor_g=g, mimic_censor_g_horizon=h,
                  mimic_tau_full=_t_predict(models, mimic["x"], config.horizon),
                  ranking_tau=_t_predict(models, aumc["x"], config.horizon))
    n = len(aumc["w"])
    for key in ("mu0", "mu1", "mu0_raw", "mu1_raw", "r_tau", "r_m", "propensity", "censor_g", "censor_g_horizon", "z"):
        arrays[key] = np.empty(n)
    arrays["fold_id"] = np.empty(n, int)
    print("Survival T/R: fitting nested patient-held-out AUMC R outcome models.", flush=True)
    for number, (train, test) in enumerate(_folds(aumc, config, config.seed + 200, audit, "aumc_r_outer"), 1):
        print(f"Survival T/R: AUMC outer fold {number}/{config.folds}.", flush=True)
        tr, te = _subset(aumc, train), _subset(aumc, test)
        tau, m, e = _fit_r(tr, config, config.seed + 100000 + 10000 * number,
                           audit, censor_audit, f"aumc_r_outer{number}")
        arrays["r_tau"][test] = tau.predict(te["x"])
        arrays["r_m"][test] = m.predict(te["x"])
        arrays["propensity"][test] = _probability(e, te["x"], config)
        arrays["z"][test], arrays["censor_g"][test], arrays["censor_g_horizon"][test] = _censor(
            tr, te, config, censor_audit, f"aumc_r_outer{number}/heldout_censor")
        arrays["fold_id"][test] = number
    arrays["mu0_raw"] = arrays["r_m"] - arrays["propensity"] * arrays["r_tau"]
    arrays["mu1_raw"] = arrays["r_m"] + (1 - arrays["propensity"]) * arrays["r_tau"]
    for arm in (0, 1):
        arrays[f"mu{arm}"] = np.clip(arrays[f"mu{arm}_raw"], 0, config.horizon)
    arrays["arm0_scores"], arrays["arm1_scores"] = arm_aipw_scores(
        arrays["z"], arrays["w"], arrays["propensity"], arrays["mu0"], arrays["mu1"])
    arrays["effect_scores"] = arrays["arm1_scores"] - arrays["arm0_scores"]
    print("Survival T/R: calculating fixed T-model permutation reliance.", flush=True)
    for cohort, data, offset in (("mimic", mimic, 600000), ("aumc", aumc, 700000)):
        changes = np.empty_like(data["x"], dtype=float) if keep_permutation_changes else None
        permutation_seed = getattr(config, "partition_seed", config.seed) + offset
        arrays["importance_" + cohort] = _reliance(models, data["x"], config, permutation_seed, changes)
        if changes is not None:
            arrays["permutation_changes_" + cohort] = changes
    diagnostics = dict(
        mimic_stays=len(mimic["w"]), aumc_stays=n,
        mimic_patients=len(np.unique(mimic["patients"])), aumc_patients=len(np.unique(aumc["patients"])),
        min_censor_g=float(arrays["censor_g"].min()), min_censor_g_horizon=float(arrays["censor_g_horizon"].min()),
        min_propensity=float(arrays["propensity"].min()), max_propensity=float(arrays["propensity"].max()),
        censor_weight_truncations=0, propensity_truncations=0, excluded_stays=0,
        mu0_projection_count=int(np.sum(arrays["mu0"] != arrays["mu0_raw"])),
        mu1_projection_count=int(np.sum(arrays["mu1"] != arrays["mu1_raw"])),
        censor_models=len(censor_audit), t_arm_models=2 * (config.folds + 1),
        r_effect_models=config.folds, r_mean_models=config.folds * (config.folds + 1),
        propensity_models=config.folds * (config.folds + 1))
    return arrays, dict(split_audit=audit, censor_audit=censor_audit, diagnostics=diagnostics)
