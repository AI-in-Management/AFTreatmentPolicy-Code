"""Print the supplementary baseline comparison for the Overleaf revision."""

from math import sqrt

from paper_export import _load_clean_ids


CHARACTERISTICS = {
    "noaf_time": "NOAF time (h)",
    "hemo_time_rel_noaf": "AF duration (h)",
    "age": "Age (years)",
    "sex": "Recorded as female",
    "hr": "Heart rate (bpm)",
    "map": "Mean arterial pressure (mmHg)",
    "sbp": "Systolic blood pressure (mmHg)",
    "dbp": "Diastolic blood pressure (mmHg)",
    "inotropes": "Receiving inotropes",
    "mech_vent": "Mechanically ventilated",
}


def cohort(site, expected_stays, expected_patients):
    df = _load_clean_ids(site)
    if (len(df), df.patient_id.nunique(), df.treated.sum()) != (
        expected_stays, expected_patients, 80
    ) or not df.stay_id.is_unique:
        raise ValueError(f"{site} does not match the revision cohort")
    # Match patient_characteristics.py, not the separate 'inotr' feature.
    drugs = df[["norepi", "epi", "dobu", "dopa", "milri"]]
    df["inotropes"] = drugs.gt(0).any(axis=1)
    return df


def summarize(series):
    if series.name in {"sex", "inotropes", "mech_vent"}:
        # Table 1 counts recorded positives over all stays, including unknown sex.
        n = len(series)
        p = series.sum() / n
        return n, f"{series.sum():,.0f} ({100*p:.1f}\\%)", p, p * (1 - p)
    return series.count(), f"{series.mean():.1f} ({series.std():.1f})", series.mean(), series.var()


def row(label, mimic, amsterdam):
    n1, desc1, m1, v1 = summarize(mimic)
    n2, desc2, m2, v2 = summarize(amsterdam)
    smd = abs(m1 - m2) / sqrt((v1 + v2) / 2)
    return f"{label} & {n1:,} & {desc1} & {n2:,} & {desc2} & {smd:.2f}" + r" \\"


if __name__ == "__main__":
    miiv = cohort("miiv", 1318, 1287)
    aumc = cohort("aumc", 395, 391)
    for column, label in CHARACTERISTICS.items():
        print(row(label, miiv[column], aumc[column]))
    print(row("% Female among stays with known sex", miiv.sex.dropna(), aumc.sex.dropna()))
