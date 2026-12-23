"""English display labels for the frozen Figure 4/S3/S6 SHAP covariates.

Names follow preprocessing/concept-dict-python.json and the study covariate
configuration. Display-only: keys, feature order and SHAP values remain intact.
Blood-gas labels deliberately do not assume an arterial sampling site.
"""

SHAP_FEATURE_LABELS = {
    "age": "Age",
    "adm": "Admission type",
    "alb": "Albumin",
    "alp": "Alkaline phosphatase",
    "analges": "Analgesic medication",
    "alt": "Alanine aminotransferase",
    "antidiab": "Antidiabetic medication",
    "antiplat": "Antiplatelet medication",
    "ast": "Aspartate aminotransferase",
    "bicar": "Bicarbonate",
    "bili": "Total bilirubin",
    "bun": "Blood urea nitrogen",
    "ca": "Calcium",
    "cai": "Ionized calcium",
    "ccb": "Calcium channel blockers",
    "ck": "Creatine kinase",
    "cl": "Chloride",
    "crea": "Creatinine",
    "cvp": "Central venous pressure",
    "dbp": "Diastolic blood pressure",
    "electr_supp": "Electrolyte supplementation",
    "eos": "Eosinophils",
    "etco2": "End-tidal carbon dioxide",
    "fgn": "Fibrinogen",
    "fio2": "Fraction of inspired oxygen",
    "glu": "Glucose",
    "hct": "Hematocrit",
    "height": "Height",
    "hr": "Heart rate",
    "inr_pt": "International normalized ratio (INR)",
    "k": "Potassium",
    "lact": "Lactate",
    "lymph": "Lymphocytes",
    "map": "Mean arterial pressure",
    "mch": "Mean corpuscular hemoglobin",
    "mchc": "Mean corpuscular hemoglobin concentration",
    "mcv": "Mean corpuscular volume",
    "mech_vent": "Mechanical ventilation",
    "mg": "Magnesium",
    "na": "Sodium",
    "nacl": "0.9% sodium chloride",
    "neut": "Neutrophils",
    "norepi": "Norepinephrine",
    "opioid": "Opioid analgesics",
    "pco2": "Blood carbon dioxide partial pressure",
    "ph": "Blood pH",
    "phos": "Phosphate",
    "plt": "Platelet count",
    "po2": "Blood oxygen partial pressure",
    "ppi": "Proton pump inhibitors",
    "ptt": "Partial thromboplastin time",
    "rbc": "Red blood cell count",
    "rass": "Richmond Agitation-Sedation Scale",
    "resp": "Respiratory rate",
    "sbp": "Systolic blood pressure",
    "sex": "Sex",
    "spo2": "Oxygen saturation",
    "supp": "Dietary supplements",
    "temp": "Body temperature",
    "tnt": "Troponin T",
    "tsh": "Thyroid-stimulating hormone",
    "wbc": "White blood cell count",
    "weight": "Weight",
}


def shap_feature_label(feature):
    """Require an explicit verified label instead of expanding unknown keys."""
    try:
        return SHAP_FEATURE_LABELS[str(feature)]
    except KeyError as exc:
        raise ValueError("No verified SHAP display label for: " + str(feature)) from exc
